import os
import re
import inspect
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# =========================
# Configuración global
# =========================

os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"

KEYWORDS = [
    "TOTAL", "TTC", "FACTURA", "BOLETA",
    "S.I.I", "SII", "RUT", "MONTANT",
    "NOTE", "DATE", "TICKET"
]

AMOUNT_PATTERN = re.compile(r"([0-9]{1,3}(?:[.\s][0-9]{3})*(?:[,\.][0-9]{2})?)")

DATE_PATTERNS = [
    re.compile(r"(\d{2}[\/\-]\d{2}[\/\-]\d{2,4}\s+\d{1,2}:\d{2})", re.IGNORECASE),
    re.compile(r"(\d{2}[\/\-]\d{2}[\/\-]\d{2,4})", re.IGNORECASE),
    re.compile(r"(\d{1,2}\s+de\s+\w+\s+de\s+\d{4})", re.IGNORECASE),
]

RUT_PATTERN = re.compile(r"(\d{1,2}[.\s]?\d{3}[.\s]?\d{3}\s*[-]?\s*[0-9Kk])")

# =========================
# Performance knobs (defaults)
# =========================

DEFAULT_MAX_SIDE = 2200
DEFAULT_USE_ENHANCE = True
AUTO_SCORE_THRESHOLD = 220
AUTO_MIN_CHARS = 40

# bbox/debug knobs
DEFAULT_RETURN_TOKENS = 1          # 1 = incluye tokens bbox en respuesta (limitados)
DEFAULT_TOKENS_LIMIT = 400         # limita tamaño del JSON

# =========================
# Cache OCR (persistente)
# =========================

ENGINE_CACHE: Dict[str, Any] = {}
CACHE_LOCK = threading.Lock()

# =========================
# RUT Chile
# =========================

def rut_dv(body: str) -> str:
    seq = [2, 3, 4, 5, 6, 7]
    s = sum(int(d) * seq[i % 6] for i, d in enumerate(reversed(body)))
    mod = 11 - (s % 11)
    return "0" if mod == 11 else "K" if mod == 10 else str(mod)

def normalize_rut(raw: str) -> Optional[str]:
    s = re.sub(r"[^0-9Kk]", "", raw)
    if len(s) < 8:
        return None
    body, dv = s[:-1], s[-1].upper()
    return f"{body}-{dv}" if rut_dv(body) == dv else None

# =========================
# Imagen
# =========================

def resize_for_ocr(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    max_dim = max(h, w)
    if max_dim <= max_side:
        return img
    scale = max_side / max_dim
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

def enhance_for_ocr(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    gray = clahe.apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

def decode_image(file_bytes: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

# =========================
# PaddleOCR
# =========================

def build_paddle(lang: str, max_side: int):
    """
    Construcción defensiva: aplica parámetros solo si existen en tu versión.
    """
    from paddleocr import PaddleOCR

    sig = inspect.signature(PaddleOCR.__init__)
    params = sig.parameters

    kwargs = {"lang": lang}

    # orientación/ángulo (compatibilidad)
    if "use_textline_orientation" in params:
        kwargs["use_textline_orientation"] = True
    elif "use_angle_cls" in params:
        kwargs["use_angle_cls"] = True

    if "show_log" in params:
        kwargs["show_log"] = False

    # performance (solo si existe)
    if "det_limit_side_len" in params:
        kwargs["det_limit_side_len"] = max_side
    if "rec_batch_num" in params:
        kwargs["rec_batch_num"] = 6
    if "cpu_threads" in params:
        kwargs["cpu_threads"] = 1
    if "enable_mkldnn" in params:
        kwargs["enable_mkldnn"] = False

    return PaddleOCR(**kwargs)

def get_engine(lang: str, max_side: int):
    key = f"{lang}"
    if key in ENGINE_CACHE:
        return ENGINE_CACHE[key]

    with CACHE_LOCK:
        if key not in ENGINE_CACHE:
            ENGINE_CACHE[key] = build_paddle(lang, max_side)

    return ENGINE_CACHE[key]

def score_text(text: str) -> int:
    if not text:
        return 0
    text_u = text.upper()
    return (
        len(text)
        + 80 * sum(k in text_u for k in KEYWORDS)
        + 2 * sum(c.isdigit() for c in text)
    )

def _poly_to_rect(poly: List[List[float]]) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))

def _group_tokens_into_lines(tokens: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """
    Agrupa tokens por cercanía vertical (Y) y ordena por X dentro de cada línea.
    tokens requiere: x1,y1,x2,y2,x_left,y_center
    """
    if not tokens:
        return []

    # estimar altura típica
    heights = [max(1.0, t["y2"] - t["y1"]) for t in tokens]
    med_h = float(np.median(heights)) if heights else 12.0
    # umbral de agrupación por línea
    y_thresh = max(10.0, 0.55 * med_h)

    toks = sorted(tokens, key=lambda t: (t["y_center"], t["x_left"]))

    lines: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    cur_y = None

    for t in toks:
        if cur_y is None:
            cur = [t]
            cur_y = t["y_center"]
            continue

        if abs(t["y_center"] - cur_y) <= y_thresh:
            cur.append(t)
            # actualizar centro línea (promedio incremental)
            cur_y = (cur_y * (len(cur)-1) + t["y_center"]) / len(cur)
        else:
            cur.sort(key=lambda x: x["x_left"])
            lines.append(cur)
            cur = [t]
            cur_y = t["y_center"]

    if cur:
        cur.sort(key=lambda x: x["x_left"])
        lines.append(cur)

    return lines

def _tokens_to_lines_text(lines_tokens: List[List[Dict[str, Any]]]) -> List[str]:
    out: List[str] = []
    for lt in lines_tokens:
        parts = []
        for t in lt:
            txt = t.get("text", "")
            if isinstance(txt, str) and txt.strip():
                parts.append(txt.strip())
        line = " ".join(parts).strip()
        if line:
            out.append(line)
    return out

def _extract_tokens_from_paddle_result(res: Any) -> List[Dict[str, Any]]:
    """
    Intenta extraer tokens con bbox/polígono de múltiples formatos PaddleOCR.
    Devuelve lista de tokens: {text, conf, x1,y1,x2,y2,x_left,y_center, poly}
    """
    tokens: List[Dict[str, Any]] = []

    # Caso clásico: list -> [ [ [poly, (text, conf)], ... ] ]
    # También puede venir como list directo sin el wrapper externo.
    def handle_items(items):
        for it in items:
            # it esperado: [poly, (text, conf)] o (poly, (text, conf))
            if not isinstance(it, (list, tuple)) or len(it) < 2:
                continue
            poly = it[0]
            pair = it[1]
            if not (isinstance(poly, (list, tuple)) and len(poly) >= 4):
                continue
            if not (isinstance(pair, (list, tuple)) and len(pair) >= 1):
                continue

            text = pair[0] if len(pair) >= 1 else ""
            conf = float(pair[1]) if len(pair) >= 2 and pair[1] is not None else None

            # normalizar poly a lista de puntos [[x,y],...]
            try:
                poly_pts = [[float(p[0]), float(p[1])] for p in poly]
            except Exception:
                continue

            x1, y1, x2, y2 = _poly_to_rect(poly_pts)
            tokens.append({
                "text": text if isinstance(text, str) else str(text),
                "conf": conf,
                "poly": poly_pts,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "x_left": x1,
                "y_center": (y1 + y2) / 2.0,
            })

    # 1) dict con dt_polys/rec_texts/rec_scores (varía por versión)
    if isinstance(res, dict):
        rec_texts = res.get("rec_texts")
        rec_scores = res.get("rec_scores") or res.get("rec_confs")
        polys = res.get("dt_polys") or res.get("dt_boxes") or res.get("rec_polys") or res.get("rec_boxes")
        if isinstance(rec_texts, list) and isinstance(polys, list) and len(rec_texts) == len(polys):
            for i in range(len(rec_texts)):
                poly = polys[i]
                text = rec_texts[i]
                conf = None
                if isinstance(rec_scores, list) and i < len(rec_scores):
                    try:
                        conf = float(rec_scores[i])
                    except Exception:
                        conf = None
                # poly puede venir como np array o lista
                try:
                    poly_pts = [[float(p[0]), float(p[1])] for p in poly]
                except Exception:
                    continue
                x1, y1, x2, y2 = _poly_to_rect(poly_pts)
                tokens.append({
                    "text": text if isinstance(text, str) else str(text),
                    "conf": conf,
                    "poly": poly_pts,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "x_left": x1,
                    "y_center": (y1 + y2) / 2.0,
                })
        return tokens

    # 2) list de dict (por imagen)
    if isinstance(res, list) and res and isinstance(res[0], dict):
        d0 = res[0]
        # intentar mismo esquema
        rec_texts = d0.get("rec_texts")
        rec_scores = d0.get("rec_scores") or d0.get("rec_confs")
        polys = d0.get("dt_polys") or d0.get("dt_boxes") or d0.get("rec_polys") or d0.get("rec_boxes")
        if isinstance(rec_texts, list) and isinstance(polys, list) and len(rec_texts) == len(polys):
            for i in range(len(rec_texts)):
                poly = polys[i]
                text = rec_texts[i]
                conf = None
                if isinstance(rec_scores, list) and i < len(rec_scores):
                    try:
                        conf = float(rec_scores[i])
                    except Exception:
                        conf = None
                try:
                    poly_pts = [[float(p[0]), float(p[1])] for p in poly]
                except Exception:
                    continue
                x1, y1, x2, y2 = _poly_to_rect(poly_pts)
                tokens.append({
                    "text": text if isinstance(text, str) else str(text),
                    "conf": conf,
                    "poly": poly_pts,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "x_left": x1,
                    "y_center": (y1 + y2) / 2.0,
                })
            return tokens

    # 3) list clásico
    if isinstance(res, list) and res:
        # res puede ser [items] donde items es list de detecciones
        if len(res) == 1 and isinstance(res[0], list):
            handle_items(res[0])
            return tokens
        # o res ya es items
        if isinstance(res[0], (list, tuple)) and len(res[0]) >= 2:
            handle_items(res)
            return tokens

    return tokens

def ocr_paddle_with_layout(img: np.ndarray, lang: str, max_side: int) -> Dict[str, Any]:
    """
    Ejecuta OCR y devuelve:
    - text (ordenado por bbox si es posible)
    - score
    - lines (ordenadas si hay bbox)
    - tokens (bbox + conf) si disponibles
    - had_layout: bool
    """
    ocr = get_engine(lang, max_side)

    # Intento 1: usar ocr.ocr(img) para obtener bbox (clásico)
    res = None
    had_layout = False

    try:
        if hasattr(ocr, "ocr"):
            # algunas versiones aceptan cls=...
            try:
                res = ocr.ocr(img, cls=True)
                print("=== PADDLE RES DEBUG ===")
                print("type(res):", type(res))
                try:
                    print("len(res):", len(res))
                except Exception:
                    pass

                # muestra acotada para no explotar la consola
                try:
                    sample = res[0] if isinstance(res, list) and len(res) > 0 else res
                    print("type(sample):", type(sample))
                    if isinstance(sample, list):
                        print("len(sample):", len(sample))
                        print("sample[0] type:", type(sample[0]) if sample else None)
                        print("sample[0] value:", sample[0])
                    elif isinstance(sample, dict):
                        print("sample keys:", list(sample.keys()))
                        for k in list(sample.keys())[:10]:
                            v = sample[k]
                            print(f"  {k}: type={type(v)} len={len(v) if hasattr(v,'__len__') else 'n/a'}")
                except Exception as e:
                    print("DEBUG ERROR:", e)

                print("========================")

            except TypeError:
                res = ocr.ocr(img)
        else:
            res = ocr.predict(img)
    except Exception:
        # fallback
        res = ocr.predict(img) if hasattr(ocr, "predict") else None

    tokens = _extract_tokens_from_paddle_result(res)

    if tokens:
        had_layout = True
        line_tokens = _group_tokens_into_lines(tokens)
        lines = _tokens_to_lines_text(line_tokens)
        text = "\n".join(lines)
        return {
            "text": text,
            "lines": lines,
            "tokens": tokens,
            "score": score_text(text),
            "had_layout": True,
        }

    # Fallback: tu lógica previa basada en rec_texts (sin bbox)
    lines: List[str] = []
    if isinstance(res, dict):
        lines = res.get("rec_texts", []) or []
    elif isinstance(res, list) and res and isinstance(res[0], dict):
        lines = res[0].get("rec_texts", []) or []
    elif isinstance(res, list) and res and isinstance(res[0], list):
        for item in res[0]:
            if isinstance(item, list) and len(item) >= 2:
                # item[1] = (text, conf) en formatos antiguos
                try:
                    lines.append(item[1][0])
                except Exception:
                    pass

    clean_lines = [l.strip() for l in lines if isinstance(l, str) and l.strip()]
    text = "\n".join(clean_lines)

    return {
        "text": text,
        "lines": clean_lines,
        "tokens": [],
        "score": score_text(text),
        "had_layout": False,
    }

# =========================
# Extracción
# =========================

def classify_doc(text: str) -> str:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    header = " ".join(lines[:25]).upper()

    def has(*words):
        return all(w in header for w in words)

    if has("NOTA", "CREDITO") or has("NOTA", "CRÉDITO"):
        return "nota_credito"
    if has("NOTA", "DEBITO") or has("NOTA", "DÉBITO"):
        return "nota_debito"

    if has("BOLETA", "HONORARIO") or has("BOLETA", "HONORARIOS"):
        return "boleta_honorarios"
    if "BOLETA" in header:
        return "boleta"

    if has("FACTURA", "EXENTA"):
        return "factura_exenta"
    if has("FACTURA", "AFECTA") or ("FACTURA" in header and "IVA" in header):
        return "factura_afecta"

    if "COMPROBANTE" in header and ("PAGO" in header or "TRANSFERENCIA" in header):
        return "comprobante_pago"

    if has("DECLARACION", "INGRESOS") or has("DECLARACIÓN", "INGRESOS"):
        return "declaracion_ingresos"

    return "documento"

def extract_datetime(text: str) -> Optional[str]:
    for pat in DATE_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1)
    return None

def extract_total(text: str) -> Optional[Dict[str, Any]]:
    lines = [l for l in text.splitlines() if l.strip()]
    best = None

    for i, line in enumerate(lines):
        u = line.upper()
        if not any(k in u for k in ("TOTAL", "TTC", "MONTANT")):
            continue

        nums = AMOUNT_PATTERN.findall(line)
        if not nums:
            continue

        raw = nums[-1].replace(" ", "")
        try:
            val = float(raw.replace(".", "").replace(",", "."))
        except Exception:
            continue

        score = (
            200 * ("TOTAL" in u)
            + 150 * ("TTC" in u or "MONTANT" in u)
            + int(100 * i / max(1, len(lines)))
        )

        if not best or score > best["score"]:
            best = {"raw": raw, "value": val, "line": line, "score": score}

    return best

def extract_ruts(text: str) -> List[str]:
    ruts = set()
    for m in RUT_PATTERN.findall(text):
        r = normalize_rut(m)
        if r:
            ruts.add(r)
    return sorted(ruts)

# =========================
# App Web
# =========================

app = FastAPI(title="OCR Web Tester (Optimized + Layout)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent

@app.on_event("startup")
def warmup():
    try:
        get_engine("es", DEFAULT_MAX_SIDE)
        get_engine("fr", DEFAULT_MAX_SIDE)
        print("[WARMUP] Engines precargados: es, fr")
    except Exception as e:
        print(f"[WARMUP] Error al precargar engines: {e}")

@app.get("/health")
def health():
    return {
        "status": "ok",
        "cached_langs": sorted(list(ENGINE_CACHE.keys())),
    }

@app.get("/", response_class=HTMLResponse)
def home():
    html_path = BASE_DIR / "index.html"
    return html_path.read_text(encoding="utf-8")

@app.post("/api/ocr")
async def api_ocr(
    file: UploadFile = File(...),
    lang: str = Form("auto"),                    # auto | es | fr
    enhance: int = Form(1),                      # 1/0
    max_side: int = Form(DEFAULT_MAX_SIDE),      # px
    return_tokens: int = Form(DEFAULT_RETURN_TOKENS),  # 1/0
    tokens_limit: int = Form(DEFAULT_TOKENS_LIMIT),    # límite tokens en JSON
):
    t0 = time.perf_counter()

    if lang not in ("auto", "es", "fr"):
        return JSONResponse({"ok": False, "error": "lang debe ser auto, es o fr"}, status_code=400)

    if max_side < 800 or max_side > 6000:
        return JSONResponse({"ok": False, "error": "max_side fuera de rango (800..6000)"}, status_code=400)

    if tokens_limit < 0 or tokens_limit > 2000:
        return JSONResponse({"ok": False, "error": "tokens_limit fuera de rango (0..2000)"}, status_code=400)

    data = await file.read()
    img = decode_image(data)
    if img is None:
        return JSONResponse({"ok": False, "error": "No se pudo decodificar la imagen."}, status_code=400)

    t_decode = time.perf_counter()

    img = resize_for_ocr(img, max_side=max_side)
    if enhance == 1:
        img = enhance_for_ocr(img)

    t_pre = time.perf_counter()

    # Selección de idioma optimizada + layout
    def pack_try(lang_code: str) -> Dict[str, Any]:
        out = ocr_paddle_with_layout(img, lang_code, max_side=max_side)
        return {
            "lang": lang_code,
            "score": out["score"],
            "chars": len(out["text"] or ""),
            "had_layout": bool(out.get("had_layout")),
            "_raw": out,  # interno
        }

    if lang == "auto":
        r_es = pack_try("es")

        # si ES es claramente bueno, no probamos FR
        if r_es["score"] >= AUTO_SCORE_THRESHOLD and r_es["chars"] >= AUTO_MIN_CHARS:
            best = r_es
            tried = [{"lang": "es", "score": r_es["score"], "chars": r_es["chars"], "had_layout": r_es["had_layout"]}]
        else:
            r_fr = pack_try("fr")
            best = r_fr if r_fr["score"] > r_es["score"] else r_es
            tried = [
                {"lang": "es", "score": r_es["score"], "chars": r_es["chars"], "had_layout": r_es["had_layout"]},
                {"lang": "fr", "score": r_fr["score"], "chars": r_fr["chars"], "had_layout": r_fr["had_layout"]},
            ]
    else:
        best = pack_try(lang)
        tried = [{"lang": best["lang"], "score": best["score"], "chars": best["chars"], "had_layout": best["had_layout"]}]

    best_out = best["_raw"]
    best_lang = best["lang"]
    best_text = best_out["text"]
    best_lines = best_out["lines"]
    best_tokens = best_out.get("tokens", []) or []

    t_ocr = time.perf_counter()

    # Extracción sobre texto ordenado
    doc_type = classify_doc(best_text)
    dt = extract_datetime(best_text)
    total = extract_total(best_text)
    ruts = extract_ruts(best_text)

    t_extract = time.perf_counter()

    # tokens (limitados)
    tokens_payload = []
    if return_tokens == 1 and best_tokens and tokens_limit != 0:
        for t in best_tokens[:tokens_limit]:
            tokens_payload.append({
                "text": t.get("text", ""),
                "conf": t.get("conf"),
                # bbox rectangular simplificado
                "bbox": [round(t["x1"], 2), round(t["y1"], 2), round(t["x2"], 2), round(t["y2"], 2)],
                # poly completo opcional (descomenta si lo necesitas)
                # "poly": t.get("poly", []),
            })

    return {
        "ok": True,
        "file": file.filename,
        "settings": {
            "lang_request": lang,
            "enhance": bool(enhance),
            "max_side": max_side,
            "auto_threshold": AUTO_SCORE_THRESHOLD,
            "auto_min_chars": AUTO_MIN_CHARS,
            "return_tokens": bool(return_tokens),
            "tokens_limit": tokens_limit,
        },
        "ocr": {
            "lang_selected": best_lang,
            "score": best["score"],
            "tried": tried,
            "had_layout": bool(best_out.get("had_layout")),
            "text": best_text,                  # TXT completo (ordenado si hay bbox)
            "lines": best_lines,                # líneas ordenadas
            "preview": best_lines[:25],
            "tokens": tokens_payload,           # bbox tokens (limitados)
            "tokens_count": len(best_tokens),
        },
        "extracted": {
            "doc_type": doc_type,
            "datetime": dt,
            "total": total,
            "ruts": ruts,
        },
        "timings_ms": {
            "decode": round((t_decode - t0) * 1000, 2),
            "preprocess": round((t_pre - t_decode) * 1000, 2),
            "ocr": round((t_ocr - t_pre) * 1000, 2),
            "extract": round((t_extract - t_ocr) * 1000, 2),
            "total": round((t_extract - t0) * 1000, 2),
        },
    }

if __name__ == "__main__":
    import uvicorn
    # Para LAN: host="0.0.0.0" (y abrir puerto 8000 en firewall)
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
