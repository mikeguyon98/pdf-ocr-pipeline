import os, json, base64, time, re, traceback
import requests
import fitz  # PyMuPDF
from PIL import Image
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed

PDF_PATH = os.getenv("PDF_PATH", "test.pdf")
OUT_DIR = os.getenv("OUT_DIR", "output_vllm")
BASE_URL = os.getenv("OCR_VLLM_BASE_URL", "http://ocr-vllm:8080").rstrip("/")
MODEL = os.getenv("MODEL", "PaddleOCR-VL-0.9B")

MAX_WORKERS = int(os.getenv("MAX_WORKERS", "2"))
DPI = int(os.getenv("DPI", "150"))
TIMEOUT = int(os.getenv("REQ_TIMEOUT", "180"))

IMG_FORMAT = os.getenv("IMG_FORMAT", "jpeg").lower()   # jpeg or png
JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "75"))
MAX_REGIONS = int(os.getenv("MAX_REGIONS", "5"))

os.makedirs(OUT_DIR, exist_ok=True)

def pix_to_bytes(pix):
    if IMG_FORMAT == "png":
        return pix.tobytes("png"), "image/png"
    return pix.tobytes("jpeg", jpg_quality=JPEG_QUALITY), "image/jpeg"

def to_data_url(img_bytes, mime):
    return f"data:{mime};base64," + base64.b64encode(img_bytes).decode("ascii")

def post_chat(session, content):
    # NO max_tokens on purpose (debug mode)
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
    }
    t0 = time.perf_counter()
    r = session.post(f"{BASE_URL}/v1/chat/completions", json=payload, timeout=TIMEOUT)
    dt = time.perf_counter() - t0
    r.raise_for_status()
    return r.json(), dt

def extract_json(text: str):
    t = text.strip()

    # ```json ... ``` fences
    m = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", t, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return json.loads(m.group(1))

    # first {...}
    m = re.search(r"\{[\s\S]*\}", t)
    if m:
        return json.loads(m.group(0))

    # first [...]
    m = re.search(r"\[[\s\S]*\]", t)
    if m:
        return json.loads(m.group(0))

    raise ValueError("No JSON found in model output")

def layout_regions(session, page_data_url, page_index: int):
    prompt = (
        f"Return ONLY valid JSON. Do not include any other text.\n"
        f"Output MUST start with {{ and end with }}.\n"
        f"Find up to {MAX_REGIONS} large, non-overlapping regions that cover the important content.\n"
        f"Types: header, body, table, footer, other.\n"
        f'Output schema EXACTLY: {{"regions":[{{"type":"body","bbox":[x1,y1,x2,y2]}}]}}.\n'
        f"bbox values are integer pixel coords relative to the image.\n"
        f"Prefer BIG regions; merge adjacent text into one region.\n"
        f"If there is a table, include one region with type=table.\n"
    )
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": page_data_url}},
    ]
    raw, dt = post_chat(session, content)

    text = raw["choices"][0]["message"]["content"]

    try:
        obj = extract_json(text)
        regions = obj.get("regions")
        if not isinstance(regions, list):
            raise ValueError(f"Layout JSON missing regions list. Keys={list(obj.keys())}")
        return regions[:MAX_REGIONS], dt
    except Exception:
        dbg = os.path.join(OUT_DIR, "layout_debug.txt")
        with open(dbg, "a") as f:
            f.write(f"\n=== page {page_index} layout response ===\n")
            f.write(text)
            f.write("\n")
        raise

def crop_to_data_url(pil_img: Image.Image, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, min(x1, pil_img.width - 1))
    y1 = max(0, min(y1, pil_img.height - 1))
    x2 = max(1, min(x2, pil_img.width))
    y2 = max(1, min(y2, pil_img.height))

    crop = pil_img.crop((x1, y1, x2, y2))

    bio = BytesIO()
    if IMG_FORMAT == "png":
        crop.save(bio, format="PNG")
        mime = "image/png"
    else:
        crop.save(bio, format="JPEG", quality=JPEG_QUALITY)
        mime = "image/jpeg"
    b = bio.getvalue()
    return to_data_url(b, mime)

def ocr_region(session, region_data_url, region_type):
    if region_type == "table":
        instr = (
            "Extract the table. Return ONLY TSV text: rows separated by newline, columns by tab. No markdown."
        )
    else:
        instr = "Extract OCR text. Return ONLY the text. No markdown."

    content = [
        {"type": "text", "text": instr},
        {"type": "image_url", "image_url": {"url": region_data_url}},
    ]
    raw, dt = post_chat(session, content)
    text = raw["choices"][0]["message"]["content"]
    return text, dt

def process_page(doc, i, session):
    print(f"[page {i:04d}] render start")
    t0 = time.perf_counter()

    page = doc.load_page(i)
    scale = DPI / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)

    img_bytes, mime = pix_to_bytes(pix)
    page_data_url = to_data_url(img_bytes, mime)

    pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    t_render = time.perf_counter() - t0
    print(f"[page {i:04d}] render done ({t_render:.3f}s, size={pix.width}x{pix.height})")

    print(f"[page {i:04d}] layout request start")
    regions, t_layout_req = layout_regions(session, page_data_url, i)
    print(f"[page {i:04d}] layout done ({t_layout_req:.3f}s) regions={len(regions)}")

    out_regions = []
    for idx, r in enumerate(regions, 1):
        rtype = r.get("type", "other")
        bbox = r["bbox"]
        print(f"[page {i:04d}] region {idx}/{len(regions)} type={rtype} crop+ocr start")

        r_url = crop_to_data_url(pil_img, bbox)
        text, t_req = ocr_region(session, r_url, rtype)

        print(f"[page {i:04d}] region {idx}/{len(regions)} done (req={t_req:.3f}s)")
        out_regions.append({"type": rtype, "bbox": bbox, "text": text})

    return {
        "page_index": i,
        "width": pix.width,
        "height": pix.height,
        "regions": out_regions,
        "timing": {"render_s": round(t_render, 3), "layout_req_s": round(t_layout_req, 3)},
    }

def main():
    doc = fitz.open(PDF_PATH)
    n = doc.page_count
    print(f"PDF={PDF_PATH} pages={n} DPI={DPI} max_regions={MAX_REGIONS} workers={MAX_WORKERS} (no max_tokens)")

    session = requests.Session()

    def work(i):
        try:
            res = process_page(doc, i, session)
            out_path = os.path.join(OUT_DIR, f"page_{i:04d}.json")
            with open(out_path, "w") as f:
                json.dump(res, f)
            print(f"[page {i:04d}] WROTE {out_path}")
        except Exception as e:
            err_path = os.path.join(OUT_DIR, f"page_{i:04d}_error.txt")
            with open(err_path, "w") as f:
                f.write(str(e) + "\n\n")
                f.write(traceback.format_exc())
            print(f"[page {i:04d}] ERROR -> {err_path}: {e}")
            raise

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(work, i) for i in range(n)]
        for fut in as_completed(futures):
            fut.result()

if __name__ == "__main__":
    main()

