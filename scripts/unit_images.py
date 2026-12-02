"""Images for the figure units in a window (the crop, not the page).

For every distinct figure among the window's figure units (charts, tables, maps, diagrams, images; a v5 chart's description and
values units count once), the images to attach: the item's own 300 dpi crop (data/figures/crops/haiku_v2/<doc>_p<N>_i<idx>_<slug>.png)
and, when the figure has several panels, the whole-figure crop (<doc>_p<N>_<labelslug>_full.png). A figure with no crop file falls
back to the 200 dpi page render (data/figures/render200/<doc>_p<N>.png), recorded as kind "page". Images are shrunk to at most
1568 px on the long side (the size the model reads them at) and sent as JPEG (quality 92) to keep requests small.
Public API: images_for(units, kinds=None) -> list of dict(unit, figure, kind, file, w, h, tokens, b64, media_type).
"""
import base64, io, json, pathlib, re, functools, glob
from PIL import Image
ROOT = pathlib.Path(__file__).resolve().parents[1]; FIG = ROOT / "data/figures"
CROPS = FIG / "crops/haiku_v2"; RENDER = FIG / "render200"; PAGES = FIG / "pages_haiku_v2"
MAX_SIDE = 1568
def slug(s, k=24): return re.sub(r"[^a-z0-9]+", "", str(s).lower())[:k]   # same as vision_pass.slug

@functools.lru_cache(maxsize=1)
def page_files():
    """Page read of record per (doc, page): data/figures/checks_haiku_v2_pages.csv (vision_checks.py), base record otherwise."""
    import csv
    out = {}
    with open(FIG / "checks_haiku_v2_pages.csv") as f:
        for r in csv.DictReader(f): out[(r["doc"], int(r["page"]))] = r["file"]
    return out

@functools.lru_cache(maxsize=None)
def inventory(doc, page):
    """(label, panel) -> idx for one page, from the page read of record (the same record the units were built from)."""
    p = PAGES / page_files().get((doc, page), f"{doc}_p{page}.json")
    if not p.exists(): return {}
    out = {}
    for i, it in enumerate(json.load(open(p)).get("inventory", [])):
        out.setdefault(((it.get("label") or "").strip(), (it.get("panel") or "").strip()), i)
    return out

def figure_key(u):
    """One key per figure: v5 chart units share their twin id; otherwise the unit id without the table part suffix."""
    if u.get("twin"): return u["twin"]
    return re.sub(r"-r\d+(?=-p\d+$)", "", u["chunk_id"])

def files_for(u):
    """[(kind, path)] for one unit: ('panel', crop), ('full', whole-figure crop) or ('page', render)."""
    doc, page, label, panel = u["doc_id"], int(u["page"]), (u.get("label") or "").strip(), (u.get("panel") or "").strip()
    inv = inventory(doc, page); idx = inv.get((label, panel))
    if idx is None and panel == "": idx = next((i for (l, p), i in inv.items() if l == label), None)
    out = []
    if idx is not None:
        hits = sorted(CROPS.glob(f"{doc}_p{page}_i{idx}_*.png"))
        if hits: out.append(("panel", hits[0]))
    if label:
        full = CROPS / f"{doc}_p{page}_{slug(label)}_full.png"
        if full.exists(): out.append(("full", full))
    if not out:
        pg = RENDER / f"{doc}_p{page}.png"
        if pg.exists(): out.append(("page", pg))
    return out

@functools.lru_cache(maxsize=4096)
def encode(path):
    im = Image.open(path).convert("RGB"); w, h = im.size
    if max(w, h) > MAX_SIDE:
        s = MAX_SIDE / max(w, h); im = im.resize((round(w * s), round(h * s)), Image.LANCZOS); w, h = im.size
    buf = io.BytesIO(); im.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode(), w, h, (w * h) // 750

def images_for(units, kinds=None):
    """Images for the figure units of one window, one set per distinct figure, in window order."""
    seen, out = set(), []
    for u in units:
        if u["chunk_id"].rsplit("#", 1)[1].isdigit(): continue   # text chunk
        if kinds and u.get("kind", "") not in kinds: continue
        key = figure_key(u)
        if key in seen: continue
        seen.add(key)
        for kind, path in files_for(u):
            b64, w, h, tok = encode(str(path))
            out.append(dict(unit=u["chunk_id"], figure=key, kind=kind, file=path.name, w=w, h=h, tokens=tok, b64=b64, media_type="image/jpeg"))
    return out

def blocks(imgs):
    """Anthropic content blocks for a list from images_for."""
    return [{"type": "image", "source": {"type": "base64", "media_type": i["media_type"], "data": i["b64"]}} for i in imgs]
