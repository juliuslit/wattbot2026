"""Vision pilot. Three vision models read four pages in two modes and are scored against
eye readings (data/eval/figures/pilot_eye_readings.json), the page's own text layer (tables) and legend statuses (map).

Pages: xia2024 p4 (Fig. 4), xia2024 p5 (Fig. 5, Fig. 6), zschache2025 p19 (Table B1), wpf2026 p1 (Figure 1 map).
Modes: page = the whole page at 200 dpi in one call (returns the inventory with bounding boxes);
       crop = every acceptance item cut out at 300 dpi (the page call's bounding box, widened to the PyMuPDF drawing
              rectangles it touches and to the caption line, padded) and read alone in one call per item.
Output (all saved, one JSON per call, resumable): data/figures/pilot/<model>/page_<doc>_p<N>.json,
        crop_<doc>_p<N>_<item>.json; crops under data/figures/pilot/crops/<model>/; results in data/figures/pilot/results.md
Every output file records model, mode and dpi.
Usage: [PILOT_TAG=v2] vision_pilot.py [--models flash,pro,claude,sonnet,haiku] [--modes page,crop] [--score-only] [--workers 4]
PILOT_TAG=v2 writes to data/figures/pilot_v2/ (extended schema: description, notes, section_heading, figure_summaries; the first pilot's outputs untouched).
Keys: OPENROUTER_API_KEY (Gemini via OpenRouter), Anthropic credentials (Claude).
"""
import argparse, base64, json, os, pathlib, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import fitz
from pydantic import BaseModel

ROOT = pathlib.Path(__file__).resolve().parents[1]
TAG = os.environ.get("PILOT_TAG", "")   # set by --tag: outputs go to data/figures/pilot_<tag>/ so the first pilot's files are never overwritten
PILOT = ROOT / ("data/figures/pilot" + (f"_{TAG}" if TAG else "")); RENDER = ROOT / "data/figures/pilot/render200"; CROPS = PILOT / "crops"
EYE = json.load(open(ROOT / "data/eval/figures/pilot_eye_readings.json"))
PAGES = [("xia2024", 4), ("xia2024", 5), ("zschache2025", 19), ("wpf2026", 1)]
ACCEPT = {("xia2024", 4): ["fig 4"], ("xia2024", 5): ["fig 5", "fig 6"], ("zschache2025", 19): ["table b1"], ("wpf2026", 1): ["figure 1"]}
MODELS = {"flash": "google/gemini-3.8-flash", "pro": "google/gemini-3.1-pro-preview", "claude": "claude-opus-5-5",
          "sonnet": "claude-sonnet-5-5", "haiku": "claude-haiku-5-5", "haiku2": "claude-haiku-5-5"}
ANTHROPIC_PRICE = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}   # USD per million tokens, input / output (thinking counts as output)
PAGE_DPI, CROP_DPI = 200, 300
MAX_OUT = 64000   # output cap per call for the Claude models (thinking included)

class Axis(BaseModel):
    name: str; unit: str; range: str
class Cell(BaseModel):
    series: str; category: str; value: str; unit: str; source: str
class Chart(BaseModel):
    chart_type: str; x_axis: Axis; y_axis: Axis; categories: list[str]; series: list[str]; grid: list[Cell]
class Table(BaseModel):
    header: list[list[str]]; rows: list[list[str]]
class Label(BaseModel):
    name: str; status: str
class Item(BaseModel):
    label: str; panel: str; kind: str; caption: str; bbox: list[float]; description: str; notes: str; charts: list[Chart]; tables: list[Table]; labels: list[Label]
class FigureSummary(BaseModel):
    label: str; summary: str
class PageOut(BaseModel):
    section_heading: str; inventory: list[Item]; figure_summaries: list[FigureSummary]

SYSTEM = """You read pages of scientific and policy documents about the energy, water and carbon footprint of computing, so that a text-only search engine can later find every number in their figures and tables. Be exhaustive and precise.

Inventory: list EVERY non-text item on the page or image given: figure, chart panel, table, map, diagram, image. Ignore running text and logos. For each item give:
- label exactly as printed ("Fig. 4", "Table B1", "Figure 1"); a multi-panel figure becomes ONE item PER PANEL, same label, with the panel's title in `panel` (for example "Mixtral"); otherwise panel is "".
- kind: one of chart_panel, table, map, diagram, image.
- caption: the caption text as printed.
- bbox: [x0, y0, x1, y1] as fractions of the image width and height (0 to 1, origin top-left), covering the item together with its axis labels, legend and caption.
- description: three or four plain sentences that make the item findable by a text search engine: name the quantity shown and its unit; what is compared (which models, systems, countries, companies, scenarios); the conditions (hardware, year or period, region, dataset, workload) as printed on the item or in its caption; and two or three headline numbers in words (the largest, the smallest, a notable ratio or trend). Use the words a reader would use in a question, and the item's own terms.
- notes: footnotes, "continued" marks, units or scale notes, markers such as asterisks explained under the item, and anything printed on the item that is not part of the grid or table; "" if none.

Charts (kind chart_panel): chart_type; x_axis and y_axis (name, unit, range as printed, e.g. "0 to 8"); categories (the x labels in order, exactly as printed); series (the legend entries); and a FULL grid: one cell for every series x category. value is digits only (unit in `unit`); source is "printed" when the number is written on the chart or axis, "estimated" when you read it from the geometry against the axis ticks and gridlines. For stacked bars give one cell per segment AND one extra cell per category with series "total" for the bar's full height. Estimates must be as precise as the axis allows: locate each bar top against the nearest gridlines and interpolate.

Tables (kind table): a full transcription: header rows, then every body row, every cell exactly as printed (keep forms like "<0.01"), one list per row, same number of cells in every row.

Maps and diagrams: every printed label as a `labels` entry. Where there is a legend, status is the legend class whose marker matches the label's marker (match colours carefully); otherwise "".
Leave lists empty when they do not apply. Never invent items that are not on the image.

For a whole page also give section_heading (the section or chapter heading in force on this page, as printed in the running text or header; "" if none is visible) and figure_summaries: one entry per figure or table label (not per panel) with a summary of two or three sentences across all its panels, including comparisons between panels (for example how the two models or two settings differ) and the unit of the values. For a single crop leave both empty."""

MAX_IMAGE_BYTES = 7_000_000   # API limit is 10 MB of base64 (= 7.5 MB raw); larger renders are sent as JPEG at the same dpi

def image_payload(path):
    """(base64, media_type, note). PNG as is; a PNG over MAX_IMAGE_BYTES is re-encoded as JPEG (quality 90, then 75) at the same pixels."""
    raw = pathlib.Path(path).read_bytes(); note = "png"
    if len(raw) > MAX_IMAGE_BYTES:
        pix = fitz.Pixmap(str(path))
        for q in (90, 75, 60):
            raw = pix.tobytes("jpeg", jpg_quality=q); note = f"jpeg{q}"
            if len(raw) <= MAX_IMAGE_BYTES: break
        return base64.b64encode(raw).decode(), "image/jpeg", note
    return base64.b64encode(raw).decode(), "image/png", note

def b64png(path): return image_payload(path)[0]

def render_page(doc, n):
    RENDER.mkdir(parents=True, exist_ok=True); out = RENDER / f"{doc}_p{n}.png"
    if not out.exists(): fitz.open(ROOT / "data/corpus" / f"{doc}.pdf")[n - 1].get_pixmap(dpi=PAGE_DPI).save(out)
    return out

# ---------------------------------------------------------------- model calls
_or = _an = None
import threading; _an_lock = threading.Lock()
def call(model_key, image_path, text, schema):
    """One vision call; returns (parsed object, usage dict with cost in USD)."""
    global _or, _an
    mid = MODELS[model_key]; b64, mtype, enc = image_payload(image_path)
    if "/" in mid:
        import openai
        if _or is None: _or = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"], max_retries=3, timeout=600)
        r = _or.chat.completions.parse(model=mid, max_tokens=16000,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": f"data:{mtype};base64,{b64}"}}]}],
                response_format=schema, extra_body={"provider": {"require_parameters": True}, "usage": {"include": True}})
        ch = r.choices[0]; p = ch.message.parsed
        if p is None: raise RuntimeError(f"no parsed output: finish={ch.finish_reason}")
        u = r.usage; return p, dict(input=u.prompt_tokens, output=u.completion_tokens, cost=float(getattr(u, "cost", 0) or 0), provider=getattr(r, "provider", None))
    import anthropic
    with _an_lock:   # one client for all threads: the login's refresh token rotates, and parallel first calls each refreshing it broke 3 of 4 calls
        if _an is None: _an = anthropic.Anthropic(max_retries=3, timeout=180)   # a stalled stream fails after 3 min and is retried, instead of hanging 10 min
    # Streaming with a 64k cap (Haiku 5.5 allows 128k): the first pilot's cap of 16k was reached to within 85 tokens by one page
    # (thinking counts against it). A response that still hits the cap is an error, never a silently shortened inventory.
    with _an.messages.stream(model=mid, max_tokens=MAX_OUT, system=SYSTEM, output_config={"effort": "medium"},
            messages=[{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": mtype, "data": b64}}, {"type": "text", "text": text}]}],
            output_format=schema) as st:
        r = st.get_final_message()
    if r.stop_reason == "max_tokens": raise RuntimeError(f"output cut at max_tokens={MAX_OUT}")
    if r.parsed_output is None: raise RuntimeError(f"no parsed output: stop={r.stop_reason}")
    pi, po = ANTHROPIC_PRICE[mid]; u = r.usage
    return r.parsed_output, dict(input=u.input_tokens, output=u.output_tokens, cost=(u.input_tokens * pi + u.output_tokens * po) / 1e6, stop=r.stop_reason, image=enc)

def page_mode(model_key, doc, n):
    out = PILOT / model_key / f"page_{doc}_p{n}.json"
    if out.exists(): return json.load(open(out))
    out.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    p, u = call(model_key, render_page(doc, n), f"Document {doc}, page {n}, rendered at {PAGE_DPI} dpi. Inventory every item on this page and read it fully.", PageOut)
    rec = dict(model=MODELS[model_key], mode="page", dpi=PAGE_DPI, doc=doc, page=n, seconds=round(time.time() - t0, 1), usage=u, **p.model_dump())   # inventory + section_heading + figure_summaries
    out.write_text(json.dumps(rec, indent=1)); return rec

# ---------------------------------------------------------------- crops
def norm_label(s): return re.sub(r"[.:]", "", s.lower()).replace("figure", "fig").replace("fig ", "fig ").strip()
def is_accept(doc, n, label):
    nl = norm_label(label).replace("fig", "figure") if norm_label(label).startswith("fig") and not norm_label(label).startswith("figure") else norm_label(label)
    return any(norm_label(a).replace("fig", "figure") == nl for a in ACCEPT[(doc, n)]) or any(norm_label(a) == norm_label(label) for a in ACCEPT[(doc, n)])

def page_rects(pg):
    """Drawing and image rectangles, each grown by 1 point so that table rules (zero-height lines) are real rectangles."""
    return [fitz.Rect(d.x0 - 1, d.y0 - 1, d.x1 + 1, d.y1 + 1) for d in [x["rect"] for x in pg.get_drawings()] + [pg.get_image_bbox(im) for im in pg.get_images(full=True)]]

def caption_fallback(pg, label, reach=230):
    """When the model's bbox is unusable: the drawings and images within `reach` points above (or below) the caption
    anchor of `label`, in its column. Picks the side with more drawn area."""
    W = pg.rect.width; best = None; head = re.sub(r"\s+", " ", label.strip())
    for a in (pg.search_for(head) or [])[:6] if head else []:
        col = fitz.Rect(max(0, a.x0 - 400), 0, min(W, a.x1 + 400), pg.rect.height)
        for region in (fitz.Rect(col.x0, a.y0 - reach, col.x1, a.y0 + 2), fitz.Rect(col.x0, a.y1 - 2, col.x1, a.y1 + reach)):
            inside = [d for d in page_rects(pg) if region.contains(d) and d.width * d.height < 0.5 * W * pg.rect.height]
            if not inside: continue
            u = fitz.Rect(inside[0])
            for d in inside[1:]: u |= d
            area = u.width * u.height
            if best is None or area > best[0]: best = (area, u)
    return best[1] if best else None

def crop_rect(pg, bbox, label):
    """Page-mode bbox (fractions) -> PyMuPDF rect widened to touching drawings/images of similar size and the caption line,
    padded. A bbox that is not four fractions in [0, 1] (Gemini sometimes mixes in page points) falls back to the caption."""
    W, H = pg.rect.width, pg.rect.height
    usable = len(bbox) == 4 and all(0 <= v <= 1 for v in bbox) and bbox[2] - bbox[0] > 0.03 and bbox[3] - bbox[1] > 0.02
    r = fitz.Rect(bbox[0] * W, bbox[1] * H, bbox[2] * W, bbox[3] * H) if usable else caption_fallback(pg, label)
    if r is None or r.is_empty: return None
    for d in page_rects(pg):   # widen to drawings that overlap and are not much bigger than the item (a frame around all panels is skipped)
        if d.intersects(r) and d.height <= 1.3 * r.height and d.width <= 1.3 * r.width: r |= d
    head = re.sub(r"\s+", " ", label.strip())
    for a in (pg.search_for(head) or [])[:6] if head else []:   # caption line just below (or inside) the item; search_for("") returns None (unlabelled items)
        if r.y0 - 5 <= a.y0 <= r.y1 + 40 and a.x0 >= r.x0 - 150 and a.x1 <= r.x1 + 150: r |= fitz.Rect(min(r.x0, a.x0), a.y0, max(r.x1, a.x1), a.y1)
    r = fitz.Rect(r.x0 - 10, r.y0 - 10, r.x1 + 10, r.y1 + 10) & pg.rect
    return r

def crop_mode(model_key, doc, n, item, idx):
    slug = re.sub(r"[^a-z0-9]+", "", (item["label"] + item.get("panel", "")).lower())[:24] or f"item{idx}"
    out = PILOT / model_key / f"crop_{doc}_p{n}_{slug}.json"
    if out.exists(): return json.load(open(out))
    pg = fitz.open(ROOT / "data/corpus" / f"{doc}.pdf")[n - 1]; r = crop_rect(pg, item["bbox"], item["label"])
    if r is None: return dict(model=MODELS[model_key], mode="crop", dpi=CROP_DPI, doc=doc, page=n, item=item["label"], panel=item.get("panel", ""), error="unusable bbox", bbox=item["bbox"])
    (CROPS / model_key).mkdir(parents=True, exist_ok=True); png = CROPS / model_key / f"{doc}_p{n}_{slug}.png"
    pg.get_pixmap(dpi=CROP_DPI, clip=r).save(png); t0 = time.time()
    p, u = call(model_key, png, f"Document {doc}, page {n}: this is a crop at {CROP_DPI} dpi of the item {item['label']}" + (f", panel {item['panel']}" if item.get("panel") else "") + ". Read it fully; the whole crop is one item (one panel).", Item)
    rec = dict(model=MODELS[model_key], mode="crop", dpi=CROP_DPI, doc=doc, page=n, item=item["label"], panel=item.get("panel", ""), bbox_page=item["bbox"],
               crop_rect=[round(v, 1) for v in r], crop_png=str(png.relative_to(ROOT)), seconds=round(time.time() - t0, 1), usage=u, read=p.model_dump())
    out.write_text(json.dumps(rec, indent=1)); return rec

# ---------------------------------------------------------------- scoring
def cat_key(s):
    s = s.lower(); m = re.search(r"(dense|sparse)[^0-9]*(\d+)", s); return f"{m.group(1)}{m.group(2)}" if m else re.sub(r"[^a-z0-9]", "", s)
def ser_key(s):
    s = re.sub(r"[^a-z0-9]", "", s.lower()); return "total" if s in ("", "total", "sum", "all", "totalbar") else s
def fnum(s):
    m = re.search(r"-?\d[\d,]*\.?\d*", str(s).replace("−", "-")); return float(m.group(0).replace(",", "")) if m else None
def fig_num(label):
    m = re.search(r"(?:fig|figure)\.?\s*([A-Z]?\d+)", label, re.I); return m.group(1) if m else None

def items_for(model_key, mode, doc, n):
    """Items read by this model in this mode for the page: (item dict, source file)."""
    if mode == "page":
        f = PILOT / model_key / f"page_{doc}_p{n}.json"
        return [(it, f.name) for it in json.load(open(f))["inventory"]] if f.exists() else []
    out = []
    for f in sorted((PILOT / model_key).glob(f"crop_{doc}_p{n}_*.json")):
        rec = json.load(open(f))
        if "read" in rec: out.append((rec["read"], f.name))
    return out

def score_charts(model_key, mode):
    rows = []
    for e in EYE["charts"]:
        cands = []
        for it, src in items_for(model_key, mode, e["doc"], e["page"]):
            if fig_num(it["label"]) != str(e["figure"]): continue
            blob = (it.get("panel", "") + " " + it["label"] + " " + it["caption"]).lower()
            for ch in it["charts"]:
                blob2 = blob + " " + " ".join(ch["series"]).lower()
                for c in ch["grid"]:
                    if cat_key(c["category"]) == e["category"] and ser_key(c["series"]) == ser_key(e["series"]):
                        panel_ok = e["panel"].lower() in (it.get("panel", "") + " " + it["label"] + " " + c["series"] + " " + c["category"]).lower() or (e["panel"].lower() in blob2 and not any(p in blob2 for p in ("mixtral", "mamba") if p != e["panel"].lower()))
                        if panel_ok: cands.append((fnum(c["value"]), c["source"], src))
        v = next((c for c in cands if c[0] is not None), None)
        err = abs(v[0] - e["value"]) / e["value"] if v else None
        rows.append(dict(model=model_key, mode=mode, doc=e["doc"], page=e["page"], figure=f"Fig. {e['figure']}", panel=e["panel"], series=e["series"], category=e["category"],
                         eye=e["value"], read=v[0] if v else None, source=v[1] if v else "", rel_err=err, ok=err is not None and err <= EYE["tolerance"]))
    return rows

def table_truth(doc, n, label):
    lines = fitz.open(ROOT / "data/corpus" / f"{doc}.pdf")[n - 1].get_text().split("\n")
    end = next(i for i, l in enumerate(lines) if l.startswith(label)); start = lines.index("Model")
    body = lines[start + 6:end]
    return [lines[start:start + 6]], [body[i:i + 6] for i in range(0, len(body), 6)]
def ncell(s): return re.sub(r"\s+", " ", str(s)).strip().replace("< ", "<").lower()

def score_tables(model_key, mode):
    rows = []
    for e in EYE["tables"]:
        header, truth = table_truth(e["doc"], e["page"], e["label"])
        got = None
        for it, src in items_for(model_key, mode, e["doc"], e["page"]):
            if norm_label(it["label"]) == norm_label(e["label"]) and it["tables"]: got = (it["tables"][0], src); break
        if got is None:
            rows.append(dict(model=model_key, mode=mode, table=e["label"], found=False, rows_truth=len(truth), rows_read=0, cells_wrong=None, check_row_ok=False, ok=False)); continue
        t, src = got; read = [[ncell(c) for c in r] for r in t["rows"]]
        wrong = 0; detail = []
        for i, tr in enumerate(truth):
            tr = [ncell(c) for c in tr]; rr = read[i] if i < len(read) else []
            for j, c in enumerate(tr):
                if j >= len(rr) or rr[j] != c: wrong += 1; detail.append((i, j, c, rr[j] if j < len(rr) else None))
        chk = [ncell(c) for c in e["check_row"]]
        rows.append(dict(model=model_key, mode=mode, table=e["label"], found=True, rows_truth=len(truth), rows_read=len(read), cells_wrong=wrong,
                         check_row_ok=chk in read, ok=wrong == 0 and len(read) == len(truth), wrong_cells=detail[:8], src=src))
    return rows

def score_maps(model_key, mode):
    from rapidfuzz import fuzz
    rows = []
    for e in EYE["maps"]:
        labels = []
        for it, src in items_for(model_key, mode, e["doc"], e["page"]):
            if norm_label(it["label"]) == norm_label(e["label"]) or it["kind"] == "map": labels += it["labels"]
        res = {}
        for name, exp in e["projects"].items():
            best = max(labels, key=lambda l: fuzz.partial_ratio(name.lower(), l["name"].lower()), default=None)
            if best and fuzz.partial_ratio(name.lower(), best["name"].lower()) >= 80: res[name] = (best["status"], best["status"].strip().lower() == exp.lower())
            else: res[name] = ("", False)
        rows.append(dict(model=model_key, mode=mode, map=e["label"], labels_read=len(labels), with_status=sum(1 for s, _ in res.values() if s.strip()),
                         agree_eye=sum(1 for _, a in res.values() if a), n=len(e["projects"]), ok=all(s.strip() for s, _ in res.values()), detail=res))
    return rows

def cost_of(model_key, mode, doc, n):
    if mode == "page":
        f = PILOT / model_key / f"page_{doc}_p{n}.json"; return json.load(open(f))["usage"]["cost"] if f.exists() else None
    fs = list((PILOT / model_key).glob(f"crop_{doc}_p{n}_*.json")); recs = [json.load(open(f)) for f in fs]
    return sum(r["usage"]["cost"] for r in recs if "usage" in r) if recs else None

def report(models):
    import pandas as pd
    charts = pd.DataFrame([r for m in models for mode in ("page", "crop") for r in score_charts(m, mode)])
    tables = [r for m in models for mode in ("page", "crop") for r in score_tables(m, mode)]
    maps = [r for m in models for mode in ("page", "crop") for r in score_maps(m, mode)]
    L = []; say = lambda s="": L.append(s)
    say("# Vision pilot\n"); say(f"Models: " + ", ".join(f"{k} = `{MODELS[k]}`" for k in models) + f". Page mode {PAGE_DPI} dpi, crop mode {CROP_DPI} dpi. Tolerance {EYE['tolerance']:.0%} of the eye reading.\n")
    say("## Summary: model x mode x page\n"); say("| Model | Mode | Page | Items | Result | Pass | Cost USD |"); say("|---|---|---|---|---|---|---|")
    for m in models:
        for mode in ("page", "crop"):
            for doc, n in PAGES:
                parts, passed = [], True
                cs = charts[(charts.model == m) & (charts["mode"] == mode) & (charts.doc == doc) & (charts.page == n)] if len(charts) else charts
                for (fig, panel), g in cs.groupby(["figure", "panel"]):
                    worst = g.rel_err.max() if g.rel_err.notna().all() else None
                    parts.append(f"{fig} {panel}: {int(g.ok.sum())}/{len(g)} within tol" + (f", worst {worst:.0%}" if worst is not None else ", missing"))
                    passed &= bool(g.ok.all())
                for t in [t for t in tables if t["model"] == m and t["mode"] == mode and EYE["tables"][0]["doc"] == doc]:
                    parts.append(f"{t['table']}: " + (f"{t['rows_read']}/{t['rows_truth']} rows, {t['cells_wrong']} cells wrong, check row {'ok' if t['check_row_ok'] else 'WRONG'}" if t["found"] else "not found")); passed &= t["ok"]
                for mp in [x for x in maps if x["model"] == m and x["mode"] == mode and EYE["maps"][0]["doc"] == doc]:
                    parts.append(f"{mp['map']}: {mp['with_status']}/{mp['n']} projects with a status, {mp['agree_eye']} agree with the eye reading"); passed &= mp["ok"]
                c = cost_of(m, mode, doc, n)
                say(f"| {m} | {mode} | {doc} p{n} | {ACCEPT[(doc, n)]} | {'; '.join(parts) or 'no output'} | {'PASS' if passed and parts else 'FAIL'} | {c:.3f} |" if c is not None else f"| {m} | {mode} | {doc} p{n} | {ACCEPT[(doc, n)]} | no output | - | - |")
    say("\n## Chart readings, bar by bar\n"); say("| Model | Mode | Figure | Panel | Series | Bar | Eye | Read | Source | Error |"); say("|---|---|---|---|---|---|---|---|---|---|")
    for r in charts.itertuples():
        say(f"| {r.model} | {r.mode} | {r.figure} | {r.panel} | {r.series} | {r.category} | {r.eye} | {r.read if r.read is not None else '-'} | {r.source} | {f'{r.rel_err:.0%}' if r.rel_err is not None else 'missing'}{'' if r.ok else ' X'} |")
    say("\n## Table B1\n")
    for t in tables: say(f"- {t['model']} {t['mode']}: " + json.dumps({k: v for k, v in t.items() if k not in ('model', 'mode')}, default=str))
    say("\n## Map\n")
    for mp in maps: say(f"- {mp['model']} {mp['mode']}: " + json.dumps(mp["detail"]))
    say("\n## Cost per model (all calls)\n")
    for m in models:
        recs = [json.load(open(f)) for f in (PILOT / m).glob("*.json")]
        say(f"- {m}: {len(recs)} calls, {sum(r['usage']['cost'] for r in recs if 'usage' in r):.3f} USD, {sum(r.get('seconds', 0) for r in recs):.0f} s")
    txt = "\n".join(L); (PILOT / "results.md").write_text(txt + "\n"); charts.to_csv(PILOT / "chart_readings.csv", index=False); print(txt)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default="flash,pro,claude"); ap.add_argument("--score-only", action="store_true"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--modes", default="page,crop")
    a = ap.parse_args(); models = a.models.split(",")
    if not a.score_only:
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(page_mode, m, d, n): (m, d, n) for m in models for d, n in PAGES}
            for f in as_completed(futs):
                m, d, n = futs[f]
                try: r = f.result(); print(f"page  {m:7s} {d} p{n}: {len(r['inventory'])} items, {r['usage']['cost']:.3f} USD, {r['seconds']}s", flush=True)
                except Exception as e: print(f"FAILED page {m} {d} p{n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        jobs = []
        for m in (models if "crop" in a.modes.split(",") else []):
            for d, n in PAGES:
                f = PILOT / m / f"page_{d}_p{n}.json"
                if not f.exists(): continue
                for i, it in enumerate(json.load(open(f))["inventory"]):
                    if is_accept(d, n, it["label"]): jobs.append((m, d, n, it, i))
        print(f"{len(jobs)} crop calls", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(crop_mode, *j): j for j in jobs}
            for f in as_completed(futs):
                m, d, n, it, i = futs[f]
                try: r = f.result(); print(f"crop  {m:7s} {d} p{n} {it['label']} {it.get('panel','')}: " + (f"{r['usage']['cost']:.3f} USD, {r['seconds']}s" if "usage" in r else r.get("error")), flush=True)
                except Exception as e: print(f"FAILED crop {m} {d} p{n} {it['label']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        print(f"calls done in {time.time() - t0:.0f}s\n", flush=True)
    report(models)
