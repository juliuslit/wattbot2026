"""The vision pass: Claude Haiku 5.5 reads every page of the corpus (page read at 200 dpi: inventory, axes, legend,
description, summaries, bounding boxes), then every inventoried item as a 300 dpi crop (the values of record).
Reuses the schema, prompt, model call and crop geometry of scripts/vision_pilot.py (schema v2 + tightened description).

Outputs, one JSON per call, resumable (a finished call is never repeated; never overwrites):
  data/figures/pages_haiku_v2/<doc>_p<N>.json                    page reads
  data/figures/items_haiku_v2/<doc>_p<N>_i<idx>_<slug>.json      crop reads (values of record)
  data/figures/crops/haiku_v2/<doc>_p<N>_i<idx>_<slug>.png       per-item crop that was read (300 dpi)
  data/figures/crops/haiku_v2/<doc>_p<N>_<label>_full.png        whole-figure crop (all panels + caption) for image attachment, when a label has several items
  data/figures/render200/<doc>_p<N>.png                          page renders (200 dpi)
  data/figures/log_haiku_v2.txt, data/figures/failed_haiku_v2.jsonl
Stops after 5 consecutive failed calls. One Anthropic client, streaming, 64k output cap (see vision_pilot.call).
Usage: vision_pass.py [--workers 6] [--limit N] [--docs a,b] [--pages doc:N,doc:M]
"""
import argparse, json, pathlib, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import fitz
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import vision_pilot as vp

ROOT = vp.ROOT; FIG = ROOT / "data/figures"
PAGES_DIR = FIG / "pages_haiku_v2"; ITEMS_DIR = FIG / "items_haiku_v2"; CROPS = FIG / "crops/haiku_v2"; RENDER = FIG / "render200"
LOG = FIG / "log_haiku_v2.txt"; FAILED = FIG / "failed_haiku_v2.jsonl"
MODEL_KEY = "haiku"; STOP_AFTER = 5
for d in (PAGES_DIR, ITEMS_DIR, CROPS, RENDER): d.mkdir(parents=True, exist_ok=True)

_lock = threading.Lock(); _consec = 0; _stop = False
_tot = dict(page_calls=0, item_calls=0, cost=0.0, failed=0, max_out=0)

def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    with _lock:
        print(line, flush=True)
        with open(LOG, "a") as f: f.write(line + "\n")

def note_result(ok, err=None, rec=None):
    global _consec, _stop
    with _lock:
        if ok:
            _consec = 0; _tot["cost"] += rec["usage"]["cost"]; _tot["max_out"] = max(_tot["max_out"], rec["usage"]["output"])
        else:
            _consec += 1; _tot["failed"] += 1
            with open(FAILED, "a") as f: f.write(json.dumps(err) + "\n")
            if _consec >= STOP_AFTER: _stop = True

def render_page(doc, n):
    out = RENDER / f"{doc}_p{n}.png"
    if not out.exists(): fitz.open(ROOT / "data/corpus" / f"{doc}.pdf")[n - 1].get_pixmap(dpi=vp.PAGE_DPI).save(out)
    return out

def slug(s, k=24): return re.sub(r"[^a-z0-9]+", "", s.lower())[:k]

MAX_RESENDS = 2   # re-send twice at most, then mark incomplete

def next_version(d, base):
    """Path for a re-send: <base>_r1.json, _r2.json (existing files are never overwritten). After MAX_RESENDS versions,
    returns the latest existing one, so the caller reuses it instead of calling the model again."""
    k = 1
    while (d / f"{base}_r{k}.json").exists(): k += 1
    return d / f"{base}_r{k}.json" if k <= MAX_RESENDS else d / f"{base}_r{k-1}.json"

def page_read(doc, n, resend=False):
    out = next_version(PAGES_DIR, f"{doc}_p{n}") if resend else PAGES_DIR / f"{doc}_p{n}.json"
    if out.exists(): return json.load(open(out)), False
    if _stop: return None, False
    t0 = time.time()
    try:
        p, u = vp.call(MODEL_KEY, render_page(doc, n), f"Document {doc}, page {n}, rendered at {vp.PAGE_DPI} dpi. Inventory every item on this page and read it fully.", vp.PageOut)
    except Exception as e:
        note_result(False, dict(kind="page", doc=doc, page=n, error=f"{type(e).__name__}: {str(e)[:300]}", t=time.time()))
        log(f"FAILED page {doc} p{n}: {type(e).__name__}: {str(e)[:160]}"); return None, False
    rec = dict(model=vp.MODELS[MODEL_KEY], mode="page", dpi=vp.PAGE_DPI, doc=doc, page=n, seconds=round(time.time() - t0, 1), usage=u, **p.model_dump())
    out.write_text(json.dumps(rec, indent=1)); note_result(True, rec=rec)
    with _lock: _tot["page_calls"] += 1
    return rec, True

def item_read(doc, n, pg, item, idx, resend=False):
    sl = slug(item["label"] + item.get("panel", "")) or f"item{idx}"
    out = next_version(ITEMS_DIR, f"{doc}_p{n}_i{idx}_{sl}") if resend else ITEMS_DIR / f"{doc}_p{n}_i{idx}_{sl}.json"
    if out.exists(): return json.load(open(out))
    if _stop: return None
    try: r = vp.crop_rect(pg, item["bbox"], item["label"]); gerr = "unusable bbox and no caption anchor"
    except Exception as e: r = None; gerr = f"crop geometry: {type(e).__name__}: {str(e)[:120]}"
    if r is None:
        rec = dict(model=vp.MODELS[MODEL_KEY], mode="crop", dpi=vp.CROP_DPI, doc=doc, page=n, idx=idx, item=item["label"], panel=item.get("panel", ""), kind=item["kind"], error=gerr, bbox_page=item["bbox"])
        log(f"NOCROP {doc} p{n} i{idx} {item['label']!r}: {gerr}")
        out.write_text(json.dumps(rec, indent=1)); return rec
    png = CROPS / f"{doc}_p{n}_i{idx}_{sl}.png"
    if not png.exists(): pg.get_pixmap(dpi=vp.CROP_DPI, clip=r).save(png)
    t0 = time.time()
    try:
        p, u = vp.call(MODEL_KEY, png, f"Document {doc}, page {n}: this is a crop at {vp.CROP_DPI} dpi of the item {item['label']}" + (f", panel {item['panel']}" if item.get("panel") else "") + f" (kind {item['kind']}). Read it fully; the whole crop is one item (one panel).", vp.Item)
    except Exception as e:
        note_result(False, dict(kind="item", doc=doc, page=n, idx=idx, label=item["label"], error=f"{type(e).__name__}: {str(e)[:300]}", t=time.time()))
        log(f"FAILED item {doc} p{n} i{idx} {item['label']}: {type(e).__name__}: {str(e)[:160]}"); return None
    rec = dict(model=vp.MODELS[MODEL_KEY], mode="crop", dpi=vp.CROP_DPI, doc=doc, page=n, idx=idx, item=item["label"], panel=item.get("panel", ""), kind=item["kind"], bbox_page=item["bbox"],
               crop_rect=[round(v, 1) for v in r], crop_png=str(png.relative_to(ROOT)), seconds=round(time.time() - t0, 1), usage=u, read=p.model_dump())
    out.write_text(json.dumps(rec, indent=1)); note_result(True, rec=rec)
    with _lock: _tot["item_calls"] += 1
    return rec

def full_crops(doc, n, pg, inventory):
    """Whole-figure crop per label that has several items (panels): union of the item rects. Local, free."""
    by = {}
    for it in inventory: by.setdefault(it["label"], []).append(it)
    for label, its in by.items():
        if len(its) < 2: continue
        png = CROPS / f"{doc}_p{n}_{slug(label)}_full.png"
        if png.exists(): continue
        u = None
        for it in its:
            try: r = vp.crop_rect(pg, it["bbox"], label)
            except Exception: r = None
            if r is not None: u = r if u is None else (u | r)
        if u is not None: pg.get_pixmap(dpi=vp.CROP_DPI, clip=u).save(png)

def do_page(doc, n, resend_page=False, resend_items=()):
    """resend_page: a fresh page read (saved as _r<k>) and crop reads of all its items; resend_items: fresh crop reads of those idx only."""
    rec, fresh = page_read(doc, n, resend=resend_page)
    if rec is None: return None
    pg = fitz.open(ROOT / "data/corpus" / f"{doc}.pdf")[n - 1]
    done = 0
    for i, it in enumerate(rec["inventory"]):
        if _stop: break
        if item_read(doc, n, pg, it, i, resend=resend_page or i in resend_items) is not None: done += 1
    full_crops(doc, n, pg, rec["inventory"])
    if fresh: log(f"page {doc} p{n}: {len(rec['inventory'])} items ({done} read), {rec['usage']['cost']:.4f} USD, out {rec['usage']['output']} tok, {rec['seconds']}s")
    return rec

def all_pages(docs=None):
    for f in sorted((ROOT / "data/corpus").glob("*.pdf")):
        d = f.stem
        if docs and d not in docs: continue
        for n in range(1, len(fitz.open(f)) + 1): yield d, n

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--docs", default=""); ap.add_argument("--pages", default="")
    ap.add_argument("--resend", default="", help="data/figures/resend_haiku_v2.json from vision_checks.py: fresh reads for its pages and items")
    a = ap.parse_args()
    if a.resend:
        R = json.load(open(a.resend)); items = {}
        for d, n, i in R["items"]: items.setdefault((d, n), set()).add(i)
        pages = {tuple(x) for x in R["pages"]}
        jobs = sorted(pages | set(items))
        log(f"RESEND {len(pages)} pages, {sum(len(v) for v in items.values())} items, {a.workers} workers")
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(do_page, d, n, (d, n) in pages, items.get((d, n), set())): (d, n) for d, n in jobs}
            for f in as_completed(futs):
                try: f.result()
                except Exception as e: log(f"ERROR {futs[f]}: {type(e).__name__}: {str(e)[:200]}")
                if _stop: log("STOP: consecutive failures"); ex.shutdown(wait=False, cancel_futures=True); break
        with _lock: s = dict(_tot)
        log(f"END resend: page calls {s['page_calls']}, item calls {s['item_calls']}, cost {s['cost']:.2f} USD, failed {s['failed']}, {(time.time()-t0)/60:.0f} min"); sys.exit(0)
    if a.pages: jobs = [(x.split(":")[0], int(x.split(":")[1])) for x in a.pages.split(",")]
    else: jobs = list(all_pages(set(a.docs.split(",")) if a.docs else None))
    if a.limit: jobs = jobs[:a.limit]
    todo = [(d, n) for d, n in jobs if not (PAGES_DIR / f"{d}_p{n}.json").exists()]
    log(f"START {len(jobs)} pages in scope, {len(todo)} page reads to do, {a.workers} workers")
    t0 = time.time(); n_done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(do_page, d, n): (d, n) for d, n in jobs}
        for f in as_completed(futs):
            try: f.result()
            except Exception as e: log(f"ERROR {futs[f]}: {type(e).__name__}: {str(e)[:200]}")
            n_done += 1
            if n_done % 50 == 0 or _stop:
                with _lock: s = dict(_tot)
                log(f"PROGRESS {n_done}/{len(jobs)} pages, page calls {s['page_calls']}, item calls {s['item_calls']}, cost {s['cost']:.2f} USD, failed {s['failed']}, max out {s['max_out']}, {(time.time()-t0)/60:.0f} min")
            if _stop:
                log(f"STOP: {STOP_AFTER} consecutive failed calls; see {FAILED.name}. Re-run to resume."); ex.shutdown(wait=False, cancel_futures=True); break
    with _lock: s = dict(_tot)
    log(f"END pages {n_done}/{len(jobs)}, page calls {s['page_calls']}, item calls {s['item_calls']}, cost {s['cost']:.2f} USD, failed {s['failed']}, max out {s['max_out']} tok, {(time.time()-t0)/60:.0f} min")
