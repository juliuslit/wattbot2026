"""Extract text from every corpus PDF with several extractors.
Output: data/text/<extractor>/<id>.txt  (pages separated by \f)"""
import pathlib, sys, time, warnings
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
PDFS = sorted((ROOT / "data" / "corpus").glob("*.pdf"))

def pymupdf_plain(p):
    import fitz
    with fitz.open(p) as d:
        return "\f".join(pg.get_text("text") for pg in d)

def pymupdf_blocks(p):
    # sort=True orders blocks top-to-bottom, left-to-right: handles 2-column layouts better
    import fitz
    with fitz.open(p) as d:
        return "\f".join(pg.get_text("text", sort=True) for pg in d)

def pdfplumber_layout(p):
    import pdfplumber
    out = []
    with pdfplumber.open(p) as d:
        for pg in d.pages:
            out.append(pg.extract_text(x_tolerance=1.5, y_tolerance=3) or "")
    return "\f".join(out)

EXTRACTORS = {"pymupdf": pymupdf_plain, "pymupdf_sorted": pymupdf_blocks, "pdfplumber": pdfplumber_layout}
which = sys.argv[1:] or list(EXTRACTORS)
for name in which:
    fn = EXTRACTORS[name]
    out = ROOT / "data" / "text" / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); fails = []
    for p in PDFS:
        dst = out / (p.stem + ".txt")
        if dst.exists(): continue
        try:
            dst.write_text(fn(p))
        except Exception as e:
            fails.append((p.stem, str(e)[:80]))
    print(f"{name}: {len(PDFS)-len(fails)} ok, {len(fails)} failed, {time.time()-t0:.0f}s", fails, flush=True)
