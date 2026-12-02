"""Download every source document in metadata.csv into data/corpus/<id>.pdf."""
import sys, time, re, pathlib, urllib.request, urllib.error
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "corpus"
OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research corpus fetcher)"}

def pdf_url(u: str) -> str:
    u = u.strip()
    m = re.match(r"https?://arxiv\.org/abs/(.+)$", u)
    if m:
        return f"https://arxiv.org/pdf/{m.group(1)}"
    return u

def fetch(url, dest, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
            if not data.startswith(b"%PDF") and len(data) < 20000:
                return f"not-pdf ({len(data)} bytes)"
            dest.write_bytes(data)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and i < tries - 1:
                time.sleep(10 * (i + 1)); continue
            return f"http {e.code}"
        except Exception as e:
            if i < tries - 1:
                time.sleep(3); continue
            return f"err {e}"

m = pd.read_csv(ROOT / "data" / "raw" / "metadata.csv")
rows = []
for _, r in m.iterrows():
    dest = OUT / f"{r['id']}.pdf"
    if dest.exists() and dest.stat().st_size > 1000:
        rows.append((r["id"], "cached", dest.stat().st_size)); continue
    url = pdf_url(str(r["url"]))
    status = fetch(url, dest)
    rows.append((r["id"], status, dest.stat().st_size if dest.exists() else 0))
    print(f"{r['id']:22s} {status:20s} {url}", flush=True)
    if "arxiv.org" in url:
        time.sleep(1.5)  # arXiv rate limit courtesy

log = pd.DataFrame(rows, columns=["id", "status", "bytes"])
log.to_csv(ROOT / "data" / "logs" / "corpus_fetch_log.csv", index=False)
print(log["status"].value_counts())
