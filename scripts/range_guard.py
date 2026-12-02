"""Range guard: the last step of the pipeline, run on every submitted file (2026-12-02).

A range answer `[lo,hi]` is kept only when both end points are printed in the quoted passage (a range the source states,
e.g. "250W-350W", "15-77%", "3-4 Joules"). When they are not, the band is the model's own estimate, typically read off a
chart, and it is replaced by its midpoint. Reason: the official scorer (data/raw/Score.py) accepts a submitted range only
when both ends match the key's range to 0.1%; a single number inside the key's band is accepted. A made-up band therefore
scores zero even when it contains the right value, while its midpoint scores whenever the key is a band around it.

The rule is uniform, deterministic and makes no model calls. Free check before adoption (`--check`): on every stored train
run, 783 printed ranges are left alone and the 269 converted rows change no score (0 fixed, 0 broken); no two-value list
key `(a,b)` is touched, because the model quotes both values for those. On the three final test files it converts q030 and
q091 (midpoints inside the files' own bands) and, in test_V5layoutD2judge, q561 `[0.95,1.1]` -> 1.025.

Usage:
  .venv/bin/python scripts/range_guard.py --check                      # free check over every stored run
  .venv/bin/python scripts/range_guard.py --run test_V3judge --out test_V3judge_rg
Output: data/runs/<out>/submission.csv (every row copied; converted rows get the midpoint and a note appended to the
explanation) and data/runs/<out>/range_guard.txt (the rows changed).
"""
import argparse, glob, math, re, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NUM = re.compile(r"\d[\d,]*\.?\d*")
SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12, "kilowatt": 1e3, "kw": 1e3, "mw": 1e6, "gw": 1e9, "k": 1e3}

def numbers(text):
    """Every number printed in text, plus its scaled value when a scale word follows (1 Kilowatt -> 1 and 1000)."""
    out = []; s = str(text)
    for m in NUM.finditer(s):
        try: v = float(m.group().replace(",", ""))
        except ValueError: continue
        out.append(v)
        tail = s[m.end():m.end() + 12].strip().lower()
        for w, f in SCALE.items():
            if tail.startswith(w): out.append(v * f)
    return out

def parse_range(value):
    v = str(value).strip()
    if not (v.startswith("[") and v.endswith("]")): return None
    parts = v[1:-1].split(",")
    if len(parts) != 2: return None
    try: lo, hi = float(parts[0]), float(parts[1])
    except ValueError: return None
    return lo, hi

def printed(lo, hi, quote):
    q = numbers(quote)
    near = lambda x: any(math.isclose(x, v, rel_tol=1e-3, abs_tol=1e-9) for v in q)
    return near(lo) and near(hi)

def guard_row(row):
    """(new_value, note) or None when the row is left alone."""
    r = parse_range(row["answer_value"])
    if r is None or printed(*r, row["supporting_materials"]): return None
    lo, hi = r; mid = (lo + hi) / 2
    return format(mid, ".10g"), f"(Range guard: the band [{lo:g},{hi:g}] was an estimate, not a range printed in the quote; submitted as its midpoint.)"

def apply(run, out):
    src = ROOT / "data/runs" / run / "submission.csv"; dst = ROOT / "data/runs" / out
    dst.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(src); changed = []
    for i, row in df.iterrows():
        g = guard_row(row)
        if g:
            changed.append(f"{row['id']}: {row['answer_value']} -> {g[0]}")
            df.at[i, "answer_value"] = g[0]
            df.at[i, "explanation"] = f"{row['explanation']} {g[1]}"
    df.to_csv(dst / "submission.csv", index=False)
    (dst / "range_guard.txt").write_text(f"source: data/runs/{run}/submission.csv\nrows changed: {len(changed)}\n" + "\n".join(changed) + "\n")
    print(f"{run} -> {out}: {len(df)} rows, {len(changed)} changed"); [print("  " + c) for c in changed]

def check():
    sys.path.insert(0, str(ROOT / "data/raw")); import Score
    qa = pd.read_csv(ROOT / "data/raw/train_QA.csv").set_index("id")
    ok = lambda k, s: bool((lambda b: b["val"] if isinstance(b, dict) else b[0])(Score.row_bits(k, s)))
    left = fixed = broken = same = 0; touched = set(); lists = set()
    for f in glob.glob(str(ROOT / "data/runs/train_*/submission.csv")):
        s = pd.read_csv(f).set_index("id")
        for q, r in s.iterrows():
            if q not in qa.index or parse_range(r.answer_value) is None: continue
            g = guard_row(r)
            if g is None: left += 1; continue
            touched.add(q); r2 = r.copy(); r2["answer_value"] = g[0]
            b, a = ok(qa.loc[q], r), ok(qa.loc[q], r2)
            if str(qa.loc[q].answer_value).startswith("("): lists.add(q)
            fixed += (not b and a); broken += (b and not a); same += (b == a)
    print(f"train runs: printed ranges left alone {left}; converted rows {fixed + broken + same}: fixed {fixed}, broken {broken}, unchanged {same}; questions {sorted(touched)}; list-type keys touched: {sorted(lists) or 'none'}")
    seen = {}
    for f in glob.glob(str(ROOT / "data/runs/test_*/submission.csv")):
        t = Path(f).parent.name
        if "broken" in t: continue
        s = pd.read_csv(f).set_index("id")
        for q, r in s.iterrows():
            g = guard_row(r) if parse_range(r.answer_value) is not None else None
            if g: seen.setdefault((q, str(r.answer_value), g[0]), []).append(t)
    print("test runs, distinct conversions:"); [print(f"  {q} {v} -> {m} in {len(ts)} run(s)") for (q, v, m), ts in sorted(seen.items())]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); ap.add_argument("--run"); ap.add_argument("--out")
    a = ap.parse_args()
    if a.check: check()
    elif a.run and a.out: apply(a.run, a.out)
    else: ap.error("use --check, or --run <tag> --out <tag>")
