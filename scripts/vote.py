"""Majority vote over several runs of the same configuration. No API calls.

Usage: vote.py --runs tag1 tag2 tag3 [--min-agree 2] [--no-union-refs] [--out tag]
Rule per question: take the most common non-blank answer_value across runs. A non-blank value
replaces blanks only if at least --min-agree runs agree on it (or no run was blank); otherwise
the answer is blank. ref_id is the union of the citations of the runs that gave the winning value.
With --out, writes data/runs/<tag>/submission.csv; on train it also prints the official score.

Adaptive vote: runs may cover only part of the questions (generate.py --ids).
Each question is voted over the runs that contain it. `--disagree` prints the comma-separated ids on
which the given runs do not all agree (a blank counts as a disagreement with a value), for the extra calls.
"""
import argparse, ast, io, contextlib, pathlib, sys
from collections import Counter
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--min-agree", type=int, default=2)
ap.add_argument("--no-union-refs", action="store_true"); ap.add_argument("--out", default=None)
ap.add_argument("--disagree", action="store_true", help="print the ids where the runs disagree and exit")
args = ap.parse_args()
meta = pd.read_csv(ROOT/"data"/"raw"/"metadata.csv").set_index("id")
runs = [pd.read_csv(ROOT/"data"/"runs"/t/"submission.csv").set_index("id") for t in args.runs]
train = set(runs[0].index) <= set(pd.read_csv(ROOT/"data"/"raw"/"train_QA.csv").id)

def score(sub):
    sys.path.insert(0, str(ROOT/"data"/"raw")); import Score
    sol = pd.read_csv(ROOT/"data"/"raw"/"train_QA.csv"); sol = sol[sol.id.isin(sub.index)]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): s = Score.score(sol.copy(), sub.reset_index().copy(), "id")
    score.last_report = buf.getvalue(); return s

def key(v):
    """Grouping key: numbers agree when equal to 3 significant digits (the scorer's tolerance), text case-insensitively."""
    try: return f"{float(v):.3g}"
    except ValueError: return v.strip().lower()

if args.disagree:
    ids = [q for q in runs[0].index if len({key(str(r.loc[q].answer_value)) for r in runs if q in r.index}) > 1]
    print(",".join(ids)); print(f"{len(ids)} of {len(runs[0].index)} questions disagree", file=sys.stderr); sys.exit(0)
out = []
for qid in runs[0].index:
    rows = [r.loc[qid] for r in runs if qid in r.index]; vals = [key(str(r.answer_value)) for r in rows]
    nonblank = [v for v in vals if v != "is_blank"]
    win, n = Counter(nonblank).most_common(1)[0] if nonblank else ("is_blank", 0)
    if win != "is_blank" and (n >= args.min_agree or len(nonblank) == len(vals)):
        agree = [r for r, v in zip(rows, vals) if v == win]; base = agree[0].copy()
        if not args.no_union_refs:
            refs = []
            for r in agree:
                if str(r.ref_id) != "is_blank":
                    refs += [x for x in ast.literal_eval(r.ref_id) if x not in refs]
            base["ref_id"] = str(refs); base["ref_url"] = str([meta.loc[x, "url"] for x in refs])
    else:
        blanks = [r for r, v in zip(rows, vals) if v == "is_blank"]; base = (blanks or rows)[0].copy()
    out.append(base)
sub = pd.DataFrame(out); sub.index.name = "id"
if train:
    for t, r in zip(args.runs, runs): print(f"{t:50s} {score(r):.4f}")
    print(f"{'vote':50s} {score(sub):.4f}")
if args.out:
    d = ROOT/"data"/"runs"/args.out; d.mkdir(parents=True, exist_ok=True); sub.reset_index().to_csv(d/"submission.csv", index=False); print("wrote", d/"submission.csv")
    if train: score(sub); (d/"score.txt").write_text(score.last_report)
