"""Compare two submission files question by question (no answer key needed; for test runs).

Uses the official scorer's matching (Score.row_bits: numeric tolerance, case/punctuation-insensitive text) with
file A's row standing in for the key, so "same" means the scorer would count B right if A were the key.
Usage: .venv/bin/python scripts/compare_submissions.py --a <run tag> --b <run tag> [--show]
"""
import argparse, sys
import pandas as pd
sys.path.insert(0, "data/raw"); import Score

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--show", action="store_true", help="list every differing question with both values and B's explanation")
args = ap.parse_args()
A = pd.read_csv(f"data/runs/{args.a}/submission.csv").set_index("id")
B = pd.read_csv(f"data/runs/{args.b}/submission.csv").set_index("id")
ids = [q for q in A.index if q in B.index]
def bits(a, b):
    r = Score.row_bits(a, b); return r if isinstance(r, (list, tuple)) else (r["val"], r["unit"], r["ref"], r["na"])
same = diff = ref_diff = 0; a_blank_b_val = []; a_val_b_blank = []; both_val_diff = []
for q in ids:
    a, b = A.loc[q], B.loc[q]; v, u, r, na = bits(a, b)
    ab, bb = str(a.answer_value) == "is_blank", str(b.answer_value) == "is_blank"
    if v: same += 1
    else:
        diff += 1
        (a_blank_b_val if ab else a_val_b_blank if bb else both_val_diff).append(q)
    if not r and not (ab and bb): ref_diff += 1
print(f"A = {args.a} ({sum(str(A.loc[q].answer_value) == 'is_blank' for q in ids)} blank)   B = {args.b} ({sum(str(B.loc[q].answer_value) == 'is_blank' for q in ids)} blank)   questions {len(ids)}")
print(f"same value: {same}   different: {diff}  (A blank -> B value: {len(a_blank_b_val)}, A value -> B blank: {len(a_val_b_blank)}, both values, different: {len(both_val_diff)})   citation list differs: {ref_diff}")
print("A blank -> B value:", a_blank_b_val); print("A value -> B blank:", a_val_b_blank); print("both values, different:", both_val_diff)
if args.show:
    for q in a_blank_b_val + a_val_b_blank + both_val_diff:
        a, b = A.loc[q], B.loc[q]
        print(f"\n--- {q}: {a.question[:160]}\n  unit: {a.answer_unit}\n  A: {a.answer_value} {a.ref_id}\n  B: {b.answer_value} {b.ref_id}\n  B explanation: {str(b.explanation)[:400]}")
