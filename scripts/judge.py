"""A stronger model as judge of the questions where the first reader shows a sign of trouble.
No change to generate.py: this reads finished runs and writes new run folders.

Routing rule (written before any run, applied over the base runs of one configuration):
  disagree    the base runs do not all give the same answer_value (vote.py key(); a blank disagrees with a value)
  arithmetic  an explanation contains a number, an operator (× * / ÷ + − or -), a number; no exceptions for units, brackets or
              hyphenated ranges and report numbers (one simple rule rather than a list of special cases)
  blank+named a run's final answer is blank while its explanation names a paper (retry_sections.named_docs)
  hedge       the hedge guard fired in a run (raw.jsonl hedged non-empty)
A question is routed if any trigger fires. Everything else keeps the base answer untouched.

Judge input: the reader's own system prompt (the rules, read from generate.py so they cannot drift) plus the judge paragraph
below; the question, the expected unit, the same passages as the reader's first pass (same retrieval flags), the retry documents
when a base run's final answer came from its retry, and every base run's answer (value, refs, quote, explanation). The judge
returns the same form as the reader plus a verdict (keep / correct / blank). No train answer strings anywhere.

Outputs: without --out-base, one folder per base run i: data/runs/<tag>_run<i>/submission.csv = base run i with the routed
questions replaced by judge pass i (so two base runs give two judged runs for a paired comparison). With --out-base TAG, one folder
data/runs/<tag>/ = that submission (e.g. an adaptive vote) with the routed questions replaced by one judge pass.
Each folder also gets judge.jsonl (triggers, base answers, judge output, usage) and, on train, score.txt.
--dry-run prints the routing counts and a cost estimate and writes nothing.

Usage: judge.py --split train|controls|test --base TAG [TAG ...] --tag NAME [--out-base TAG] [--model claude-opus-5-5]
                [--effort high] [--workers 4] [--dry-run] [--ids q001,q002]
                [--strategy merged_v3 --rerank --k 40 --rerank-name X --twins --max-figs N --max-per-doc N]
"""
import argparse, ast, io, json, pathlib, re, sys, time, threading, contextlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from pydantic import BaseModel
import anthropic

ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from retrieve import Retriever
import retry_sections, number_format

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["train", "test", "controls"])
ap.add_argument("--base", nargs="+", required=True, help="run folders of the base configuration; routing is computed over them")
ap.add_argument("--tag", required=True); ap.add_argument("--out-base", default=None, help="submission folder whose non-routed rows are kept (one output); default: one output per base run")
ap.add_argument("--model", default="claude-opus-5-5"); ap.add_argument("--effort", default="high")
ap.add_argument("--workers", type=int, default=4); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--ids", default="")
ap.add_argument("--strategy", default="merged_v3"); ap.add_argument("--rerank", action="store_true"); ap.add_argument("--k", type=int, default=40)
ap.add_argument("--rerank-name", default=None); ap.add_argument("--twins", action="store_true"); ap.add_argument("--max-figs", type=int, default=0); ap.add_argument("--max-per-doc", type=int, default=0)
ap.add_argument("--question-last", action="store_true", help="the question and unit line after the passages and retry documents, before the reader's answers (use it when the base runs used generate.py --question-last)")
ap.add_argument("--rules-last", action="store_true", help="Rules-last layout: system prompt empty; user message = passages, full documents, the reader's answers, then the rules (SYSTEM_JUDGE), then the question and unit line (use it when the base runs used generate.py --rules-last)")
ap.add_argument("--xml-tags", action="store_true", help="XML tags: blocks wrapped as <passages>, <documents>, <reader_answers>, <rules>, <question>; text inside unchanged (use it when the base runs used generate.py --xml-tags)")
ap.add_argument("--quote-first", action="store_true", help="Quote first: the quote field first in the judge's form and in the rules' field list (use it when the base runs used generate.py --quote-first)")
ap.add_argument("--examples", choices=["D1", "D2"], default=None, help="the same similar-question examples as generate.py --examples (scripts/examples.py), in the same place")
ap.add_argument("--number-format", action="store_true", help="generate.py --number-format (scripts/number_format.py) applied to the judge's answers too")
ap.add_argument("--unit-line", action="store_true", help="the unit line wording of generate.py --unit-line (use it when the base runs used it)")
ap.add_argument("--price-in", type=float, default=4.0, help="USD per M input tokens (Opus 5.5)"); ap.add_argument("--price-out", type=float, default=20.0)
args = ap.parse_args()

# ---- the reader's rules, read from generate.py so the judge and the reader can never disagree on them
src = (ROOT / "scripts/generate.py").read_text()
tree = ast.parse(src)
SYSTEM = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "SYSTEM" for t in n.targets))
FIG_NOTE = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "FIG_NOTE" for t in n.targets))
assert SYSTEM.startswith("You answer questions about the energy") and "is_blank" in SYSTEM
JUDGE_NOTE = """You are the reviewer of a first reader's answers to this question. The first reader answered it several times, independently, from the same passages (and, where marked, from the full documents). Its answers and reasoning are given after the passages. Decide the final answer under the rules above:
- keep the reader's answer when the passages support it exactly as asked (same year, country, hardware, model, workload, metric);
- correct it when the passages show a different figure, a scope that does not match the question, an arithmetic or unit-conversion slip, or a form that breaks the rules above (precision, the exact term, the bare value, [low,high] or (a,b));
- write is_blank when no passage answers the question as asked, even if the reader gave a value from a related figure.
Judge from the passages and the rules, not from the reader's confidence or from your own memory. Do not change an answer that is right merely to improve it, and do not blank an answer whose evidence is in the passages or in the reader's quoted text from the full documents. Set verdict to keep, correct or blank."""
QUOTE_LINE = "- quote: the verbatim passage text (sentence or table row) that supports the answer. Empty when is_blank.\n"
def quote_first_rules(s):
    """--quote-first: the quote bullet moves to the top of the field list and the form asks for it first; every other sentence unchanged."""
    assert s.count(QUOTE_LINE) == 1 and s.count("Return these fields:\n") == 1
    return s.replace(QUOTE_LINE, "").replace("Return these fields:\n", "Return these fields, the quote first:\n- quote: first, before anything else, the verbatim passage text (sentence or table row) that supports the answer. Empty when is_blank.\n")
if args.quote_first: SYSTEM = quote_first_rules(SYSTEM)
SYSTEM_JUDGE = SYSTEM + "\n\n" + FIG_NOTE + "\n\n" + JUDGE_NOTE

class JudgedStd(BaseModel):
    answer: str
    answer_value: str
    ref_ids: list[str]
    quote: str
    explanation: str
    verdict: str

class JudgedQuoteFirst(BaseModel):
    quote: str
    answer: str
    answer_value: str
    ref_ids: list[str]
    explanation: str
    verdict: str

Judged = JudgedQuoteFirst if args.quote_first else JudgedStd

# ---- the routing triggers
ARITH = re.compile(r"\d\s*(×|\*|/|÷|\+|−|-|x)\s*[\d(]")   # a number, an operator, a number (an opening bracket counts as the start of a number)
def key(v):   # vote.py's grouping key
    try: return f"{float(v):.3g}"
    except ValueError: return str(v).strip().lower()

meta = pd.read_csv(ROOT / "data/raw/metadata.csv").set_index("id")
qfile = {"train": ROOT / "data/raw/train_QA.csv", "test": ROOT / "data/raw/test_Q.csv", "controls": ROOT / "data/eval/devset/controls_QA.csv"}[args.split]
Q = pd.read_csv(qfile).set_index("id")
subs = [pd.read_csv(ROOT / "data/runs" / t / "submission.csv").set_index("id") for t in args.base]
raws = [{json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/runs" / t / "raw.jsonl")} for t in args.base]
ids = list(Q.index) if not args.ids else args.ids.split(",")

def triggers(qid):
    rows = [(s.loc[qid], r.get(qid, {})) for s, r in zip(subs, raws) if qid in s.index]
    t = []
    if len({key(s.answer_value) for s, _ in rows}) > 1: t.append("disagree")
    if any(ARITH.search(str(s.explanation)) for s, _ in rows): t.append("arithmetic")
    if any(str(s.answer_value) == "is_blank" and retry_sections.named_docs(str(s.explanation), list(meta.index)) for s, _ in rows): t.append("blank+named")
    if any(r.get("hedged") for _, r in rows): t.append("hedge")
    return t

routed = {q: triggers(q) for q in ids}; routed = {q: t for q, t in routed.items() if t}
from collections import Counter
cnt = Counter(x for t in routed.values() for x in t)
print(f"{args.split}: {len(routed)} of {len(ids)} questions routed  " + "  ".join(f"{k} {v}" for k, v in sorted(cnt.items())), flush=True)
if args.split == "train":
    math = set(Q.index[Q.Math == 1]); print(f"  Math-tagged questions: {len(math)}; routed {len(math & set(routed))}, of them by the arithmetic trigger {sum('arithmetic' in routed[q] for q in math & set(routed))}")
    for col in ["Figure", "Table", "CrossPaper", "Reconcile"]:
        s = set(Q.index[Q[col] == 1]); print(f"  {col}-tagged: {len(s)}; routed {len(s & set(routed))}")

# ---- the judge prompt
retriever = Retriever(args.strategy, rerank=args.rerank, rerank_name=args.rerank_name)
UNIT_NONE = "none. The answer is a name, a term, or 1/0 for True/False."
def unit_line(u):
    """The 'Expected unit' line of the user message; --unit-line rewrites the literal is_blank."""
    return f"Expected unit: {UNIT_NONE if args.unit_line and str(u) == 'is_blank' else u}"

def fmt_chunk(c):
    m = meta.loc[c["doc_id"]] if c["doc_id"] in meta.index else None
    head = f"[{c['doc_id']}] {m['title']} ({m['year']})" if m is not None else f"[{c['doc_id']}]"
    return f"=== {head}\nSection: {c['heading'] or '(none)'}\n{c['text']}\n"
def clean_value(v):   # generate.py's clean_value
    v = str(v).strip()
    if v.lower() in ("is_blank", "", "none", "null", "n/a"): return "is_blank"
    v = re.sub(r"^[<>~≈]+\s*", "", v)
    if re.fullmatch(r"[\[\(].*[\]\)]", v): return v.replace(" ", "")
    s = v.replace(",", "").replace("%", "").strip()
    if re.fullmatch(r"-?\d+(\.\d+)?([eE][-+]?\d+)?", s): return s
    return v

def tag(name, text):
    return f"<{name}>\n{text}\n</{name}>" if args.xml_tags else text

import examples as examples_mod
EX = examples_mod.Examples(k=4, traps=1, notes=args.examples == "D2", unit_line=unit_line) if args.examples else None

def build(qid):
    row = Q.loc[qid]
    ex_block = ("\n\n" + tag("examples", EX.block(qid)[0])) if EX else ""
    chunks = retriever.top(qid, row["question"], args.k, max_figs=args.max_figs, twins=args.twins, max_per_doc=args.max_per_doc)
    head = f"Question: {row['question']}\n{unit_line(row['answer_unit'])}"
    head = tag("question", head)
    user = ("" if args.question_last or args.rules_last else head + ex_block + "\n\n") + tag("passages", "Passages:\n\n" + "\n".join(fmt_chunk(c) for c in chunks))
    # the retry documents, when a base run's final answer came from its retry (the reader saw more than the passages)
    from_retry = [r[qid]["retry"] for r in raws if qid in r and r[qid].get("retry") and str(r[qid]["retry"]["second_value"]).lower() != "is_blank"]
    docs_sent = []
    if from_retry:
        fused = retriever.ranked(qid, row["question"]); top_docs = list(dict.fromkeys(d for rt in from_retry for d in rt["docs"]))
        payload = retry_sections.retry_payload(top_docs, fused, retriever.by_id, meta, named=[d for rt in from_retry for d in rt.get("named", [])])
        docs_sent = [d for d, _, _, _ in payload]
        user += "\n\n" + tag("documents", "Full documents (the reader's second look; the answers marked 'from the full documents' were read from these):\n\n" + "\n".join(t for _, t, _, _ in payload))
    if args.question_last: user += "\n\n" + head + ex_block
    ans = "First reader's answers:\n"
    for i, (s, r) in enumerate([(s, r) for s, r in zip(subs, raws) if qid in s.index], 1):
        b = s.loc[qid]; src = " (from the full documents)" if r.get(qid, {}).get("retry") and str(r[qid]["retry"]["second_value"]).lower() != "is_blank" and str(b.answer_value) != "is_blank" else ""
        ans += (f"\n--- Attempt {i}{src}\nanswer: {b.answer}\nanswer_value: {b.answer_value}\nref_ids: {b.ref_id}\nquote: {b.supporting_materials}\nexplanation: {b.explanation}\n")
    user += "\n\n" + tag("reader_answers", ans)
    if args.rules_last: user += "\n\n" + tag("rules", SYSTEM_JUDGE) + ex_block + "\n\n" + head   # all inputs first, then the rules, then the question
    return user, [c["chunk_id"] for c in chunks], docs_sent

client = anthropic.Anthropic(max_retries=5); lock = threading.Lock(); usage = {"in": 0, "out": 0, "cache_read": 0}
def call(user):
    sys_kw = {} if args.rules_last else dict(system=[{"type": "text", "text": tag("rules", SYSTEM_JUDGE), "cache_control": {"type": "ephemeral"}}])
    r = client.messages.parse(model=args.model, max_tokens=8000, **sys_kw,
                              output_config={"effort": args.effort}, messages=[{"role": "user", "content": user}], output_format=Judged)
    return r.parsed_output, r.usage.input_tokens, r.usage.output_tokens, getattr(r.usage, "cache_read_input_tokens", 0) or 0, r.stop_reason

def to_row(qid, a):
    row = Q.loc[qid]; val = clean_value(a.answer_value)
    if args.number_format and str(row['answer_unit']) != 'is_blank' and val != 'is_blank': val = number_format.to_digits(val) or val
    refs = [x for x in dict.fromkeys(a.ref_ids or []) if x in meta.index]
    blank = val == "is_blank" or not refs
    return dict(id=qid, question=row["question"], answer=a.answer, answer_value="is_blank" if blank else val, answer_unit=row["answer_unit"],
                ref_id="is_blank" if blank else str(refs), ref_url="is_blank" if blank else str([meta.loc[x, "url"] for x in refs]),
                supporting_materials="is_blank" if blank else (a.quote or "is_blank"), explanation=a.explanation or "no explanation")

if args.dry_run:
    tot = 0; n_docs = 0
    for q in routed:
        u, _, d = build(q); tot += len(SYSTEM_JUDGE) // 4 + len(u) // 4; n_docs += bool(d)
    est_out = 3000 * len(routed)
    print(f"  estimated input tokens per judge pass: {tot:,} (about {tot // max(1, len(routed)):,} per question; {n_docs} questions carry retry documents); output assumed {est_out:,}")
    print(f"  estimated cost per judge pass: {tot / 1e6 * args.price_in + est_out / 1e6 * args.price_out:.2f} USD; two passes {2 * (tot / 1e6 * args.price_in + est_out / 1e6 * args.price_out):.2f} USD")
    sys.exit(0)

def judge_one(qid):
    t0 = time.time(); user, window, docs_sent = build(qid); a, i, o, c, stop = call(user)
    with lock: usage["in"] += i; usage["out"] += o; usage["cache_read"] += c
    return qid, a, dict(id=qid, triggers=routed[qid], base=[dict(run=t, value=str(s.loc[qid].answer_value), ref=str(s.loc[qid].ref_id)) for t, s in zip(args.base, subs) if qid in s.index],
                        retrieved=window, docs=docs_sent, judge=a.model_dump(), stop=stop, secs=round(time.time() - t0, 1), usage=dict(input=i, output=o, cache_read=c))

def score(sub):
    sys.path.insert(0, str(ROOT / "data/raw")); import Score
    sol = pd.read_csv(ROOT / "data/raw/train_QA.csv"); sol = sol[sol.id.isin(sub.id)]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): Score.score(sol.copy(), sub.copy(), "id")
    return buf.getvalue()

def one_pass(base_sub, out_tag):
    out = ROOT / "data/runs" / out_tag
    if out.exists(): sys.exit(f"{out} exists; never overwritten")
    sub = base_sub.copy(); recs = []; changed = 0; t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(judge_one, q): q for q in routed}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                qid, a, rec = f.result()
                new = to_row(qid, a); rec["changed"] = key(new["answer_value"]) != key(str(sub.loc[qid].answer_value)); changed += rec["changed"]
                for k_, v in new.items():
                    if k_ != "id": sub.loc[qid, k_] = v
                recs.append(rec)
            except Exception as e:
                qid = futs[f]; print(f"FAILED {qid}: {type(e).__name__}: {str(e)[:200]}", flush=True); recs.append(dict(id=qid, triggers=routed[qid], error=str(e)[:500]))
            if n % 10 == 0: print(f"  {n}/{len(routed)}  {time.time() - t0:.0f}s", flush=True)
    out.mkdir(parents=True); sub.reset_index().to_csv(out / "submission.csv", index=False)
    with open(out / "judge.jsonl", "w") as f:
        for r in recs: f.write(json.dumps(r) + "\n")
    fails = sum("error" in r for r in recs)
    print(f"{out_tag}: {len(routed)} judged, {changed} answers changed, {fails} failed calls, blanks {(sub.answer_value == 'is_blank').sum()}  tokens in={usage['in']:,} (cache read {usage['cache_read']:,}) out={usage['out']:,}  {time.time() - t0:.0f}s", flush=True)
    if args.split == "train": rep = score(sub.reset_index()); (out / "score.txt").write_text(rep); print(next(l for l in rep.splitlines() if l.startswith("OVERALL")))

if args.out_base:
    one_pass(pd.read_csv(ROOT / "data/runs" / args.out_base / "submission.csv").set_index("id"), args.tag)
else:
    for i, s in enumerate(subs, 1): one_pass(s, f"{args.tag}_run{i}")
