"""Generation. Retrieve top-k chunks per question, ask an LLM for a structured answer,
write a submission CSV, and (on train) score it with the official metric.

Usage: generate.py --split train|test [--strategy structure|fixed] [--k 10] [--model claude-sonnet-5-5]
                   [--effort high] [--limit N] [--workers 6] [--tag name]
Backend: a model id containing "/" (e.g. deepseek/deepseek-v4.1-flash-1017) goes to OpenRouter via the
         OpenAI-compatible API (needs OPENROUTER_API_KEY); anything else goes to the Anthropic API.
Outputs: data/runs/<tag>/submission.csv, raw.jsonl (full model output + usage), score.txt
"""
import argparse, json, os, pathlib, re, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from pydantic import BaseModel
import anthropic

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from retrieve import Retriever

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["train", "test", "controls"])   # controls = data/eval/devset/controls_QA.csv (trap questions)
ap.add_argument("--strategy", default="structure"); ap.add_argument("--k", type=int, default=10)
ap.add_argument("--model", default="claude-sonnet-5-5"); ap.add_argument("--effort", default="high")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--tag", default=None)
ap.add_argument("--ids", default="", help="comma-separated question ids to run (debugging)")
ap.add_argument("--rerank", action="store_true", help="use the precomputed cross-encoder reranking (data/retrieval/rerank_<strategy>.jsonl)")
ap.add_argument("--provider", default="", help="OpenRouter: pin to this provider slug, no fallbacks (e.g. deepinfra)")
ap.add_argument("--quant", default="", help="OpenRouter: comma-separated allowed quantizations (e.g. fp8)")
ap.add_argument("--figures", type=int, default=0, help="append the top N figure descriptions (strategy 'figures' index) to every prompt; 0 = off")
ap.add_argument("--figures-retry-only", action="store_true", help="show figure descriptions only in the retry after a blank, never in the first pass")
ap.add_argument("--figures-strategy", default="figures", help="index used for --figures (e.g. figures_v5)")
ap.add_argument("--figure-images", type=int, default=0, help="in the retry, also attach the rendered page images of the question's top-N figure matches (Anthropic models only)")
ap.add_argument("--length-retry", action="store_true", help="if a call hits the output cap or returns no parseable output, re-ask once at the next lower effort")
ap.add_argument("--retry-docs", type=int, default=0, help="on is_blank, re-ask with the full text of the top N documents (0 = off)")
ap.add_argument("--hedge-blank", action="store_true", help="an answer whose explanation says it should be blank, or that it is a figure for a different scope than asked, is treated as blank (so a hedged first pass still gets the retry)")
ap.add_argument("--derive", action="store_true", help="add the derived-answers paragraph to the system prompt (combine stated ingredients across passages; blank if any ingredient is missing)")
ap.add_argument("--unit-images", action="store_true", help="attach the 300 dpi crop (panel, plus the whole figure when it has several panels) of every distinct figure whose unit is in the window, first pass and retry; page render only if no crop exists (scripts/unit_images.py)")
ap.add_argument("--image-kinds", default="", help="with --unit-images: comma-separated unit kinds to send images for (chart_desc,chart_values,chart_panel,table,map,diagram,image); empty = all")
ap.add_argument("--scope-field", action="store_true", help="the answer form gets a yes/no box, scope_match: does the evidence match the question's exact scope (year, country, hardware, model, metric)? A no with a non-blank value is treated as blank, like --hedge-blank, without a phrase list")
ap.add_argument("--rerank-name", default=None, help="alternative reranker cache for the index (data/retrieval/rerank_<name>.jsonl), e.g. merged_v5_c200")
ap.add_argument("--max-per-doc", type=int, default=0, help="document diversity: at most N chunks per paper among the k (0 = off)")
ap.add_argument("--twins", action="store_true", help="v5 two-unit charts: when a chart's description or values unit is in the window, pull its twin in too (counted within k)")
ap.add_argument("--max-figs", type=int, default=0, help="figure cap: at most N figure chunks among the k passages of the first pass, the rest filled with text chunks in rank order (0 = no cap)")
ap.add_argument("--retry-named", type=int, default=0, help="also send up to N papers that the first-pass explanation names (by id, or author and year) and that are in the ranking but not among the --retry-docs documents (0 = off)")
ap.add_argument("--question-last", action="store_true", help="question-last layout: user message = passages (or retry documents) first, then the question and the unit line at the end; SYSTEM unchanged")
ap.add_argument("--rules-last", action="store_true", help="Rules-last layout: the system prompt is empty and the user message is passages (or retry documents), then the rules (SYSTEM text, unchanged), then the question and the unit line; nothing is cached")
ap.add_argument("--xml-tags", action="store_true", help="XML tags (2026-11-27, Anthropic docs: wrap each kind of content in its own tag): each block of the prompt is wrapped as <passages>, <figures>, <documents> (retry), <rules> (the SYSTEM text, in the system prompt or, with --rules-last, in the user message) and <question> (question + unit line); the text inside every block is unchanged")
ap.add_argument("--quote-first", action="store_true", help="Quote first (2026-11-27, Anthropic docs: ask Claude to quote the relevant parts of the documents before carrying out its task): the quote field comes first in the answer form and in the rules' field list; all other text unchanged")
ap.add_argument("--examples", choices=["D1", "D2"], default=None, help="per question the 4 most similar answerable train questions plus the nearest train trap as examples (scripts/examples.py; a question never sees its own answer; controls never examples). D1 = question, unit, answer_value; D2 = plus the key's source note and ref_id. Placed after the rules and before the question with --rules-last, else right after the question")
ap.add_argument("--number-format", action="store_true", help="an answer written as a number with a scale (8B, 1.25T, 3.7 million, 40 thousand, 2.5k) is written in digits when the question's unit is not is_blank (scripts/number_format.py); the model's own string stays in raw.jsonl")
ap.add_argument("--unit-line", action="store_true", help="when answer_unit is is_blank, the prompt's unit line reads 'Expected unit: none. The answer is a name, a term, or 1/0 for True/False.' instead of the literal string; first pass and retry; the submission column is unchanged")
ap.add_argument("--retry-sections", type=int, default=0, help="retry documents share one token budget in rank order; a document that does not fit its allowance is sent as the sections around its retrieved passages instead of its full text cut at 240k chars (flag value 1 = on, 0 = old behaviour; see retry_sections.py)")
args = ap.parse_args()
if args.figure_images and "/" in args.model: sys.exit("--figure-images needs the direct Anthropic path (model name without a slash)")
OPENROUTER = "/" in args.model
tag = args.tag or f"{args.split}_{args.strategy}{'_rr' if args.rerank else ''}{'_fig' + str(args.figures) + ('r' if args.figures_retry_only else '') if args.figures else ''}{'_img' + str(args.figure_images) if args.figure_images else ''}_k{args.k}_{args.model.replace('/', '_')}_{args.effort}" + (f"_n{args.limit}" if args.limit else "")
OUT = ROOT / "data" / "runs" / tag; OUT.mkdir(parents=True, exist_ok=True)

meta = pd.read_csv(ROOT / "data" / "raw" / "metadata.csv").set_index("id")
qfile = "train_QA.csv" if args.split == "train" else "test_Q.csv"
Q = pd.read_csv(ROOT / "data" / "eval" / "devset" / "controls_QA.csv" if args.split == "controls" else ROOT / "data" / "raw" / qfile)
if args.limit: Q = Q.head(args.limit)
if args.ids: Q = Q[Q.id.isin(args.ids.split(","))]

SYSTEM = """You answer questions about the energy, water and carbon footprint of AI, using ONLY the passages provided. Each passage is labelled with its document id and the document's title and year.

Return these fields:
- answer: one short sentence in natural language.
- answer_value: the bare value, in the unit given on the "Expected unit" line. That line overrides any unit wording in the question: if the question says "in thousand kWh" but the expected unit is kWh, convert (2.5 thousand kWh -> 2500) and write the conversion in explanation.
    * Numbers: digits only, no units, no thousands separators, no % sign (47% -> 47). Use the precision the source gives.
    * True/False questions: exactly the single character 1 (True) or 0 (False). Never a word, a sentence, a question, or a field name.
    * A named thing (model, company, person, term, category): copy the term exactly as the source phrase that answers the question writes it, the whole term and nothing more. Do not append the words that follow the term in the source (if the source says "the rebound effect in transport", the term is "rebound effect"), do not drop a modifier that is part of the term (if the source says "upstream water footprint", do not write "water footprint"), use the word form the question's grammar asks for (an adjective for "how does it scale", not an adverb), and spell compound words as the question spells them (if the question writes "carbon footprint" as two words, do not write "carbon-footprint").
    * If the source states a range and the question asks for it: [low,high]. If the question asks for several numeric values: (a,b). Two or more named things are written in words joined by "and" ("solar and wind"), never as a bracketed list.
    * If the source states the figure directly, copy it with the precision the source prints (if it prints 4.2, write 4.2, not 4.167 recomputed from its inputs). Compute from other numbers only when no passage states the figure; then show the arithmetic in explanation.
    * If the passages do not contain what is needed to answer, the string is_blank. Do not guess, do not answer from memory, do not use a related figure for a different year, system or scope.
- ref_ids: the document ids whose passages you actually relied on. Fewer is better; cite a document only if your quote comes from it. Empty list when answer_value is is_blank.
- quote: the verbatim passage text (sentence or table row) that supports the answer. Empty when is_blank.
- explanation: how the evidence gives the answer, including any arithmetic or unit conversion.

Be literal about the question. If it asks for a specific year, scope (site vs source, training vs inference), or model, the evidence must match it. A passage on the right topic that lacks the specific figure is not evidence."""
DERIVATION = """Derived answers. Some questions combine figures from several passages, sometimes from different documents, or need arithmetic on them. Such a question can be answered when every ingredient is stated in a passage; the result itself need not appear anywhere. Show the arithmetic in explanation and cite every document that supplied an ingredient. If an ingredient is missing from the passages, the answer is is_blank."""
if args.derive: SYSTEM += "\n\n" + DERIVATION   # derived-answers paragraph, off in the final files (v2 wording after the test run showed v1's scope and precision clauses refusing q234 and re-rounding q328)

FIG_NOTE = "Some passages are descriptions of figures (charts, maps, image tables) written by a vision model, with the values it read. A value marked as printed on the chart counts as a stated figure. A value marked as estimated from the chart may be used when the question asks about that chart (a bar, a point, a trend, a legend); say in explanation that it is read from the figure."
if args.figures and not args.figures_retry_only: SYSTEM += "\n\n" + FIG_NOTE   # retry-only mode keeps the first pass byte-identical to the standard prompt

class Answer(BaseModel):
    answer: str
    answer_value: str
    ref_ids: list[str]
    quote: str
    explanation: str

class AnswerQuoteFirst(BaseModel):   # --quote-first: same boxes, the quote written first
    quote: str
    answer: str
    answer_value: str
    ref_ids: list[str]
    explanation: str

QUOTE_LINE = "- quote: the verbatim passage text (sentence or table row) that supports the answer. Empty when is_blank.\n"
def quote_first_rules(s):
    """--quote-first: the quote bullet moves to the top of the field list and the form asks for it first; every other sentence unchanged."""
    assert s.count(QUOTE_LINE) == 1 and s.count("Return these fields:\n") == 1
    return s.replace(QUOTE_LINE, "").replace("Return these fields:\n", "Return these fields, the quote first:\n- quote: first, before anything else, the verbatim passage text (sentence or table row) that supports the answer. Empty when is_blank.\n")

class AnswerScoped(Answer):
    scope_match: bool   # --scope-field: the model's own yes/no on whether its evidence matches the question's exact scope

SCOPE_NOTE = """- scope_match: true if the evidence you relied on answers the question exactly as asked: the same year, country, region, hardware, model, workload, metric and unit of measure. false if the closest evidence you found is for a different one of these, or if no passage contains what is needed. Judge this on its own, as a separate check on your answer."""
if args.scope_field:   # the new box is listed with the other boxes of the form
    assert "- explanation: how the evidence gives the answer" in SYSTEM
    SYSTEM = SYSTEM.replace("- explanation: how the evidence gives the answer, including any arithmetic or unit conversion.", "- explanation: how the evidence gives the answer, including any arithmetic or unit conversion.\n" + SCOPE_NOTE)
AnswerForm = AnswerScoped if args.scope_field else (AnswerQuoteFirst if args.quote_first else Answer)
if args.quote_first:
    assert not args.scope_field, "--quote-first and --scope-field are not combined"
    SYSTEM = quote_first_rules(SYSTEM)

if OPENROUTER:
    import openai
    client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
                           max_retries=5, timeout=600)
else:
    client = anthropic.Anthropic(max_retries=5)
retriever = Retriever(args.strategy, rerank=args.rerank, rerank_name=args.rerank_name)
figs = Retriever(args.figures_strategy) if args.figures else None
lock = threading.Lock(); usage = {"in": 0, "out": 0, "cache_read": 0}
if args.unit_images:
    import unit_images as UI
    IMAGE_KINDS = set(args.image_kinds.split(",")) if args.image_kinds else None
UNIT_IMG_NOTE = ("Images are attached: the figures (charts, tables, maps, diagrams) that some of the passages above describe, one or two images per figure "
                 "(a panel, and the whole figure when it has several panels), in the same order as those passages. The passages' values marked as estimated "
                 "were read from these same images by a vision model; when the question asks for such a value, read it from the image yourself and prefer "
                 "your own reading of the axis and the bar, line or point. When two figures give different numbers for what sounds like the same quantity, "
                 "use the figure whose caption and axis label match the question's wording, and say in the explanation which figure you used.")

UNIT_NONE = "none. The answer is a name, a term, or 1/0 for True/False."
def unit_line(u):
    """The 'Expected unit' line of the user message; --unit-line rewrites the literal is_blank."""
    return f"Expected unit: {UNIT_NONE if args.unit_line and str(u) == 'is_blank' else u}"

def fmt_chunk(c):
    m = meta.loc[c["doc_id"]] if c["doc_id"] in meta.index else None
    head = f"[{c['doc_id']}] {m['title']} ({m['year']})" if m is not None else f"[{c['doc_id']}]"
    return f"=== {head}\nSection: {c['heading'] or '(none)'}\n{c['text']}\n"

def clean_value(v, retrieved_docs):
    v = str(v).strip()
    if v.lower() in ("is_blank", "", "none", "null", "n/a"): return "is_blank"
    v = re.sub(r"^[<>~≈]+\s*", "", v)   # the hosts' evaluation page: "Do not put <, > or ~ in answer_value"
    if re.fullmatch(r"[\[\(].*[\]\)]", v): return v.replace(" ", "")
    s = v.replace(",", "").replace("%", "").strip()
    if re.fullmatch(r"-?\d+(\.\d+)?([eE][-+]?\d+)?", s): return s
    return v

LOWER = {"high": "medium", "medium": "low"}
PROVIDER = {"require_parameters": True}
if args.provider: PROVIDER.update(order=[args.provider], allow_fallbacks=False)
if args.quant: PROVIDER["quantizations"] = args.quant.split(",")
def call_model(user, effort=None):
    """One structured call. Returns (Answer, input_tokens, output_tokens, cache_tokens, stop_reason).
    With --length-retry, a call that hits the output cap (the model reasoning in a loop) or returns
    no parseable output is re-asked once at the next lower effort; the retry is counted in usage."""
    effort = effort or args.effort
    try:
        return _call(user, effort)
    except Exception as e:
        is_len = type(e).__name__ == "LengthFinishReasonError" or "no parsed output" in str(e)
        if not (args.length_retry and is_len and effort in LOWER): raise
        with lock: usage["length_retries"] = usage.get("length_retries", 0) + 1
        a, i, o, c, stop = _call(user, LOWER[effort])
        return a, i, o, c, f"{stop}(retry@{LOWER[effort]})"

def _call(user, effort):
    if OPENROUTER:
        r = client.chat.completions.parse(
            model=args.model, max_tokens=int(os.environ.get("WATTBOT_MAX_TOKENS", 12000)),
            messages=([] if args.rules_last else [{"role": "system", "content": tag("rules", SYSTEM)}]) + [{"role": "user", "content": user}],
            response_format=AnswerForm,
            extra_body={"provider": PROVIDER, "reasoning": {"effort": effort}})
        ch = r.choices[0]; a = ch.message.parsed
        if a is None: raise RuntimeError(f"no parsed output, finish={ch.finish_reason}, refusal={ch.message.refusal}")
        u = r.usage; det = getattr(u, "prompt_tokens_details", None)
        # record which hosting provider served the call (OpenRouter routes across many, at different precisions)
        return a, u.prompt_tokens, u.completion_tokens, (getattr(det, "cached_tokens", 0) or 0) if det else 0, f"{ch.finish_reason}@{getattr(r, 'provider', None) or '?'}"
    sys_kw = {} if args.rules_last else dict(system=[{"type": "text", "text": tag("rules", SYSTEM), "cache_control": {"type": "ephemeral"}}])
    r = client.messages.parse(
        model=args.model, max_tokens=4000, **sys_kw,
        output_config={"effort": effort},
        messages=[{"role": "user", "content": user}],
        output_format=AnswerForm)
    return r.parsed_output, r.usage.input_tokens, r.usage.output_tokens, getattr(r.usage, "cache_read_input_tokens", 0) or 0, r.stop_reason

import retry_sections, number_format
def retry_doc(doc_id, fused):
    """(text, kind) for one retry document, pre-Step-1a: the full text cut at 240k chars. With --retry-sections the budgeted retry_sections.retry_payload is used instead."""
    return retry_sections.full_doc(doc_id, meta), "full"

IMG_NOTE = "Page images of the top figure matches are attached. The figure descriptions were written by a vision model and their values marked as estimated from the chart are unreliable: when the page image is attached, read the chart yourself and prefer your own reading (a printed label if there is one, else as precisely as the axis allows), and say in explanation that it is read from the figure. If the page does not show the value, do not guess."
def page_image(chunk_id):
    """Base64 PNG of the page a figure chunk came from (render cache from describe_figures.py, else rendered now)."""
    import base64
    doc, rest = chunk_id.rsplit("#", 1); n = int(rest.rsplit("-p", 1)[1])
    png = ROOT / "data" / "figures" / "render" / f"{doc}_p{n}.png"
    if not png.exists():
        import fitz; fitz.open(ROOT / "data" / "corpus" / f"{doc}.pdf")[n - 1].get_pixmap(dpi=110).save(png)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png.read_bytes()).decode()}}

HEDGE = re.compile(r"(should (strictly )?be|correct (response|answer) is|would be) is_blank"
                   r"|\b(year|scope|country) mismatch\b|\bnearest available\b|\bthe (answer|value given|value reported|figure given) does not match the question"
                   r"|\bdifferent (country|system|scope|model|year|hardware|setting)s? than (asked|requested|the question)"
                   r"|\b(though|although|however)\b[^.]{0,80}\b(does not|do not|not) (mention|name|refer to|cover|match|specify)\b"
                   r"|does not (explicitly )?(name|mention|state|give|specify|provide)[^.]{0,120}\b(reported as given|with (that|this) caveat|only one provided|only (figure|value) (provided|available|given))", re.I)
def hedged(a):
    """Hedge guard: the model gives a value while its explanation says the passages do not answer the question as asked."""
    return clean_value(a.answer_value, ()) != "is_blank" and bool(HEDGE.search(a.explanation or ""))
def scope_no(a):
    """--scope-field: the model gives a value while ticking scope_match = false."""
    return clean_value(a.answer_value, ()) != "is_blank" and getattr(a, "scope_match", True) is False

def tag(name, text):
    """--xml-tags: the block wrapped in <name>...</name>; otherwise the text as it is."""
    return f"<{name}>\n{text}\n</{name}>" if args.xml_tags else text

def assemble(head, body, examples=""):
    """The question block before the passages (default) or after them (--question-last).
    --rules-last: passages, then the rules (the SYSTEM text, which is then not sent as a system prompt), then the question block.
    Examples: between the rules and the question with --rules-last; right after the question otherwise."""
    head = tag("question", head)
    ex = ("\n\n" + tag("examples", examples)) if examples else ""
    if args.rules_last: return body + "\n\n" + tag("rules", SYSTEM) + ex + "\n\n" + head
    return body + "\n\n" + head + ex if args.question_last else head + ex + "\n\n" + body

import examples as examples_mod
EX = examples_mod.Examples(k=4, traps=1, notes=args.examples == "D2", unit_line=unit_line) if args.examples else None

def ask(row):
    chunks = retriever.top(row["id"], row["question"], args.k, max_figs=args.max_figs, twins=args.twins, max_per_doc=args.max_per_doc)
    docs = {c["doc_id"] for c in chunks}
    head = f"Question: {row['question']}\n{unit_line(row['answer_unit'])}"
    ex_text, ex_ids, ex_sims = EX.block(row["id"]) if EX else ("", [], [])
    body = tag("passages", "Passages:\n\n" + "\n".join(fmt_chunk(c) for c in chunks))
    fig_chunks = figs.top(row["id"], row["question"], args.figures) if figs else []
    if fig_chunks and not args.figures_retry_only:
        docs |= {c["doc_id"] for c in fig_chunks}
        body += "\n\n" + tag("figures", "Figures (descriptions written by a vision model):\n\n" + "\n".join(fmt_chunk(c) for c in fig_chunks))
    user = assemble(head, body, ex_text)
    t0 = time.time()
    unit_imgs = UI.images_for(chunks + (fig_chunks if fig_chunks and not args.figures_retry_only else []), IMAGE_KINDS) if args.unit_images else []
    if unit_imgs: user = [{"type": "text", "text": user + "\n\n" + UNIT_IMG_NOTE}] + UI.blocks(unit_imgs)
    a, in_tok, out_tok, cache_tok, stop = call_model(user)
    hedges = []
    if args.hedge_blank and hedged(a): hedges.append(("first", a.answer_value)); a.answer_value = "is_blank"
    if args.scope_field and scope_no(a): hedges.append(("scope-first", a.answer_value)); a.answer_value = "is_blank"
    retried = None; images = []
    if args.retry_docs and clean_value(a.answer_value, docs) == "is_blank":
        # Second look: the whole text of the top documents in the fused ranking, instead of passages.
        fused = retriever.ranked(row["id"], row["question"])
        ranking = list(dict.fromkeys(c.rsplit("#", 1)[0] for c in fused))
        top_docs = ranking[:args.retry_docs]
        named = [d for d in retry_sections.named_docs(a.explanation, list(meta.index)) if d in ranking and d not in top_docs][:args.retry_named] if args.retry_named else []
        top_docs = top_docs + named   # the papers the model itself asked for, after the ranked ones
        payload = retry_sections.retry_payload(top_docs, fused, retriever.by_id, meta, named=named) if args.retry_sections else [(d,) + retry_doc(d, fused) + (0,) for d in top_docs]
        top_docs = [d for d, _, _, _ in payload]; doc_texts = [(x, k) for _, x, k, _ in payload]   # top_docs now in the order sent (named papers after the first)
        body2 = tag("documents", "Documents:\n\n" + "\n".join(t for t, _ in doc_texts))
        if figs:
            ranked_figs = [c for c in figs.ranked(row["id"], row["question"]) if c.rsplit("#", 1)[0] in top_docs][:8]
            for c in fig_chunks:   # the question's own top figure matches, whatever document they come from
                if c["chunk_id"] not in ranked_figs: ranked_figs.append(c["chunk_id"])
            if ranked_figs:
                docs |= {c.rsplit("#", 1)[0] for c in ranked_figs}
                body2 += "\n\n" + FIG_NOTE + "\n\n" + tag("figures", "Figures (descriptions written by a vision model):\n\n" + "\n".join(fmt_chunk(figs.by_id[c]) for c in ranked_figs))
        user2 = assemble(head, body2, ex_text)
        images = [c["chunk_id"] for c in fig_chunks[:args.figure_images]] if args.figure_images else []
        if images: user2 = [{"type": "text", "text": user2 + "\n\n" + IMG_NOTE}] + [page_image(c) for c in images]
        if args.unit_images:
            retry_units = [figs.by_id[c] for c in ranked_figs] if figs and ranked_figs else []
            imgs2 = UI.images_for(retry_units, IMAGE_KINDS)
            if imgs2:
                if isinstance(user2, str): user2 = [{"type": "text", "text": user2 + "\n\n" + UNIT_IMG_NOTE}]
                user2 = user2 + UI.blocks(imgs2); unit_imgs = unit_imgs + [dict(i, stage="retry") for i in imgs2]
        a2, in2, out2, cache2, stop2 = call_model(user2)
        if args.hedge_blank and hedged(a2): hedges.append(("retry", a2.answer_value)); a2.answer_value = "is_blank"
        if args.scope_field and scope_no(a2): hedges.append(("scope-retry", a2.answer_value)); a2.answer_value = "is_blank"
        in_tok += in2; out_tok += out2; cache_tok += cache2
        retried = dict(docs=top_docs, named=named, kinds=[k for _, k in doc_texts], first_value=a.answer_value, second_value=a2.answer_value)
        if clean_value(a2.answer_value, set(top_docs)) != "is_blank":
            a, stop, docs = a2, stop2, docs | set(top_docs)
    with lock:
        usage["in"] += in_tok; usage["out"] += out_tok; usage["cache_read"] += cache_tok
        if retried: usage["retries"] = usage.get("retries", 0) + 1
        if args.unit_images and unit_imgs:
            usage["img_questions"] = usage.get("img_questions", 0) + 1; usage["img_sent"] = usage.get("img_sent", 0) + len(unit_imgs)
            usage["img_pages"] = usage.get("img_pages", 0) + sum(1 for i in unit_imgs if i["kind"] == "page"); usage["img_tokens"] = usage.get("img_tokens", 0) + sum(i["tokens"] for i in unit_imgs)
    val = clean_value(a.answer_value, docs)
    if args.number_format and str(row['answer_unit']) != 'is_blank' and val != 'is_blank': val = number_format.to_digits(val) or val
    refs = [x for x in dict.fromkeys(a.ref_ids or []) if x in meta.index]   # some providers return null for an empty list
    blank = val == "is_blank"
    if blank or not refs:
        val, refs = ("is_blank", []) if blank else (val, refs)
    ref_str = "is_blank" if blank or not refs else str(refs)
    urls = "is_blank" if blank or not refs else str([meta.loc[x, "url"] for x in refs])
    return dict(id=row["id"], question=row["question"], answer=a.answer, answer_value=val,
                answer_unit=row["answer_unit"], ref_id=ref_str, ref_url=urls,
                supporting_materials="is_blank" if blank else (a.quote or "is_blank"),
                explanation=a.explanation or "no explanation"), dict(
                id=row["id"], raw=a.model_dump(), retrieved=[c["chunk_id"] for c in chunks], figures=[c["chunk_id"] for c in fig_chunks], images=images if retried else [], unit_images=[{k: v for k, v in i.items() if k != "b64"} for i in unit_imgs] if args.unit_images else [], retry=retried, hedged=hedges, examples=ex_ids,
                stop=stop, secs=round(time.time() - t0, 1),
                usage=dict(input=in_tok, output=out_tok))

rows, raws, t0 = [], [], time.time()
with ThreadPoolExecutor(args.workers) as ex:
    futs = {ex.submit(ask, r): r["id"] for _, r in Q.iterrows()}
    for i, f in enumerate(as_completed(futs), 1):
        try:
            sub, raw = f.result(); rows.append(sub); raws.append(raw)
        except Exception as e:
            qid = futs[f]; print(f"FAILED {qid}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            import traceback; traceback.print_exc()
            raws.append(dict(id=qid, error=str(e)[:500]))
            # A failed call must still produce a row: a clean blank scores 0.05 (answerable) or 1.00
            # (unanswerable), an empty row scores 0.
            row = Q[Q.id == qid].iloc[0]
            rows.append(dict(id=qid, question=row["question"], answer="is_blank", answer_value="is_blank",
                             answer_unit=row["answer_unit"], ref_id="is_blank", ref_url="is_blank",
                             supporting_materials="is_blank", explanation="model call failed"))
        if i % 20 == 0: print(f"  {i}/{len(Q)}  {time.time()-t0:.0f}s", flush=True)

if not rows: sys.exit(f"all {len(Q)} questions failed; nothing written")
sub = pd.DataFrame(rows).set_index("id").reindex(Q["id"]).reset_index()
sub.to_csv(OUT / "submission.csv", index=False)
with open(OUT / "raw.jsonl", "w") as f:
    for r in raws: f.write(json.dumps(r) + "\n")
print(f"\n{len(rows)}/{len(Q)} answered in {time.time()-t0:.0f}s. tokens in={usage['in']:,} (cache read {usage['cache_read']:,}) out={usage['out']:,}")
print(f"blank answers: {(sub.answer_value == 'is_blank').sum()}  retries: {usage.get('retries', 0)}  length retries: {usage.get('length_retries', 0)}")
if args.unit_images: print(f"unit images: questions with images {usage.get('img_questions', 0)}, images sent {usage.get('img_sent', 0)} (page renders {usage.get('img_pages', 0)}), image tokens {usage.get('img_tokens', 0):,}")

if args.split == "train":
    sys.path.insert(0, str(ROOT / "data" / "raw")); import Score
    sol = pd.read_csv(ROOT / "data" / "raw" / "train_QA.csv"); sol = sol[sol.id.isin(sub.id)]
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): s = Score.score(sol.copy(), sub.copy(), "id")
    (OUT / "score.txt").write_text(buf.getvalue()); print(buf.getvalue())
