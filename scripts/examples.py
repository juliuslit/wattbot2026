"""Similar practice questions as examples (dynamic few-shot).

For a question, the K most similar answerable train questions by cosine on the stored query embeddings
(data/index/queries_dense.npy, the same vectors retrieval uses), plus the T nearest train trap questions
(answer key is_blank), so the reader keeps seeing that blank is a valid answer. The pool is the 245 train
questions only: a train question never gets itself (leave-one-out), control questions are never examples.

D1: question, expected unit (the --unit-line wording), the key's answer_value.
D2: D1 plus the key's supporting_materials note and ref_id, labelled as a source note for that example only.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

IDX = Path("data/index")
INTRO = ("Examples: how the answer key writes answers to similar questions. Use them for form and conventions only "
         "(precision, the bare value, the exact term, 1/0, [low,high], is_blank); take the answer itself only from the passages.")
NOTE_LABEL = ("Source note from the answer key (for this example only; not a passage for the current question: "
              "the answer and the citations must still come from the passages provided)")

class Examples:
    def __init__(self, k=4, traps=1, notes=False, unit_line=None, train_csv="data/raw/train_QA.csv"):
        self.k, self.t, self.notes = k, traps, notes
        self.unit_line = unit_line or (lambda u: f"Expected unit: {u}")
        ids = json.load(open(IDX / "queries_ids.json")); self.pos = {q: i for i, q in enumerate(ids)}
        E = np.load(IDX / "queries_dense.npy").astype(np.float32)
        self.E = E / np.linalg.norm(E, axis=1, keepdims=True)
        self.train = pd.read_csv(train_csv).set_index("id")
        pool = [q for q in self.train.index if q in self.pos]
        self.answerable = [q for q in pool if str(self.train.loc[q, "answer_value"]) != "is_blank"]
        self.traps = [q for q in pool if str(self.train.loc[q, "answer_value"]) == "is_blank"]

    def pick(self, qid):
        """Example ids for qid: K nearest answerable train questions, then T nearest train traps; never qid itself."""
        v = self.E[self.pos[qid]]
        def nearest(cands, n):
            c = [q for q in cands if q != qid]
            sims = self.E[[self.pos[q] for q in c]] @ v
            return [c[i] for i in np.argsort(-sims)[:n]], [float(sims[i]) for i in np.argsort(-sims)[:n]]
        a, sa = nearest(self.answerable, self.k); t, st = nearest(self.traps, self.t)
        ex = a + t
        assert qid not in ex, qid   # leak check: a question must never see its own answer
        return ex, sa + st

    def one(self, q):
        r = self.train.loc[q]
        s = f"Question: {r['question']}\n{self.unit_line(r['answer_unit'])}\nanswer_value: {r['answer_value']}"
        if self.notes:
            s += f"\n{NOTE_LABEL}: {r['supporting_materials']} | ref_id: {r['ref_id']}"
        return s

    def block(self, qid):
        """(text, example ids, similarities) for qid."""
        ex, sims = self.pick(qid)
        text = INTRO + "\n\n" + "\n\n".join(f"--- Example {i}\n{self.one(q)}" for i, q in enumerate(ex, 1))
        return text, ex, sims
