"""Number-format converter for answer_value.

Turns a number written with a scale word or letter into digits: 8B -> 8000000000, 1.25T -> 1250000000000,
3.7 million -> 3700000, 40 thousand -> 40000, 2.5k -> 2500. Applied only to answers of questions whose expected unit is
not is_blank (so model names such as "Llama 70B", which only occur on term questions, are never touched), and only when
the whole answer is one number plus one scale. Anything else is returned unchanged by the caller.
"""
import re
from decimal import Decimal

SCALE = {"k": 3, "thousand": 3, "m": 6, "mn": 6, "million": 6, "b": 9, "bn": 9, "billion": 9, "t": 12, "tn": 12, "trillion": 12}
# letters are case-sensitive on their own (k, M, B, T; a lowercase m or b is not a scale), words are not
PAT = re.compile(r"^(-?\d+(?:\.\d+)?)\s*(k|M|B|T|thousand|million|mn|billion|bn|trillion|tn)\.?$", re.I)

def to_digits(v):
    """The digits string for a scaled number, else None."""
    s = str(v).strip().replace(",", "")
    m = PAT.fullmatch(s)
    if not m: return None
    num, scale = m.group(1), m.group(2)
    if scale in ("m", "b", "t"): return None            # lowercase single letters: not a scale
    exp = SCALE[scale.lower()]
    d = Decimal(num).scaleb(exp)
    out = format(d.normalize(), "f")
    return out

if __name__ == "__main__":
    for x in ["8B", "1.25T", "3.7 million", "40 thousand", "2.5k", "12,000", "Llama 70B", "5m", "3 bn", "0.5 Million", "7", "[1,2]", "1.5 B."]:
        print(f"{x!r:16} -> {to_digits(x)}")
