"""Synthetic RULER-style long-context items, generated locally from a seed (no downloads).

Haystack = held-out FineWeb-Edu documents (data/evals/datasets/haystack_fineweb_edu.jsonl), sized in
characters so the item text is tokenizer-independent (a vocab-trimmed child sees the same text).
CHARS_PER_TOKEN is calibrated for the Qwen3.5 tokenizer on this haystack (~4.4); items are sized to
~0.95 x nominal length so they fit the nominal window.

Kinds:
  niah_single    one "special magic number" needle; answer = 7-digit number
  niah_multikey  1 target + 3 distractor needles with other keys
  vt             variable tracking: 2 chains (target + distractor) of 4 hops; score = recall of chain names
  multihop       2-hop QA: "<person> works at <company>" + "<company> is headquartered in <city>",
                 with 3 distractor person/company/city chains; answer = city
"""
from __future__ import annotations

import random
import re
import string

from .data import load

CHARS_PER_TOKEN = 4.4
FILL = 0.95

_ADJ = ("quiet amber brave cold silent rapid gentle hollow bright distant frozen golden hidden lucky "
        "mellow narrow proud rustic scarlet tender vivid wild young ancient crimson").split()
_NOUN = ("river falcon lantern meadow harbor canyon pebble orchard glacier compass violin thistle beacon "
         "willow saddle quarry ember tundra marble cobalt summit parrot anchor").split()
_FIRST = ("Arlen Brisa Corvin Delphine Eamon Fenna Gideon Halla Isidor Jorunn Kester Liesel Marek Nerys "
          "Orrin Petra Quillon Rosalind Soren Tamsin Ulric Vesna Wendell Yara Zorian").split()
_LAST = ("Thornquist Vellacourt Ashgrove Brennic Calloway Duskmere Everholt Farrowind Galebrook Harrowgate "
         "Ivelstrom Jasperleigh Kettleburn Lorwynn Marchetti Norcastle Oakhurst Pemberton").split()
_CO_A = "Zentrix Qorvane Halvex Marquent Ostrelle Vantiq Corvella Brightmoor Kelvaro Tessaline Duravon Lumeris".split()
_CO_B = "Dynamics Holdings Labs Systems Logistics Foods Analytics Robotics Textiles Pharma".split()
_CITY = ("Lisbon Nairobi Osaka Montreal Krakow Valparaiso Tbilisi Hanoi Reykjavik Adelaide Bergen Cusco "
         "Marrakesh Tallinn Winnipeg Ljubljana Porto Dakar Busan Quito").split()


def _haystack(rng: random.Random, n_chars: int) -> str:
    docs = load("haystack_fineweb_edu")
    i = rng.randrange(len(docs))
    parts, tot = [], 0
    while tot < n_chars:
        t = docs[i % len(docs)]["text"].strip()
        parts.append(t)
        tot += len(t) + 2
        i += 1
    return "\n\n".join(parts)[:n_chars]


def _insert(hay: str, inserts: list[tuple[float, str]]) -> str:
    """Insert sentences at relative depths, snapped to the next sentence boundary."""
    cuts = []
    for depth, s in inserts:
        pos = int(depth * len(hay))
        j = hay.find(". ", pos)
        cuts.append((len(hay) if j < 0 else j + 2, s))
    out, last = [], 0
    for pos, s in sorted(cuts, key=lambda x: x[0]):
        out += [hay[last:pos], s + " "]
        last = pos
    out.append(hay[last:])
    return "".join(out)


def _key(rng):
    return f"{rng.choice(_ADJ)}-{rng.choice(_NOUN)}"


def make_items(kind: str, nominal_tokens: int, n: int, seed: int = 0) -> list[dict]:
    """Returns [{id, context, answers: [str], max_new_tokens}]. Deterministic in (kind, length, n, seed)."""
    items = []
    budget = int(nominal_tokens * FILL * CHARS_PER_TOKEN)
    for k in range(n):
        rng = random.Random(f"{kind}|{nominal_tokens}|{seed}|{k}")
        depth = (k + 0.5) / n  # evenly spread needle depths
        if kind in ("niah_single", "niah_multikey"):
            n_keys = 1 if kind == "niah_single" else 4
            keys = []
            while len(keys) < n_keys:
                c = _key(rng)
                if c not in keys:
                    keys.append(c)
            vals = [str(rng.randrange(1_000_000, 10_000_000)) for _ in keys]
            depths = [depth] + [rng.uniform(0.02, 0.98) for _ in keys[1:]]
            head = ("Some special magic numbers are hidden within the following text. Make sure to memorize them. "
                    "I will quiz you about the numbers afterwards.\n\n")
            q = (f"\n\nWhat is the special magic number for {keys[0]} mentioned in the provided text?\n"
                 f"Answer: The special magic number for {keys[0]} mentioned in the provided text is")
            hay = _haystack(rng, budget - len(head) - len(q) - 80 * n_keys)
            ins = [(d, f"One of the special magic numbers for {kk} is: {v}.") for d, kk, v in zip(depths, keys, vals)]
            items.append(dict(id=f"{kind}_{nominal_tokens}_{k}", context=head + _insert(hay, ins) + q,
                              answers=[vals[0]], max_new_tokens=16))
        elif kind == "vt":
            hops = 4
            names = set()
            while len(names) < 2 * (hops + 1):
                names.add("".join(rng.choice(string.ascii_uppercase) for _ in range(5)))
            names = sorted(names)
            rng.shuffle(names)
            v_t, v_d = rng.sample(range(10000, 99999), 2)
            chains = [names[: hops + 1], names[hops + 1 :]]
            stmts = []
            for chain, val in ((chains[0], v_t), (chains[1], v_d)):
                stmts.append(f"VAR {chain[0]} = {val}.")
                stmts += [f"VAR {chain[h + 1]} = VAR {chain[h]}." for h in range(hops)]
            # target chain spread around the item's depth, distractor chain uniformly; order within a chain kept
            span = 0.3
            lo = min(max(depth - span / 2, 0.02), 0.98 - span)
            d_t = [lo + span * h / hops for h in range(hops + 1)]
            d_d = sorted(rng.uniform(0.02, 0.98) for _ in range(hops + 1))
            head = ("Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
                    "Example (short): VAR QPRSA = 31415. The sky is blue. VAR MZLKT = 27182. VAR BBXNE = VAR QPRSA. "
                    "Rain falls. VAR HYUWE = VAR MZLKT. VAR CTOVF = VAR BBXNE.\nQuestion: Find all variables that are "
                    "assigned the value 31415 in the text above.\nAnswer: According to the chain(s) of variable "
                    "assignment in the text above, 3 variables are assigned the value 31415, they are: QPRSA BBXNE CTOVF\n\n"
                    "Now the real text.\n\n")
            q = (f"\n\nQuestion: Find all variables that are assigned the value {v_t} in the text above.\n"
                 f"Answer: According to the chain(s) of variable assignment in the text above, {hops + 1} variables "
                 f"are assigned the value {v_t}, they are:")
            hay = _haystack(rng, budget - len(head) - len(q) - 300)
            ins = list(zip(d_t, stmts[: hops + 1])) + list(zip(d_d, stmts[hops + 1 :]))
            items.append(dict(id=f"vt_{nominal_tokens}_{k}", context=head + _insert(hay, ins) + q,
                              answers=list(chains[0]), candidates=names, max_new_tokens=40))
        elif kind == "multihop":
            npair = 4  # 1 target + 3 distractor (person, company, city) chains
            people = rng.sample([f"{a} {b}" for a in _FIRST for b in _LAST], npair)
            cos = rng.sample([f"{a} {b}" for a in _CO_A for b in _CO_B], npair)
            cities = rng.sample(_CITY, npair)
            facts = [f"{p} works at {c}." for p, c in zip(people, cos)] + \
                    [f"{c} is headquartered in {ci}." for c, ci in zip(cos, cities)]
            # target hop-1 fact near the item depth, hop-2 fact elsewhere (forces two retrievals)
            d1 = depth
            d2 = (depth + rng.uniform(0.25, 0.75)) % 1.0
            dd = [d1] + [rng.uniform(0.02, 0.98) for _ in range(npair - 1)] + [d2] + \
                 [rng.uniform(0.02, 0.98) for _ in range(npair - 1)]
            head = ("Read the following text carefully. Some facts about people and companies are hidden in it.\n\n"
                    "Example (short): Mara Quist works at Plonk Shipping. Trees grow. Plonk Shipping is headquartered "
                    "in Oslo. Ivo Brandt works at Zeel Media. Zeel Media is headquartered in Lima.\nQuestion: In which "
                    "city is the company that Mara Quist works at headquartered?\nAnswer: The company that Mara Quist "
                    "works at is headquartered in the city of Oslo.\n\nNow the real text.\n\n")
            q = (f"\n\nQuestion: In which city is the company that {people[0]} works at headquartered?\n"
                 f"Answer: The company that {people[0]} works at is headquartered in the city of")
            hay = _haystack(rng, budget - len(head) - len(q) - 600)
            items.append(dict(id=f"multihop_{nominal_tokens}_{k}", context=head + _insert(hay, list(zip(dd, facts))) + q,
                              answers=[cities[0]], candidates=cities, max_new_tokens=12))
        else:
            raise ValueError(kind)
    return items


def score(item: dict, output: str) -> float:
    """Strict scoring so a child cannot win by listing every candidate:
    niah: the first 6+ digit number in the output must equal the needle value;
    vt: Jaccard(named variables in output, target chain);  multihop: the first candidate city named must be right."""
    kind = item["id"].rsplit("_", 2)[0]
    answers = item["answers"]
    if kind == "vt":
        said = {c for c in item["candidates"] if re.search(rf"\b{c}\b", output)}
        tgt = set(answers)
        return len(said & tgt) / len(said | tgt)
    if kind == "multihop":
        pos = [(m.start(), c) for c in item["candidates"] if (m := re.search(re.escape(c), output))]
        return float(bool(pos) and min(pos)[1] == answers[0])
    m = re.search(r"\d{6,}", output)
    return float(bool(m) and m.group(0) == answers[0])
