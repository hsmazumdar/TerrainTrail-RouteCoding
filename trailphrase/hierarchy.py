"""Route -> segments -> decisions: the segment level of the description (design: Hierarchy, v3).

A description is a list of segments, each closed by a checkpoint. v2 ended every segment with a separator
symbol. v3 codes the segment level against a prior learned on training canvases, like the decision level:

  header  : one symbol from {learned segment patterns} + {ESC}, coded at -log2 q(symbol)
  pattern : a whole segment's decision string that recurs across training routes (e.g. D D A1). The pattern
            fixes the segment's decisions AND its length, so nothing else is sent for those decisions.
  ESC     : the segment is spelled out: its length m (code -log2 p(m), learned) and then its decisions, each
            coded against the learned branch ranker as before.

The pattern book is learned by minimum description length: a pattern is kept only when the bits it saves on
the training segments exceed the bits needed to store it. Segment corpora come from the guide's own optimiser
run on training routes, so the patterns are the segments the guide actually chooses.

Uniqueness: given the shared prior, a description decodes to exactly one decision sequence (prefix-free codes
at every level), so to exactly one route from the start; a decoding or walking error inside a segment is
caught at its checkpoint by the trace checksum (nav.trace_check).
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

MAX_M = 16                    # longest segment length with its own code; longer ones: ESC-length + Elias gamma
PATTERN_STORE_PER_TOKEN = 3.0  # bits to store one token of a pattern in the shared book (7 base tokens)
PATTERN_STORE_FIXED = 8.0      # bits to store a pattern's length and code length


def elias_gamma_bits(n: int) -> float:
    return 2 * math.floor(math.log2(max(1, n))) + 1


@dataclass
class SegmentCode:
    len_bits: dict = field(default_factory=dict)        # m -> bits (1..MAX_M), plus key 0 for 'longer'
    pat_bits: dict = field(default_factory=dict)        # pattern tuple -> bits (header)
    esc_bits: float = 0.0                               # header bits of ESC (0 when there is no pattern book)
    use_patterns: bool = True

    def length_bits(self, m: int) -> float:
        if m <= MAX_M:
            return self.len_bits.get(m, self.len_bits[0] + elias_gamma_bits(m))
        return self.len_bits[0] + elias_gamma_bits(m - MAX_M)

    def segment_bits(self, tokens, dec_bits: float) -> tuple[float, str]:
        """Bits for one segment's header + decisions; dec_bits = decisions coded against the ranker.
        Returns (bits, how) with how in {'pattern', 'escape', 'length'}."""
        tok = tuple(tokens)
        if not self.use_patterns or not self.pat_bits:
            return self.length_bits(len(tok)) + dec_bits, "length"
        esc = self.esc_bits + self.length_bits(len(tok)) + dec_bits
        p = self.pat_bits.get(tok)
        if p is not None and p < esc:
            return p, "pattern"
        return esc, "escape"

    def storage_bits(self) -> float:
        return sum(PATTERN_STORE_FIXED + PATTERN_STORE_PER_TOKEN * len(p) for p in self.pat_bits) + 8.0 * len(self.len_bits)

    def to_json(self) -> str:
        return json.dumps({"len": {str(k): v for k, v in self.len_bits.items()},
                           "pat": {"+".join(p): v for p, v in self.pat_bits.items()},
                           "esc": self.esc_bits})

    @staticmethod
    def from_json(s: str) -> "SegmentCode":
        d = json.loads(s)
        return SegmentCode({int(k): v for k, v in d["len"].items()},
                           {tuple(k.split("+")): v for k, v in d["pat"].items()}, d["esc"])


def fit_lengths(lengths) -> dict:
    """-log2 p(m) for m = 1..MAX_M plus key 0 ('longer'), add-one smoothed."""
    c = Counter(min(m, MAX_M + 1) for m in lengths)
    tot = sum(c.get(m, 0) + 1 for m in range(1, MAX_M + 2))
    out = {m: -math.log2((c.get(m, 0) + 1) / tot) for m in range(1, MAX_M + 1)}
    out[0] = -math.log2((c.get(MAX_M + 1, 0) + 1) / tot)
    return out


def fit_segment_code(segments, max_patterns: int = 256) -> SegmentCode:
    """segments: list of (tokens, dec_bits) from the guide's optimiser on training routes.
    Greedy MDL: add patterns in order of estimated net saving, re-estimating header codes, while the total
    (training segment bits + pattern book) goes down."""
    lens = fit_lengths([len(t) for t, _ in segments])
    base = SegmentCode(lens, {}, 0.0)
    by_pat = defaultdict(list)
    for t, b in segments:
        by_pat[tuple(t)].append(b)
    cand = [p for p, bs in by_pat.items() if len(bs) >= 2]

    def total(pats):
        code = _header_code(pats, segments, lens)
        return sum(code.segment_bits(t, b)[0] for t, b in segments) + code.storage_bits(), code

    def est_saving(p):
        bs = by_pat[p]
        spelled = sum(base.length_bits(len(p)) + b for b in bs)
        q = len(bs) / len(segments)
        return spelled - len(bs) * (-math.log2(q)) - (PATTERN_STORE_FIXED + PATTERN_STORE_PER_TOKEN * len(p))

    cand.sort(key=est_saving, reverse=True)
    chosen = []
    best, best_code = total(chosen)
    for p in cand[: 4 * max_patterns]:
        if len(chosen) >= max_patterns or est_saving(p) <= 0:
            break
        t, code = total(chosen + [p])
        if t < best:
            best, best_code, chosen = t, code, chosen + [p]
    return best_code


def _header_code(pats, segments, lens) -> SegmentCode:
    """Header code lengths from how often each pattern / ESC would be used (two passes, add-one smoothed)."""
    if not pats:
        return SegmentCode(lens, {}, 0.0)
    code = SegmentCode(lens, {p: 1.0 for p in pats}, 1.0)
    for _ in range(2):
        use = Counter({p: 1 for p in pats})
        use["ESC"] = 1
        for t, b in segments:
            _, how = code.segment_bits(t, b)
            use[tuple(t) if how == "pattern" else "ESC"] += 1
        tot = float(sum(use.values()))
        code = SegmentCode(lens, {p: -math.log2(use[p] / tot) for p in pats}, -math.log2(use["ESC"] / tot))
    return code
