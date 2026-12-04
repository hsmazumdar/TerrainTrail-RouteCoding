"""Baseline route descriptions and the multi-destination store (design: Baselines, Many destinations, P6).

Bits per destination for:
  step_list      : 3 bits per cell step (8-direction chain code)
  step_list_lzma : the chain code (one byte per step) compressed by LZMA2 raw stream (no header)
  turn_by_turn   : ceil(log2(branches)) bits per fork decision, no default rule, no vocabulary
  waypoints      : 2*ceil(log2(N)) bits per route node after the start (absolute coordinates)
Phrase encodings (base tokens V<=8 and learned vocabularies) come from encoder.Instruction.bits.
"""
from __future__ import annotations

import lzma
import math

from .nav import outgoing, route_cells
from .terrain import DX, DY, Canvas

_LZ = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}]


def chain_code(cells):
    out = []
    for (x0, y0), (x1, y1) in zip(cells, cells[1:]):
        d = next(k for k in range(8) if DX[k] == x1 - x0 and DY[k] == y1 - y0)
        out.append(d)
    return out


def baseline_bits(cv: Canvas, nodes, edges, start_in) -> dict:
    cells = route_cells(cv, nodes, edges)
    cc = chain_code(cells)
    ttb, ein = 0.0, start_in
    for i, eid in enumerate(edges):
        k = len(outgoing(cv, nodes[i], ein))
        ttb += math.ceil(math.log2(k)) if k > 1 else 0
        ein = eid
    coord = 2 * math.ceil(math.log2(cv.n))
    from .nav import route_bits_local
    return {
        "content_learned_prior": route_bits_local(cv, nodes, edges, start_in),
        "step_list": 3.0 * len(cc),
        "step_list_lzma": 8.0 * len(lzma.compress(bytes(cc), format=lzma.FORMAT_RAW, filters=_LZ)),
        "turn_by_turn": ttb,
        "turn_by_turn_uniform": sum(math.log2(len(outgoing(cv, nodes[i], (start_in if i == 0 else edges[i - 1]))))
                                    for i in range(len(edges)) if len(outgoing(cv, nodes[i], (start_in if i == 0 else edges[i - 1]))) > 1),
        "waypoints": float(coord * len(edges)),
        "route_steps": len(cc),
        "route_forks": len(edges),
    }


def lzma_joint_bits(strings) -> float:
    """All destinations' step lists compressed together (best case for a general-purpose compressor)."""
    blob = b"".join(bytes(s) + b"\xff" for s in strings)
    return 8.0 * len(lzma.compress(blob, format=lzma.FORMAT_RAW, filters=_LZ))


class Trie:
    """Prefix tree over symbol sequences; memory = bits of every stored edge symbol + leaf ids."""

    def __init__(self):
        self.root = {}
        self.sym_bits = 0.0
        self.leaves = 0

    def insert(self, symbols, bits_of):
        node = self.root
        for s in symbols:
            if s not in node:
                node[s] = {}
                self.sym_bits += bits_of(s)
            node = node[s]
        self.leaves += 1

    def memory_bits(self) -> float:
        return self.sym_bits + self.leaves * math.ceil(math.log2(max(2, self.leaves)))
