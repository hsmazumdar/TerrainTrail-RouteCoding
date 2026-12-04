"""A real binary arithmetic coder for the route description (reviewer point: report actual bits, not -log2 p).

Integer arithmetic coding after Witten, Neal and Cleary (1987), 32-bit registers, frequencies quantised to
FREQ_BITS bits (every symbol gets at least frequency 1). Each segment is coded as its own codeword (the coder is
reset at every checkpoint) so that a robot that walks back to a checkpoint restarts decoding at a known bit
position: segment = [length symbol m] + m decision ranks, terminated with the usual two bits.

The decoder needs nothing but the bits and the same models, which it rebuilds at each fork from what it senses.
After decoding a segment it knows the codeword's length by re-encoding the decoded symbols, so the next segment's
start is fixed by the decoded symbols themselves.
"""
from __future__ import annotations

import math

PREC = 32
TOP = (1 << PREC) - 1
HALF = 1 << (PREC - 1)
QTR = 1 << (PREC - 2)
FREQ_BITS = 16


def quantise(probs):
    """Probabilities -> cumulative integer frequencies (each symbol >= 1), total 2^FREQ_BITS."""
    tot = 1 << FREQ_BITS
    k = len(probs)
    f = [max(1, int(p * (tot - k))) for p in probs]
    f[max(range(k), key=lambda i: probs[i])] += tot - sum(f)
    cum = [0]
    for x in f:
        cum.append(cum[-1] + x)
    return cum


class Encoder:
    def __init__(self):
        self.low, self.high, self.pending, self.bits = 0, TOP, 0, []

    def _out(self, b):
        self.bits.append(b)
        self.bits.extend([1 - b] * self.pending)
        self.pending = 0

    def encode(self, cum, s):
        rng = self.high - self.low + 1
        tot = cum[-1]
        self.high = self.low + rng * cum[s + 1] // tot - 1
        self.low = self.low + rng * cum[s] // tot
        while True:
            if self.high < HALF:
                self._out(0)
            elif self.low >= HALF:
                self._out(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QTR and self.high < 3 * QTR:
                self.pending += 1
                self.low -= QTR
                self.high -= QTR
            else:
                break
            self.low = 2 * self.low
            self.high = 2 * self.high + 1

    def finish(self):
        self.pending += 1
        self._out(0 if self.low < QTR else 1)
        return self.bits


class Decoder:
    def __init__(self, bits):
        self.bits, self.pos = bits, 0
        self.low, self.high, self.val = 0, TOP, 0
        for _ in range(PREC):
            self.val = 2 * self.val + self._bit()

    def _bit(self):
        b = self.bits[self.pos] if self.pos < len(self.bits) else 0
        self.pos += 1
        return b

    def decode(self, cum):
        rng = self.high - self.low + 1
        tot = cum[-1]
        v = ((self.val - self.low + 1) * tot - 1) // rng
        s = max(i for i in range(len(cum) - 1) if cum[i] <= v)
        self.high = self.low + rng * cum[s + 1] // tot - 1
        self.low = self.low + rng * cum[s] // tot
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low -= HALF
                self.high -= HALF
                self.val -= HALF
            elif self.low >= QTR and self.high < 3 * QTR:
                self.low -= QTR
                self.high -= QTR
                self.val -= QTR
            else:
                break
            self.low = 2 * self.low
            self.high = 2 * self.high + 1
            self.val = 2 * self.val + self._bit()
        return s


def code_segment(models, symbols):
    """models: list of probability vectors (length model first, then one per fork); symbols: their indices.
    Returns (bits list, ideal bits)."""
    enc = Encoder()
    ideal = 0.0
    for p, s in zip(models, symbols):
        enc.encode(quantise(p), s)
        ideal += -math.log2(p[s])
    return enc.finish(), ideal


def decode_segment(bits, models):
    dec = Decoder(bits)
    return [dec.decode(quantise(p)) for p in models]
