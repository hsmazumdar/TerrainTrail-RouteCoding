"""Rebuild the paper's tables (medians over test canvases of per-canvas means) from the result CSVs.

    python make_tables.py [results_folder]      default: data/results_v3

Writes Table1..Table6 CSVs into <results_folder>/tables/ and prints them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data" / "results_v3"
OUT = R / "tables"
OUT.mkdir(exist_ok=True)


def csv(name):
    return pd.read_csv(R / f"{name}.csv")


def save(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n{name}\n{df.to_string(index=False)}")


# Table 1: bits per destination, noise off (E1)
ENC = {"content_learned_prior": "proposed (learned ranker)", "turn_by_turn_uniform": "turn-by-turn (uniform)",
       "content_phrase_V64": "turn phrases", "waypoints": "waypoint list", "step_list": "step list",
       "step_list_lzma": "step list + LZMA"}
rows = []
for n in (128, 256):
    pc = csv(f"e1_compression_{n}").groupby("canvas")[list(ENC)].mean()
    for k, lab in ENC.items():
        rows.append(dict(size=n, encoding=lab, median_bits=round(pc[k].median(), 1),
                         ratio_to_proposed=round((pc[k] / pc["content_learned_prior"]).median(), 2)))
save(pd.DataFrame(rows), "Table1_compression")

# Table 2: storage (E5)
rows = []
for n in (128, 256):
    S = csv(f"e5_storage_{n}")
    for k, lab in [("learned_prior_bits", "proposed"), ("turn_by_turn_bits", "turn-by-turn"), ("waypoints_bits", "waypoints"),
                   ("step_list_bits", "step list"), ("step_list_lzma_joint_bits", "step list + LZMA (joint)")]:
        rows.append(dict(size=n, encoding=lab, destinations_per_KB=round((S.destinations / (S[k] / 8192)).median(), 1)))
save(pd.DataFrame(rows), "Table2_storage")

# Table 3: checkpoint schemes, main condition (E2/E3)
rows = []
for n in (128, 256):
    d = csv(f"e2_e3_e6_reliability_{n}")
    m = d[(d.prior == "local") & (d.p_slip == 0.05) & (d.p_miss == 0.05) & (d.drift == 0)]
    cols = ["segments", "bits", "arrive", "false_accept", "energy_ratio_arrived", "worst_ratio_arrived"]
    med = m.groupby(["scheme", "beta", "canvas"])[cols].mean().groupby(["scheme", "beta"]).median()
    for (s, b), r in med.iterrows():
        rows.append(dict(size=n, scheme=s, beta=b, **{c: round(r[c], 3) for c in cols}))
save(pd.DataFrame(rows), "Table3_checkpoint_schemes")

# Table 4: check design (E7), mean over the multi-checkpoint schemes per canvas
e7 = csv("e7_check_128")
pc = e7[e7.scheme != "single"].groupby(["check_level", "check_hash_bits", "canvas"])[["bits", "arrive", "false_accept"]].mean()
t4 = pc.groupby(["check_level", "check_hash_bits"]).median().round(3).reset_index()
t4["record"] = t4.check_level.map({0: "no check", 1: "turns only", 2: "turns + stretch lengths (final)", 3: "turns + coarse lengths"})
save(t4, "Table4_check_design")
dg = csv("diag_false_accept_128_check2k6")
dg = dg[dg.check == "checksum"]
print(f"undetected wrong arrivals (k=6): {dg.wrong_accepted.sum() / dg.wrong_arrivals.sum():.4f} "
      f"of {int(dg.wrong_arrivals.sum())}; 2^-6 = {2 ** -6:.4f}")

# Table 5: segment-level coding (E9), noise off
rows = []
for n in (128, 256):
    e = csv(f"e9_hierarchy_{n}")
    e = e[e.p_slip == 0]
    for s, b in [("equal:3", 0.0), ("opt", 1.0), ("opt", 4.0), ("every", 0.0)]:
        pc = e[(e.scheme == s) & (e.beta == b)].groupby(["canvas", "seg_code"]).bits.mean().unstack()
        ch = 100 * (pc["len"] / pc["sep"] - 1)
        rows.append(dict(size=n, scheme=s, beta=b, separator_bits=round(pc["sep"].median(), 1),
                         length_code_bits=round(pc["len"].median(), 1), length_plus_patterns_bits=round(pc["len+pat"].median(), 1),
                         median_change_pct=round(float(np.median(ch)), 1), wilcoxon_p=float(f"{wilcoxon(pc['len'], pc['sep']).pvalue:.2g}")))
save(pd.DataFrame(rows), "Table5_segment_coding")

# Table 6: leave-one-family-out (E4)
rows = []
for n in (128, 256):
    L = csv(f"e4_lofo_{n}")
    med = L.groupby(["family", "prior_trained_on", "canvas"]).V64.mean().groupby(["family", "prior_trained_on"]).median().unstack()
    for f, r in med.iterrows():
        rows.append(dict(size=n, held_out_family=f, **{f"bits_{c}": round(r[c], 1) for c in med.columns}))
save(pd.DataFrame(rows), "Table6_leave_one_family_out")
