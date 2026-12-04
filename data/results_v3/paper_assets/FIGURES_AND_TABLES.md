# Paper 1 v3: figures and tables (from Results/results_v3, 3 Dec 2026)

All values are medians over the 20 test canvases per size (4 per family), from per-canvas means.

## Figure captions

**Figure 1.** Example canvases, one per terrain family (128 x 128). Grey: height. Coloured lines: trails, which follow drainage lines and ridge crests, coloured by effort grade. White dots: forks (three or more branches).

**Figure 2.** Bits per destination, noise off (E1), at 128 x 128 (a) and 256 x 256 (b). Each point is one test canvas (mean over 100 routes); bars are medians over canvases. The proposed code is coded against the trained branch ranker; "uniform turns" spends log2 of the number of branches at each fork; "turn phrases (v2)" is the earlier byte-pair phrase code; the same 8-bit end-of-route overhead is left out of all. Log scale.

**Figure 3.** Checkpoints trade bits for reliability (E2/E3; slip and miss probability 0.05 each). (a, b) Share of walks that arrive; (c, d) worst walking effort among arrived walks, relative to the least-effort route, against bits per destination. Blue: the guide's optimiser at beta = 0.25, 1, 4 and 16; grey: fixed checkpoint spacing. Points: medians over 20 canvases; bars: interquartile ranges. The optimiser lies on the same frontier as fixed spacing.

**Figure 4.** What the checkpoint checksum covers matters more than its length (E7, 128 x 128). (a) Share of walks that accept a wrong checkpoint; (b) share that arrive, against the number of checksum bits per checkpoint. Turns only: branches seen and branch taken at each noticed fork. Final: turns plus the majority grade and length (about 15 % bins) of each stretch walked. Coarse: lengths in three bins. Dashed: no check. Averaged over three multi-checkpoint schemes per canvas.

**Figure 5.** The learned segment-length code against the v2 end-of-segment separator (E9, noise off). Per cent change in bits per destination for the same checkpoint plan; each point is one canvas. The length code pays off when segments are short (many checkpoints) and costs more when they are long. The segment-pattern book kept no patterns and is not shown.

## Table 1. Bits per destination (E1, noise off)

|   size | encoding                  |   median_bits |   ratio_to_proposed |
|-------:|:--------------------------|--------------:|--------------------:|
|    128 | proposed (learned ranker) |          10.4 |                1    |
|    128 | turn-by-turn (uniform)    |          10.7 |                1.04 |
|    128 | turn phrases (v2)         |          15.7 |                1.52 |
|    128 | waypoint list             |         133.8 |               13.02 |
|    128 | step list                 |         360.4 |               34.77 |
|    128 | step list + LZMA          |         489.4 |               47.7  |
|    256 | proposed (learned ranker) |          17.6 |                1    |
|    256 | turn-by-turn (uniform)    |          18.6 |                1.03 |
|    256 | turn phrases (v2)         |          26.7 |                1.5  |
|    256 | waypoint list             |         271.2 |               15.08 |
|    256 | step list                 |         789.4 |               43.36 |
|    256 | step list + LZMA          |         783.6 |               44.37 |

## Table 2. Checkpoint schemes (E2/E3, slip 0.05, miss 0.05, prior local, 6-bit checksum)

Energy and worst: walking effort over arrived walks, relative to the least-effort route.

|   size | scheme           |   checkpoints |   bits |   arrive |   false_accept |   energy_arrived |   worst_arrived |
|-------:|:-----------------|--------------:|-------:|---------:|---------------:|-----------------:|----------------:|
|    128 | every 2 forks    |           5.2 |   54.6 |    0.972 |          0.012 |             1.51 |            2.62 |
|    128 | every 3 forks    |           3.6 |   44.6 |    0.972 |          0.012 |             1.64 |            3.15 |
|    128 | every 4 forks    |           2.9 |   40.6 |    0.96  |          0.012 |             1.84 |            3.71 |
|    128 | every fork       |          10   |   76.2 |    0.98  |          0.02  |             1.29 |            1.98 |
|    128 | optimiser b=0.25 |           2.9 |   40   |    0.952 |          0.01  |             1.79 |            3.58 |
|    128 | optimiser b=1    |           5.4 |   54.3 |    0.97  |          0.015 |             1.51 |            2.76 |
|    128 | optimiser b=4    |           8   |   67.1 |    0.98  |          0.015 |             1.41 |            2.32 |
|    128 | optimiser b=16   |           8.4 |   69.5 |    0.982 |          0.012 |             1.37 |            2.26 |
|    128 | one segment      |           1   |   28.1 |    0.838 |          0.005 |             2.5  |            5.68 |
|    256 | every 2 forks    |           8.3 |   87.2 |    0.965 |          0.02  |             1.49 |            2.38 |
|    256 | every 3 forks    |           5.8 |   70.3 |    0.945 |          0.025 |             1.66 |            2.72 |
|    256 | every 4 forks    |           4.4 |   63.7 |    0.935 |          0.02  |             1.83 |            3.21 |
|    256 | every fork       |          16.1 |  123.1 |    0.972 |          0.028 |             1.3  |            1.87 |
|    256 | optimiser b=0.25 |           5.4 |   68.8 |    0.94  |          0.015 |             1.69 |            2.88 |
|    256 | optimiser b=1    |          10.2 |   92.1 |    0.972 |          0.01  |             1.48 |            2.35 |
|    256 | optimiser b=4    |          12.8 |  106.8 |    0.975 |          0.015 |             1.4  |            2.1  |
|    256 | optimiser b=16   |          13   |  107.9 |    0.975 |          0.02  |             1.38 |            2.05 |
|    256 | one segment      |           1   |   37.8 |    0.588 |          0.005 |             2.44 |            4.58 |

## Table 3. Checkpoint check design (E7, 128 x 128; mean over every 3 forks, every fork, optimiser beta = 4)

| record                          |   k_bits |   bits |   arrive |   false_accept |
|:--------------------------------|---------:|-------:|---------:|---------------:|
| no check                        |        0 | 19.614 |    0.448 |          0.56  |
| turns only                      |        4 | 45.401 |    0.703 |          0.293 |
| turns only                      |        6 | 58.516 |    0.7   |          0.295 |
| turns + stretch lengths (final) |        3 | 39.194 |    0.892 |          0.097 |
| turns + stretch lengths (final) |        4 | 46.261 |    0.948 |          0.045 |
| turns + stretch lengths (final) |        6 | 60.464 |    0.98  |          0.01  |
| turns + stretch lengths (final) |        8 | 73.447 |    0.993 |          0     |
| turns + stretch lengths (final) |       12 | 98.591 |    0.99  |          0     |
| turns + coarse lengths          |        6 | 59.785 |    0.917 |          0.075 |
| turns + coarse lengths          |       12 | 98.221 |    0.922 |          0.067 |

Undetected wrong arrivals with the 6-bit final checksum: 1.87 % of 22,336 (expected 2^-6 = 1.56 %).

## Table 4. Segment-level coding (E9, noise off)

|   size | scheme             |   separator_bits |   length_code_bits |   length_plus_patterns_bits |   median_change_pct |   wilcoxon_p |
|-------:|:-------------------|-----------------:|-------------------:|----------------------------:|--------------------:|-------------:|
|    128 | every 3 forks      |             37.5 |               41.2 |                        41.2 |                10.4 |      1.9e-06 |
|    128 | optimiser beta = 1 |             44.7 |               51.7 |                        51.7 |                15.5 |      1.9e-06 |
|    128 | optimiser beta = 4 |             67.7 |               62   |                        62   |                -6.4 |      1.9e-06 |
|    128 | every fork         |             83.1 |               69.9 |                        69.9 |               -15.9 |      1.9e-06 |
|    256 | every 3 forks      |             66.4 |               73.8 |                        73.8 |                10.8 |      1.9e-06 |
|    256 | optimiser beta = 1 |             89.5 |               98.1 |                        98.1 |                10.8 |      1.9e-06 |
|    256 | optimiser beta = 4 |            124.6 |              114.5 |                       114.5 |                -8.8 |      1.9e-06 |
|    256 | every fork         |            155.8 |              130.9 |                       130.9 |               -15.9 |      1.9e-06 |

## Table 5. Leave-one-family-out: bits per destination (minimum-bits plan) with the prior trained on all families vs without the held-out family

|   size | held_out_family   |   bits_held_out |   bits_in_family |
|-------:|:------------------|----------------:|-----------------:|
|    128 | floodplain        |            28.6 |             28.9 |
|    128 | hills             |            25.4 |             25.4 |
|    128 | mesa              |            29.1 |             29.1 |
|    128 | ridges            |            28.1 |             28.1 |
|    128 | valley            |            27.4 |             27.3 |
|    256 | floodplain        |            40   |             40.3 |
|    256 | hills             |            36   |             36.1 |
|    256 | mesa              |            38.9 |             39.3 |
|    256 | ridges            |            39.2 |             39.4 |
|    256 | valley            |            39.6 |             39.8 |

## Table 6. Storage: destinations per kilobyte (all nodes of a canvas from one home, prefix tree)

|   size | encoding                 |   destinations_per_KB |
|-------:|:-------------------------|----------------------:|
|    128 | proposed                 |                 507.7 |
|    128 | turn-by-turn             |                 505   |
|    128 | waypoints                |                 282.4 |
|    128 | step list                |                 159.3 |
|    128 | step list + LZMA (joint) |                 115.3 |
|    256 | proposed                 |                 451.9 |
|    256 | turn-by-turn             |                 450.8 |
|    256 | waypoints                |                 247.7 |
|    256 | step list                |                 140   |
|    256 | step list + LZMA (joint) |                 108.8 |

Shared prior (ranker weights and code tables): 803 bits.
