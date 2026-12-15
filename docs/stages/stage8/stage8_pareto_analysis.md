# Stage 8.3 — Pareto analysis

Base: `0c60c91`. Dataset v2.0 and Stage 8.2 are read-only inputs. `configs/stage8/pareto.json` implements section 3 of the Stage-8 contract without changing the hashed contract itself. No weighted ranking or re-selection.

## Rules

Within each LM, A dominates B if A is no worse on every objective and strictly better on at least one. Max objectives are negated internally. Equal vectors do not dominate. Full forward KL +infinity is ordered above finite values, with infinities tied. Missing objectives are explicitly marked; nondominated complete points are provisional if any point is missing. All current fronts are complete. No normalization.

Primary core: median BPT (max), median TVD (min), median raw-LM PPL (min), exact recovery over all planned runs (max), median encode ms/token (min). Detectability-aware sensitivity adds |raw RoBERTa AUC−0.5| (min); this is not an inversion of predictions or a proof of security. Raw AUC and CI remain in dataset v2.0 and Stage 8.2 figures. Joint bootstrap front uncertainty is not estimated; CI overlap is not an equality test.

Near-zero TVD sensitivity maps values in [0,1e-9] to zero only in the comparison vector, preserving transitive ties and raw measurements. This is not arbitrary pairwise epsilon dominance. Mean aggregation, streaming-only, reverse/full forward KL, decode time and encode throughput are separate sensitivity fronts. Streaming-only Jaccard uses common eligible identities and records exclusions. No pooling across LM.

## Main results

| Front | Llama | Qwen |
|---|---:|---:|
| BPT–TVD | 2 | 3 |
| BPT–full forward KL | 3 | 3 |
| BPT–reverse KL | 3 | 4 |
| BPT–PPL | 8 | 9 |
| BPT–AUC distance | 3 | 6 |
| BPT–exact recovery | 5 | 6 |
| BPT–encode time | 3 | 1 |
| BPT–encode throughput | 1 | 1 |
| Core | 15 | 14 |
| Detectability-aware | 15 | 14 |
| Core mean | 14 | 14 |
| Core streaming-only | 14/14 | 13/14 |
| Core encode throughput | 15 | 13 |

Counts are nondominated points out of 15 unless otherwise shown. Core saturation is a substantive limitation: membership cannot rank the methods and does not imply equality of performance. The 2D fronts provide more selective comparisons. Bins/b6 and RRC are on both BPT–TVD fronts; Huffman/e8 joins on Qwen. Bins/b6 is the sole BPT–encode/decode-throughput nondominated point on both models, but this says nothing about security or exact delivery. On Qwen Huffman/e4 dominates DAIR/a32-b05-k100 in the core (higher BPT, lower TVD, PPL and encode time, identical exact recovery 38/48). Adding AUC distance preserves this dominance. On Llama changing medians to means removes ADG/default (dominated by AC/p32-k2048). Near-zero TVD sensitivity does not change core or BPT–TVD membership. No claim of global optimality outside the frozen configurations.

## Reproduction

`PYTHONPATH=src python scripts/analyze_stage8_pareto.py --verify` rebuilds all outputs in a temporary directory and compares SHA-256. `pareto_membership.csv` records status and number of dominators; `dominance_pairs.csv` lists every ordered dominance witness and strictly improved fields. `pareto_fronts.json` contains definitions, membership and sensitivity differences. `membership.svg` is the overview; `point_key.csv` maps IDs. In `figures/` black outlines mark nondominated points, faded markers dominated ones; no interpolation between discrete operating points. RRC is marked as a square. See Stage 8.2 raw AUC plots for CI. Full cross-model stability is deferred to Stage 8.4.
