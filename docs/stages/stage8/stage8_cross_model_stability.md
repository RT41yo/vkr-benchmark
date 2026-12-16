# Stage 8.4 — Cross-model stability

Base: `95cd428` (Stage-7 snapshot + verified overlays 8.0–8.3). No new generation, detector training, point selection or modification of earlier results. Inputs: dataset v2.0, Stage 8.2 relationships, Stage 8.3 fronts/edges; their manifests and output hashes are verified. See `configs/stage8/cross_model.json` for metric selection and policy. This is the quantitative evidence for RQ1, not yet the final synthesis of RQ1–RQ4.

## Design

Match the 15 operating-point identities (`method_id`, `method_point_id`) on Llama and Qwen, checking identical method parameters and termination rules. Compare ranks within each LM (average ranks for ties, rank 1 preferred for min/max, ascending descriptive for non-objectives), Spearman rho and Kendall tau-b, number of concordant/discordant pairs and rank shifts. No p-values or pooled cross-model ranking. Signed finite differences are Qwen minus Llama, in the original metric units; no relative percentage changes or claims of absolute superiority from PPL/token/timing/AUC differences. Both-infinite KL pairs have a distinct status and no numerical delta. +infinity is a tied upper rank, not a large finite replacement. For raw AUC, compare numeric order without declaring AUC below 0.5 better; keep original CI in the delta table. AUC distance is the separate Stage 8.3 sensitivity objective.

Llama has 72 runs per point and Qwen 48. A secondary common-repeat analysis matches 720 keys (point, article, prompt, replicate label r01/r02) across models, 48 per point on each. Reaggregate numeric metrics on status=ok and reliability on all scheduled runs. Check full reaggregation against the frozen point estimates first. This is a sample-composition check, not a newly frozen benchmark or a paired randomization design; matching labels does not imply identical random draws across LM. Detector AUC is not recomputed on the subset. RRC is marked as a different termination mode; repeat the rank analysis on 14 streaming points. TVD <= 1e-9 tied only in the named sensitivity variant. No joint bootstrap of AUC or fronts; separate detectors and tokenizers limit causal interpretation.

## Metric order stability

| Metric | Spearman rho | Kendall tau-b | Spearman common repeats |
|---|---:|---:|---:|
| BPT | 0.893 | 0.733 | 0.886 |
| Entropy utilization | 0.979 | 0.905 | 0.982 |
| TVD | 0.993 | 0.962 | 0.993 |
| Reverse KL | 0.986 | 0.943 | 0.975 |
| Full forward KL | 1.000 | 1.000 | 1.000 |
| Raw RoBERTa AUC | 0.932 | 0.790 | n/a |
| AUC distance | 0.932 | 0.790 | n/a |
| PPL | 0.782 | 0.676 | 0.782 |
| Exact recovery | 0.764 | 0.644 | 0.807 |
| Mean BER | 0.914 | 0.814 | 0.882 |
| Encode ms/token | 0.986 | 0.943 | 0.975 |
| Decode ms/token | 0.996 | 0.981 | 1.000 |
| Encode bit/s | 0.993 | 0.962 | 0.989 |

TVD order has 103 concordant and 2 discordant pairs out of 105; near-zero tie sensitivity gives rho=0.992844. Full forward KL has 12/15 points with +infinity on both LM: perfect rank agreement does not imply perfect agreement of magnitudes or discriminate within the infinite class. Timing and throughput ordering is stable for the tested hardware/protocol, not necessarily absolute timing. Reliability and PPL are less stable than distortion. Bins/b1 exact-recovery rank worsens by 8.5 rank positions (ties averaged), AC/p32-k50000 capacity rank worsens by 5. This illustrates that a high aggregate rank correlation does not preclude individual reversals. The common-repeat sensitivity does not change the broad pattern, though exact-recovery rho increases from 0.764 to 0.807. No universal cross-LM superiority is inferred.

Carrier length gives rho=-1 because all 14 streaming points have median 256 on both models and the lone RRC point moves from below to above 256 (246.5 vs 317.5); without RRC the axis is constant and correlation undefined. This is a protocol artifact, not general reversal of text lengths.

## Pareto and dominance stability

For each of 25 frozen front definitions, compare sets of nondominated identities on common eligible points. Jaccard = intersection/union. Compare sets of directed dominance edges separately; reversed edges are counted by orientation, and Jaccard is undefined for two empty sets (not 1). Do not count the absence of an edge as evidence of stable dominance.

| Front | Llama count | Qwen count | Membership Jaccard | Edge Jaccard |
|---|---:|---:|---:|---:|
| BPT–TVD | 2 | 3 | 0.667 | 0.800 |
| BPT–full forward KL | 3 | 3 | 1.000 | 0.772 |
| BPT–reverse KL | 3 | 4 | 0.750 | 0.783 |
| BPT–PPL | 8 | 9 | 0.545 | 0.276 |
| BPT–AUC distance | 3 | 6 | 0.500 | 0.632 |
| BPT–exact recovery | 5 | 6 | 0.375 | 0.333 |
| BPT–encode time | 3 | 1 | 0.333 | 0.717 |
| BPT–encode throughput | 1 | 1 | 1.000 | 0.800 |
| BPT–decode throughput | 1 | 1 | 1.000 | 0.762 |
| Core | 15 | 14 | 0.933 | 0.000 |

Capacity–TVD shares Bins/b6 and RRC; Huffman/e8 joins on Qwen. Capacity–exact shares AC/p32-k128, Bins/b6, RRC (3 of union 8); two DAIR configurations leave, Bins/b4, Discop and Huffman/e8 join. Capacity–AUC distance has three shared members and three additional Qwen members. High core overlap reflects saturation (15/15 vs 14/15), not robust dominance: Llama has zero core dominance edges, Qwen has one (Huffman/e4 over DAIR/a32-b05-k100). Even full membership overlap does not guarantee identical dominance relations: BPT–forward KL has 78 common of 101 union edges, nine reversals. BPT–encode time has high rank agreement for the time metric alone but different front membership. The composition of the criteria and the LM condition matter jointly. No global optimum outside the sampled points is implied.

## Trade-off stability

Compare Stage 8.2 coefficients using the same relationship, scope, variant and fields. 17/23 primary all-point correlations have the same exact sign; 6/23 change sign (capacity vs raw RoBERTa/TF-IDF AUC, AUC distance, encode/decode time and hard failure rate). Sign changes in weak correlations are not evidence of a statistically significant reversal. Key stable patterns: TVD–RoBERTa AUC 0.893/0.857; reverse KL–AUC 0.879/0.871; BPT–PPL 0.811/0.789; BPT–exact -0.497/-0.451. BPT–AUC -0.239/+0.104 remains weak. All 200 paired records including sensitivities and within-method relations are retained; undefined correlations are explicit. This is a controlled comparison of observed patterns, not causality or population inference.

## Implementation context (not causal decomposition)

| Condition | Exact secret | Hard failures | Soft failures | Token mismatches |
|---|---:|---:|---:|---:|
| Llama | 882/1080 | 58 | 140 | 199 |
| Qwen | 600/720 | 39 | 81 | 120 |

All 97 hard failures have token mismatch; one Llama exact secret recovery occurs despite token mismatch. RRC median BPT 4.154/3.228, median carriers 246.5/317.5; exact recovery 66/72 vs 43/48. RRC stego detector truncation 1/72 vs 14/48, frozen raw AUC 0.461/0.549. Separate detectors, text length and truncation prevent interpreting that AUC difference as an isolated LM effect. The Stage-7 final report and nontermination diagnostic document an RRC/Qwen cutoff in train/validation, not a new Stage-6 test failure; it is not inserted into the 1800-run denominator. AC precision and RRC Decimal/FP64 diagnostics remain read-only Stage-7 evidence, not new points; do not infer a quantitative causal contribution to the cross-LM differences from these diagnostic studies.

## Interim RQ1 answer

For these seven methods and 15 frozen configurations, comparative ordering is strongly preserved for distribution distortion and computational metrics; capacity, detector order and entropy utilization also show positive rank agreement. Exact recovery and model-dependent quality are more sensitive. Multicriteria conclusions are only partially transferable (e.g. Jaccard 0.375 for BPT–exact recovery, 0.500 for BPT–AUC distance, 0.667 for BPT–TVD). A high-dimensional front with high overlap is not sufficient evidence of robust comparisons. The study compares two LM conditions including their tokenizers and frozen evaluation pipelines, not all LMs or an isolated causal effect of model weights. Other experimental conditions and implementation diagnostics are synthesized in Stage 8.5.

## Reproduction and reading order

`PYTHONPATH=src python scripts/analyze_stage8_cross_model.py --verify` rebuilds in a temporary directory and compares SHA-256. Output folder `results/stage8/cross_model/`: `metric_stability.csv` (86 rows), `point_deltas.csv` (1247), `front_stability.csv` and `dominance_stability.csv` (25 each), `dominance_edges.csv` (1007 union edges across fronts), `tradeoff_stability.csv` (200), `implementation_context.csv` (32), `point_key.csv`, machine-readable JSON and manifest. Figures: `metric_rank_stability.svg`, `front_overlap.svg`, `dominance_overlap.svg`, `rank_changes.svg`. Read the first three in that order; rank changes are a detailed lookup. The rank-change heatmap uses Qwen minus Llama rank numbers; positive is worse only for preference-ranked metrics, not for descriptive ranks. No new dependencies.
