# Stage 7 — RRC precision margin analysis

Validation-only diagnostic for the frozen 160-run margin plan; no inference or frozen-test access.

Run from repository root:
```
PYTHONPATH=src python scripts/stage7_rrc_precision_margin_analysis.py
PYTHONPATH=src python scripts/stage7_rrc_precision_margin_analysis.py --write-report
```

The script validates both plan hashes, canonical run IDs, configuration pairing,
result hashes, status accounting, token roundtrip flags and KL step counts. It
inventories the 632 relevant files. Output: `results/stage7/analysis/rrc_precision_margin_analysis.json`
and `rrc_precision_margin_runs.csv`. Existing differing outputs are rejected.
The auditor is specific to the observed cohort (no hard failures); unexpected
hard-failure artifacts require a separate audit rather than silent exclusion.

## Findings
- 160 planned runs; 152 completed embeddings, 123 exact secret roundtrips,
  29 soft failures, 5 nonterminations, 3 encoder precision failures.
- All three precision failures occurred at margin 0; the corresponding margin
  10/20/40/60 runs completed. All five nonterminations correspond to the same
  Qwen article/secret (s7p0082) and are not five independent article failures.
- Against margin 40, all 93 jointly completed comparisons at margins 10/20/60
  have identical sender and receiver tokens. At margin 0, only 7 of 28
  jointly completed comparisons have identical sender tokens.
- All 29 soft failures coincide with token transport mismatch. This association
  alone does not establish the causal mechanism; direct-token decoding is not
  performed here.
- All reported mean KL values (both directions) and TVD are at numerical-noise
  scale. The analytic Q function is independent of margin and is not a direct
  measurement of rounding errors of Decimal boundaries.
- Keep margin 40 as the frozen benchmark setting. Margin 10 is sufficient for
  the observed successful trajectories, not proven sufficient for all inputs.
  No margin tested remedies the particular Qwen cutoff.

## Limits
Continuous metrics are conditional on completion; paired deltas use only
jointly completed runs and give the paired denominator. Failure counts use
all 16 planned runs per group. Missing metrics are null, not zero. No partial
token sequences are available in the archived failures. Timing is descriptive;
execution order and GPU state were not randomized. No bootstrap or inferential
claim is made in this descriptive comparison of repeated identical trajectories.
The analysis verifies stored artifacts, not independently recomputed step
metrics or decoding. Main Stage 6/7 results remain unchanged.
