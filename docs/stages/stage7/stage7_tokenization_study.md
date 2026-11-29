# Stage 7 — Tokenization Study

## Scope and provenance

Implementation of §9 `stage7_protocol.md`: read-only analysis of all 1800
canonical Stage-6 runs (1703 successful pipeline executions and 97 hard decode
failures). No change to the Stage-6 run artifacts, summary, manifest, reference
distributions, decoder, detector datasets, or final evaluation. No generation,
LM loading, direct decoder replay, tokenizer loading, or retokenization.

The study audits the *recorded* output of the normative text channel, not a
fresh invocation of the tokenizer. It is a post-final-evaluation diagnostic on
frozen Stage-6 data (the external test source), not an experiment for selecting
or retraining the stegodetector. No detector predictions are read.

## Source contract

- Exact run membership from `results/stage6/dataset_v1.0_manifest.json`, pinned
  to SHA-256 `4cc8e69c0c69513e23aabdf74e633de762e21ace7e59cc943bd531024dff4e1f`.
- Verify the canonical run-ID set hash and the frozen `results/summary.parquet`
  checksum. Cross-check run identity, outcome, token exactness (successful runs),
  carrier length, secret exactness, and BER against the Parquet summary.
  **Frozen index scope clarification:** the byte-identical Parquet file
  (`ed37587856e95b9a36109b0f61d59da61bf055077bf56c8981d6a8e2986061df`)
  contains 2708 rows, including all 1800 canonical Stage-6 IDs and 908
  noncanonical IDs. The manifest's `summary_index_row_count` and
  `summary_index_status_counts` describe the canonical subset, not the physical
  table. Select exactly the manifest membership, verify its counts, and record
  the physical count and the SHA-256 of the sorted newline-delimited extra IDs
  (`28f6160f8bf691d654af732c46c0cdd9db11f67b388e3bb1c4b904abc70aabce`).
  Reject missing or duplicate IDs or unexpected extra membership; never rewrite
  the frozen Parquet or manifest. The additional rows are outside this study.

- Use the previously reconciled local `data/stage7/dataset/stage6_test_index.jsonl`
  with SHA-256 `15db6aab960cfd730b318df25607134c9d0da1e73802e7ad7420fcdf1370a8bc`.
  This is the frozen Stage-7 derived index; check its reconciliation report and
  match every carrier-text hash, preserving raw CR/CRLF bytes.
- For status=ok, read `config.json`, `result.json`, `token_ids.json`,
  `stegotext.txt`; for status=error, read `config.json`, `result.json`,
  `failure_diagnostics.json` (decode phase, including transport text and both
  sequences). Require all 1800 runs. Additional noncanonical directories are
  not considered. No trace files are needed for this specific audit.
- Validate canonical config/run ID, method/point, model/revision, prompt and
  replicate; record a deterministic SHA-256 inventory of consumed per-run files.
  This inventory provides reproducibility of the inputs read now, not a claim
  that every historical per-run file has an independent frozen byte checksum.
- Missing receiver IDs, inconsistent saved mismatch metadata, or any source
  discrepancy aborts the audit with run ID where applicable. Do not silently
  omit measurements or replace unavailable hard-failure BER with zero or one.

## Metrics and interpretation

Recompute token sequence equality and the first divergent index by comparing
sender and receiver sequences. If one is a strict prefix, the first mismatch
is at the end of the shorter sequence, as in `transport/text_channel.py`.
Report both zero-based index and one-based position, plus index divided by the
sender length (can be 1 for a receiver with an extra suffix). Equal sequences
have null mismatch position. Also report receiver minus sender token count.
Equal lengths do not imply token equality.

Outcomes are exact secret, soft failure (status=ok, nonexact secret), hard
failure (status=error). Hard failures retain null secret-exact and BER fields
in the run CSV, but count as not exact in all-run rates. Cross-tabulate token
exactness versus all three outcomes, including possible successful secret
roundtrips despite token differences. Compute mismatch position statistics only
on mismatched sequences; conditional groups with no cases have null statistics
or rates. Report counts and rates overall, by LM, by method, by LM/method and
by the 30 LM/operating-point combinations (method ID is part of point identity).
Report min/median/max mismatch position by decode outcome and hard-error types.

These are descriptive associations on the frozen sample. They do not prove
that every nonexact secret is caused by retokenization, because a controlled
sender-token decoder replay is not performed. Raw token positions are not
necessarily comparable between variable-length RRC and streaming runs;
relative positions are supplementary. No KL metrics are recomputed or replaced.

## Commands and outputs

Run from the repository root, in the usual Python 3.12 environment with the
existing storage extra (PyArrow) and the canonical local Stage-6 artifacts:

```bash
PYTHONPATH=src python scripts/stage7_tokenization_study.py
PYTHONPATH=src python scripts/stage7_tokenization_study.py --write-report
```

First command is read-only; the second writes only the two Stage-7 derived
artifacts below, after validation. Existing differing reports are rejected.

- `results/stage7/analysis/tokenization_analysis.json`
- `results/stage7/analysis/tokenization_runs.csv`

Expected fixed invariants: 1800 runs, exact/soft/hard = 1482/221/97, 97 hard
failures with token mismatch, 30 LM/point groups, 7103 per-run source files
(1703 × 4 + 97 × 3), frozen summary SHA unchanged. Overall token exactness and
mismatch-position statistics must be determined from actual artifacts.

Commit these two derived outputs with this documentation, script and tests.
Do not add canonical run artifacts, detector inputs, weights or caches.
