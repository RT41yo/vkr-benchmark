# Stage 7 — closeout candidate

Статус: **scientific closeout ready; исходник финальной Typst-презентации подготовлен, остаётся локальная компиляция и визуальная проверка.**

## Acceptance checklist

- [x] Frozen Stage-6 external test сохранён и не использован при обучении/selection.
- [x] 5639 matched pairs / 11278 detector records; one documented Qwen RRC validation nontermination.
- [x] RoBERTa-base revision и шесть primary checkpoints зафиксированы SHA-256.
- [x] Frozen primary checkpoint: seed 713, epoch 4 для обеих LM.
- [x] TF-IDF baseline обучен только на train.
- [x] Pre-test final-evaluation lock создан до открытия test.
- [x] 30 primary per-point RoBERTa ROC-AUC + 30 baseline point rows + 4 pooled rows.
- [x] Article-cluster bootstrap CI: 2000 resamples, 24 test article groups, seed 731.
- [x] Независимый post-test audit: 64/64 strata, 64/64 CI, max numeric difference 0.
- [x] ROC curves и pooled confusion matrices подготовлены из frozen raw scores.
- [x] Training loss / validation ROC-AUC curves подготовлены из SHA-verified local summaries.
- [x] Length-only QC завершён.
- [x] Shuffled-label negative control завершён.
- [x] RRC unmatched-length diagnostic завершён.
- [x] AC precision 16/32/48 завершён.
- [x] RRC precision_margin 0/10/20/40/60 завершён.
- [x] RRC Decimal/normalized-FP64 numerical diagnostic и targeted Qwen nontermination replay завершены.
- [x] Tokenization/text-channel audit всех 1800 Stage-6 runs завершён.
- [x] Итоговый Stage-7 аналитический отчёт подготовлен.
- [x] Reproducible visualization manifest подготовлен.
- [x] Исходник финальной Stage-7 презентации Typst подготовлен.
- [ ] Локальная компиляция Typst и визуальная проверка всех слайдов.
- [ ] Финальный локальный `pytest -q` после установки closeout overlay.
- [ ] Commit/push closeout artifacts пользователем.

## Stage 8 boundary

До merge Stage 7 не добавлять Pareto-front selection, weighted ranking, composite score или выбор «лучшего» метода. Stage 7 передаёт Stage 8 только зафиксированные detector metrics, implementation-factor limitations и frozen Stage-6 operating points.
