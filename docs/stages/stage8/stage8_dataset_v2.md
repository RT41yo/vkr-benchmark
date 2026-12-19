# Stage 8.1 — аналитический dataset v2.0

База: `29951ba`, Stage 6–7 frozen на `2f91dd0`. Dataset построен из portable frozen inputs, без повторного inference. Статус: built, окончательная заморозка всего Stage 8 — checkpoint 8.7.

## Слои

- `results/stage8/operating_points_v2.csv`: 30 строк, ключ `(model_id, method_id, method_point_id)`. Все 69 исходных полей Stage 6/7 join сохраняются без изменений; добавлены параметры/termination/revision, metric-specific n/min/max/stdev, detector denominators, полная forward KL и её статус, AUC distance для sensitivity, throughput.
- `results/stage8/canonical_runs_v2.csv`: 1800 canonical runs; ключ `run_id`, включая 97 hard failures. Содержит метрики из execution logs, идентификатор статьи и sender/receiver lengths из frozen tokenization study, provenance (относительный путь журнала и номер строки). Не содержит pointwise AUC: никакой псевдорепликации. Для hard failures численные benchmark metrics отсутствуют; длины текстового канала остаются диагностическими наблюдениями.
- `metric_registry_v2.json`: определения и источники каждого столбца pointwise таблицы. Для run-level метрик определения соответствуют исходным полям Stage 6 и tokenization_runs.csv; source_log/source_line указывают canonical attempt, а article_id и tokenization fields — frozen tokenization row по run_id. `payload_bits` реконструируется только для status=ok; `roundtrip_exact` пусто при hard failure.
- `dataset_v2.0_manifest.json`: SHA-256 входов, builder, contract, выходных таблиц; отдельный каталог ссылок на 11 frozen diagnostic/QC artifacts. Не дублируем их и не включаем диагностические конфигурации в primary table.

## Throughput

В `src/vkr_benchmark/metrics/quality_reliability_performance.py::compute_performance_metrics` обе скорости имеют числитель embedded payload, знаменатель — соответствующее измеренное время. `runner/experiment.py` передаёт `encode.carrier_tokens` и `len(decode.observed_token_ids)`; `runner/streaming.py` использует receiver token IDs текстового канала. `capacity_entropy.py` определяет BPT как payload/carrier_tokens. Поэтому объединение per-run logs и tokenization по run_id восстанавливает обе скорости без допущения равенства sender/receiver. Целочисленность payload проверяется с допуском на float. Восстановление эквивалентно исходной формуле с точностью сохранённых чисел, не является проверкой против отсутствующих raw result.json. Агрегаты mean/median/min/max/stdev/n вычисляются только после per-run расчёта. Все 1703 status=ok имеют оба значения. Soft failures включены; bit/s не означает скорость успешной доставки.

## Семантика отсутствия и бесконечности

Пустая ячейка CSV — отсутствующее значение, `inf` — положительная бесконечность, не NaN. Полная forward KL mean бесконечна, если имеется хотя бы один infinite run. Finite-only статистики сохраняются отдельно. AUC distance — дополнительная sensitivity величина, raw AUC и CI не меняются. Никаких Pareto membership, ranking, composite score на этом checkpoint нет.

## Воспроизведение

```
PYTHONPATH=src python scripts/audit_stage8_inputs.py --require-predictions
PYTHONPATH=src python scripts/build_stage8_dataset.py
PYTHONPATH=src python scripts/build_stage8_dataset.py --verify
pytest -q tests/unit/test_stage8_input_audit.py tests/unit/test_stage8_dataset.py
pytest -q
```

`--verify` строит таблицы во временном каталоге и сравнивает байты с сохранёнными результатами. Локальная полная проверка predictions не меняет portable dataset. На snapshot без predictions возможен portable audit; полный локальный gate обязателен для closeout. Контракт активирован для построения данных, а точное правило tolerance dominance будет зафиксировано перед Pareto.
