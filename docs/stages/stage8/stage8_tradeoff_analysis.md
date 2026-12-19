# Stage 8.2 — зависимости и компромиссы между метриками

База: `fbed8e4`, dataset v2.0. Анализ использует только существующие результаты; frozen Stage 6/7 и dataset 8.1 не изменяются. Pareto membership и выбор лучшей точки не выполняются.

## Протокол

`configs/stage8/tradeoffs.json` определяет 23 зависимости, точные поля и шкалы графиков. Единица анализа — рабочая точка на конкретной LM (15 наблюдений в каждой панели). По умолчанию используются медианы run-level метрик, а для BER — среднее по status=ok (дополнительно медиана). Exact, hard и soft rates имеют знаменатель всех запланированных запусков. Raw RoBERTa ROC-AUC и TF-IDF ROC-AUC берутся из frozen pointwise test, интервалы — исходные 95% article-cluster bootstrap CI; нет инверсии AUC, повторного обучения, независимой симуляции интервалов или тестов на основании их перекрытия. AUC distance — только sensitivity.

Ранговая корреляция Спирмена использует средние ранги при ties; Kendall tau-b учитывает ties. Все коэффициенты описательные, без p-values: 15 конфигураций не являются случайной независимой выборкой методов, используют общие статьи и секреты, а внутриметодные зависимости имеют всего 3 точки. Отдельно вычисляются streaming-only (14 точек), внутриметодные (AC, Bins, Huffman, DAIRstega, по 3 точки) и альтернативная mean/median агрегация (для всех и streaming-only). DAIRstega изменяет одновременно несколько параметров; линии между конфигурациями не являются траекториями одного изолированного параметра. Константные оси и n<3 дают пустой коэффициент с явным статусом. Missing values не подставляются; counts записаны. RRC помечается квадратом (fixed payload / variable length). Никакого pooling между LM.

Forward KL: +inf сохраняется, отдельно показывается полное среднее и доля infinite runs; для рангового анализа полных значений бесконечности образуют tied верхний ранг. Это сравнение порядков, не размеров KL. Finite-only оценки не подменяют полного среднего. TVD/reverse KL на логарифмических графиках сохраняют исходные значения (все положительны); residuals около 1e-16 не означают содержательное преимущество. Дополнительная TVD sensitivity объединяет <=1e-9 в один ранг, не меняя dataset. PPL — оценка собственной LM, не человеческая естественность. Throughput — скорость обработки embedded payload, не успешно доставленной информации; hard failures не входят в numeric throughput, но учитываются в reliability.

## Основные наблюдения

| Зависимость (Spearman) | Llama | Qwen |
|---|---:|---:|
| BPT / TVD | -0.307 | -0.107 |
| BPT / reverse KL | -0.314 | -0.082 |
| BPT / raw RoBERTa AUC | -0.239 | +0.104 |
| BPT / PPL | +0.811 | +0.789 |
| BPT / exact recovery | -0.497 | -0.451 |
| BPT / encode ms/token | +0.136 | -0.175 |
| BPT / encode bit/s | +0.418 | +0.575 |
| BPT / entropy utilization | +0.861 | +0.729 |
| TVD / raw RoBERTa AUC | +0.893 | +0.857 |
| reverse KL / raw RoBERTa AUC | +0.879 | +0.871 |

BPT не определяет однозначно искажение и обнаружимость: направления внутриметодных связей различаются. Например, BPT/TVD у Huffman rho=-1 на обеих LM, у DAIRstega +1 на обеих; AC -1 на Llama и -0.5 на Qwen (только три точки на метод/LM). При увеличении ширины AC от 128 до 50000 медиана TVD снижается с 0.04606 до 0.000169 (Llama) и с 0.03053 до 0.0000289 (Qwen), raw AUC с 0.8794 до 0.4363 и с 0.6957 до 0.4922 соответственно. Полная forward KL при этом бесконечна у всех шести AC points. Всего по 12 из 15 точек каждой LM имеют +inf полного forward mean; оставшиеся ADG, Discop, RRC конечны. Это не противоречие между направлениями KL: support violation и малая конечная TVD описывают разные свойства.

На обеих LM положительная связь BPT/PPL существенно выраженнее BPT/TVD, а TVD/AUC и reverse KL/AUC — сильные положительные описательные связи. При исключении RRC BPT/PPL rho=0.820/0.785; TVD/AUC 0.881/0.868. При объединении near-zero TVD TVD/AUC 0.897/0.861. Следовательно, это наблюдение не зависит только от RRC и различий на уровне машинной точности. Это не доказывает причинность и не означает, что AUC около 0.5 устанавливает идеальную безопасность. BPT и entropy utilization имеют общий числитель; BPT и throughput также алгебраически связаны, поэтому их корреляции частично структурны. Снижение exact recovery при большей ёмкости наблюдается описательно; причины требуют совместной интерпретации Stage 7 tokenization/precision diagnostics в RQ4.

Сравнение абсолютных PPL между LM, вывод о превосходстве метода, формальная cross-model stability и Pareto membership не следуют из этих коэффициентов. Их анализ остаётся в 8.3–8.5. Дополнительные frozen метрики и diagnostic artifacts остаются доступны через dataset manifest; здесь не строится график каждого служебного поля.

## Артефакты и воспроизведение

`results/stage8/tradeoffs/relationship_points.csv` содержит точные исходные координаты 23 x 30 и CI для соответствующих AUC графиков; `relationships.csv` и `relationships.json` содержат коэффициенты по всем scopes/variants, `figures/` — SVG с двумя панелями, одинаковыми идентификаторами точек и шкалами; `manifest.json` содержит SHA-256 входного dataset manifest, config, script и generated outputs. Графики строятся без matplotlib, scipy, LM или иных новых зависимостей. Данные не округляются при статистическом анализе.

```bash
PYTHONPATH=src python scripts/audit_stage8_inputs.py --require-predictions
PYTHONPATH=src python scripts/build_stage8_dataset.py --verify
PYTHONPATH=src python scripts/analyze_stage8_tradeoffs.py --verify
pytest -q tests/unit/test_stage8_input_audit.py tests/unit/test_stage8_dataset.py tests/unit/test_stage8_tradeoffs.py
pytest -q
```

`--verify` строит производные артефакты во временном каталоге и проверяет точный набор путей и SHA-256. Полная проверка raw predictions остаётся локальной (snapshot их не содержит). Checkpoint 8.2 не является окончательной заморозкой Stage 8.
