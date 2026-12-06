# Stage 7 — RRC Precision Margin Study

## Назначение и экспериментальный дизайн

Реализация §9 `stage7_protocol.md`, отдельно от frozen test и датасета
детекторов. Используются ровно те же 16 validation prompt groups, что и в
зафиксированном `results/stage7/analysis/ac_precision_plan.json` (seed 741).
План AC реконструируется и проверяется побайтово до формирования плана RRC.

- LM: две замороженные модели Stage 6, с теми же config SHA-256 и revision.
- RRC: `stage5-rrc-decimal-boundaries-v2`, `verify_termination=true`.
- `precision_margin`: 0, 10, 20, 40, 60; baseline 40.
- Fixed payload: 1024 бита; safety cap: 2048 carrier tokens, без увеличения.
- `P_reference`: canonical generation policy Stage 6.
- Секрет (`r01`), prompt и детерминированный RRC key одинаковы между margin.
  При margin=40 канонические конфигурации и run_id совпадают с исходным
  Stage 7 train/validation планом; артефакты сохраняются независимо.
- 16 × 5 × 2 = 160 configured attempts; по 80 на LM, 16 на margin/LM.
- Выбранная группа `s7p0082` включает известный Qwen cutoff
  `0b0e22af25613edb` (margin=40). Не исключать и не заменять эту группу.
  Событие не предписывается заранее: фиксируется фактический исход.

## Разрядность и интерпретация KL/TVD

`required_precision(1024, margin) = ceil(1024 log10(2)) + margin`.
Соответственно используются 309/319/329/349/369 десятичных значащих цифр
Decimal, а не биты или число знаков после запятой. Margin 0 не означает
вычисления с нулевой точностью.

Основные интересующие исходы: завершение embedding, длина стеготекста,
число отклонённых проверок завершения (`termination_retries`), exact/soft/hard
roundtrip, BER и точность текстового канала. Также сохраняются штатные
метрики capacity, entropy utilization, PPL, performance, KL в обоих
направлениях (ADR-0012), TVD.

**Ограничение измерения:** `explicit_rrc_q()` в
`src/vkr_benchmark/distributions/rrc_q.py` независимо восстанавливает Q
из положительных вероятностей P_reference; функция не принимает margin
и не измеряет фактические округлённые Decimal-границы конкретного encoder.
Поэтому близкие к нулю KL/TVD характеризуют принятую модель Q, но не
доказывают отсутствие погрешности конкретной реализации. Не менять
канонические метрики и не смешивать их с будущим FP64/Decimal offline study.
Разные margin могут приводить к разным траекториям токенов и контекстам LM.

## Команды

Из корня репозитория с активированной `.venv`:

```bash
PYTHONPATH=src python scripts/stage7_rrc_precision_margin.py prepare
PYTHONPATH=src python scripts/stage7_rrc_precision_margin.py prepare --write-plan
```

Зафиксировать скрипт, тесты, настоящий документ и сформированный план в Git
до GPU-запусков. План не содержит исходного текста или битовых строк секрета;
ключи эксперимента — детерминированные идентификаторы, как в AC/Stage 6.

Smoke: первая статья, все пять margin на каждой LM. Затем после проверки
запуска оставшихся 75 конфигураций каждой LM с `--all --resume`.

```bash
PYTHONPATH=src python scripts/stage7_rrc_precision_margin.py run --model-id meta-llama/Llama-3.2-3B --limit 5
PYTHONPATH=src python scripts/stage7_rrc_precision_margin.py run --model-id Qwen/Qwen3-4B-Base --limit 5
PYTHONPATH=src python scripts/stage7_rrc_precision_margin.py run --model-id meta-llama/Llama-3.2-3B --all --resume
PYTHONPATH=src python scripts/stage7_rrc_precision_margin.py run --model-id Qwen/Qwen3-4B-Base --all --resume
```

## Исходы, персистентность и агрегация

Канонический runner `run_experiment` неизменен. Локальный корень:
`data/stage7/cache/rrc_precision_margin/execution/runs/<run_id>/`.
`margin_outcome.json` — дополнительный completion marker с outcome, margin,
числом Decimal digits, длиной, termination_retries (если доступны) и хешем
`result.json`. `--resume` проверяет конфигурацию и артефакты, пропускает
только проверенные исходы; незавершённая запись требует отдельного разбора.
Не удалять и не перезаписывать результаты для получения нужного исхода.

- `ok`: штатный результат с `roundtrip_exact` true/false. Soft failure —
  `ok` с `roundtrip_exact=false`, не успешная передача.
- `hard_failure`: атрибутированная MethodError после завершённого encoder
  в decode/text_transport. Сохранить исходный failure, диагностические
  sender/receiver IDs (если доступны) и отдельно воспроизвести sender.
  Только при точном совпадении sender IDs, payload и secret_bits_read
  записать `sender_replay_metrics.json`, включая обе KL. BER недоступен.
  Если replay не совпал, остановить pipeline без фиктивных значений.
- `nontermination`: точное каноническое исключение при достижении cap.
  Сохранить config/result/outcome, длину попытки 2048, но не считать
  частичный текст валидным стеготекстом, не присваивать BER или rate=0.
  Число проверок завершения не сохранено штатным исключением и остаётся
  null; подробный interval replay при необходимости — отдельная диагностика.
- `encoder_precision_failure`: явный `RRCPrecisionError` до захвата
  завершённого sender; сохранить исключение, метрики и длина недоступны.
- Иные исключения (включая LM, I/O и непредусмотренные numerical errors)
  останавливают выполнение, не маскируются под известные исходы.

Для сравнения по каждой LM/margin использовать знаменатель 16 attempts
при оценке end-to-end exact rate, отдельно долю завершённых encoder и
conditional exact rate при завершённом encoder. Метрики завершённых sender
включают hard decode failures при валидированном replay. Для incomplete
sender метрики отсутствуют; явно указывать число доступных наблюдений.
Сравнения continuous metrics относительно margin=40 — на общих завершённых
статьях с указанием размеров парных подвыборок; не выдавать conditional
разности за эффект на всей выборке. Агрегатор будет отдельным checkpoint.

Никаких записей в Stage 6, frozen dataset, детекторы или основной отчёт
стегоанализа. Итоговый многокритериальный анализ и Парето — Stage 8.
