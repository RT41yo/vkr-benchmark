# Закрытие этапа 8. Многокритериальный анализ

Исходная контрольная точка: `d4fde69`, ветка `stage8-multicriteria-analysis`.

## Результаты

- Аналитический набор данных v2.0: 30 рабочих конфигураций, 1800 запусков.
- Анализ компромиссов, 50 Парето-фронтов, межмодельная устойчивость и доказательная база RQ1–RQ4.
- Итоговый отчёт `stage8_final_report.md` и презентация `stage_8.typ`.
- Десять воспроизводимых SVG этапа 8 и диагностический SVG RRC этапа 7.
- Итоговый перечень контрольных сумм: `results/stage8/stage8_final_manifest.json`.

Новые эксперименты не проводились; аналитические результаты этапов 6–8.5 не изменялись. Дополнительные графики построены из сохранённых агрегатов; оформление обновлено. Исходные данные и критерии сравнения сохранены.

## Проверка перед закрытием

Из корня репозитория в проектном виртуальном окружении:

```bash
export PYTHONPATH=src
python scripts/audit_stage8_inputs.py --require-predictions
python scripts/build_stage8_dataset.py --verify
python scripts/analyze_stage8_tradeoffs.py --verify
python scripts/analyze_stage8_pareto.py --verify
python scripts/analyze_stage8_cross_model.py --verify
python scripts/build_stage8_rq_evidence.py --verify
python scripts/build_stage8_presentation_figures.py --verify
pytest -q
typst compile --root . docs/stages/stage8/stage_8.typ /tmp/stage_8.pdf
```

Переносимый аудит и шесть проверок воспроизводимости пройдены; пять тестов презентации пройдены. Строгий аудит исходных оценок детекторов, полный набор тестов и компиляция Typst подлежат локальной проверке. После успешной проверки и согласования с научным руководителем этап считается закрытым. Слияние в main выполняется отдельно.
