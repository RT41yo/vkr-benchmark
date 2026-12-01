# Stage 7 — Quality Controls

Статус: **complete, diagnostic only**.

Этот checkpoint закрывает два quality control, явно предусмотренных §8
`stage7_protocol.md` и отложенных в `stage7_final_evaluation_protocol.md`:

1. `length-only classifier`;
2. `shuffled-label baseline` с перемешиванием **только train labels**.

Они не изменяют основной RoBERTa E4, исторический TF-IDF baseline, frozen Stage-6
test, пороги или результаты `final_evaluation_report.json`. Их назначение — проверить,
не объясняется ли обнаружимость простыми артефактами длины и ведёт ли заведомо
разрушенный train signal к примерно случайной классификации.

## 1. Frozen inputs

- detector dataset SHA-256:
  `43ea3b2ded135a8004a2ada7f3c3897ee3873baf0cd9283408418f99298587d9`;
- final evaluation report SHA-256:
  `9249515e6a4d2e49a71d0d7a50acbbfc0065a98f57533990f0c86d157e6987b9`;
- final test predictions SHA-256:
  `fc321b9f0d1dd2d7ad2c15376e19e6f872764beb20c426b58e39a83ed622f521`;
- selected RoBERTa tokenizer assets проверяются по `final_evaluation_lock.json`.

Stage-6 canonical artifacts не переписываются.

## 2. Length-only classifier

Для каждой LM обучается отдельная pooled Logistic Regression. На вход подаются
только три числовых признака:

- число Unicode-символов `len(text)`;
- число whitespace-separated слов `len(text.split())`;
- число RoBERTa tokens **до truncation**, с special tokens, тем же frozen tokenizer,
  который использовался основным detector pipeline.

Признаки стандартизируются `StandardScaler`; затем применяется
`LogisticRegression(C=1.0, max_iter=2000, solver=lbfgs)`.

Никакие n-grams, token IDs исходной LM, method IDs, run IDs, PPL/KL/BER и другие
benchmark metrics классификатору не передаются.

## 3. Shuffled-label baseline

Используется та же архитектура, что у Stage-7 baseline:

- char TF-IDF, n-grams 3–5;
- `min_df=2`, `max_features=100000`, `sublinear_tf=true`;
- Logistic Regression `C=1.0`, `max_iter=2000`, `class_weight=None`.

Тексты train не меняются. Переставляются только train labels, с заранее
зафиксированными seeds:

- Llama: 751;
- Qwen: 752.

Validation и test используют настоящие labels. Перемешивание не распространяется
за пределы train.

## 4. Train / validation / test discipline

Для обоих QC:

1. fit выполняется только на Stage-7 train;
2. один pooled threshold на LM выбирается только на validation по balanced accuracy;
3. test не используется для выбора признаков, параметров, seed или threshold;
4. после этого frozen Stage-6 test оценивается pooled и по всем 15 operating points.

Для test ROC-AUC используется тот же article-cluster bootstrap, что в основном
Stage-7 evaluation: 2000 resamples, seed 731, 24 article groups, shared draws.

Ожидается 64 агрегированных rows:

- 2 QC detectors × 2 LM × (1 pooled + 15 operating points) = 64;
- из них 60 per-point и 4 pooled.

## 5. Интерпретация

`length-only ROC-AUC ≈ 0.5` означает, что простой линейный классификатор по трём
длинам почти не различает cover/stego. Это не доказывает отсутствие любых length
artefacts: контроль ограничен заранее заданным семейством признаков и линейной моделью.

Высокий `length-only ROC-AUC` означает, что часть обнаружимости может быть связана с
длиной текста и должна явно учитываться при интерпретации основного детектора.

`shuffled-label ROC-AUC ≈ 0.5` является ожидаемым отрицательным контролем. Сам по себе
он не доказывает отсутствие data leakage, но сильное и систематическое отклонение от
случайного уровня требует отдельной диагностики. Нельзя повторять shuffle seeds до
получения удобного результата.

## 6. Запуск

Preflight без fit/test scoring:

```bash
PYTHONPATH=src python scripts/stage7_quality_controls.py
```

Полный диагностический запуск:

```bash
PYTHONPATH=src python scripts/stage7_quality_controls.py --write-report
```

Выходы:

```text
results/stage7/quality_controls_report.json
results/stage7/predictions/raw/quality_control_predictions.jsonl
```

`quality_controls_report.json` коммитится. Raw prediction JSONL остаётся локальным,
как и основной `final_test_predictions.jsonl`, и идентифицируется SHA-256 в отчёте.

GPU не требуется; языковые модели Llama/Qwen и RoBERTa classifier weights не
загружаются. Используется только локальный frozen RoBERTa tokenizer.


## 7. Результаты

Локальный acceptance gate: `619 passed`. Preflight завершён со `status=verified`;
`test_used_for_selection=false`. Итоговый отчёт содержит 64 строки: 60 pointwise и
4 pooled. SHA-256 `quality_controls_report.json`:
`20963abc38b30bac4d4c9fa54f8ca370e517b4ff804f7b95a9db13b6a5a56035`.
Raw quality-control predictions идентифицируются SHA-256
`63dcc34feb2dc2fa31aa6932d7521fd76de23d8349d3e99ba7d3d78923591034`.

### 7.1. Pooled test

| LM | QC | ROC-AUC | 95% article-bootstrap CI | Balanced accuracy |
|---|---|---:|---:|---:|
| Llama-3.2-3B | length-only | 0.6295 | [0.6097, 0.6513] | 0.5944 |
| Qwen3-4B-Base | length-only | 0.6163 | [0.5851, 0.6493] | 0.5764 |
| Llama-3.2-3B | shuffled-label TF-IDF | 0.4765 | [0.4551, 0.4972] | 0.4958 |
| Qwen3-4B-Base | shuffled-label TF-IDF | 0.5151 | [0.4863, 0.5437] | 0.5083 |

Для сравнения, frozen primary RoBERTa E4 имеет pooled ROC-AUC 0.8014 на Llama и
0.7830 на Qwen; исторический TF-IDF baseline — 0.6984 и 0.7094 соответственно.
Следовательно, длина текста несёт реальный диагностический сигнал, но pooled
обнаружимость основного детектора одной длиной не объясняется.

### 7.2. Pointwise length signal

Length-only сигнал существенно неоднороден по operating points. Наиболее высокие
значения наблюдаются, например, для Bins: Llama `b4` ROC-AUC 0.8515 и Qwen `b6`
ROC-AUC 0.8681. Для части современных точек length-only близок к случайному уровню
или ниже его, например RRC: 0.4535 на Llama и 0.4687 на Qwen.

Поэтому длину следует трактовать как один из реальных артефактов некоторых
конфигураций, а не как универсальное объяснение стегообнаружимости. Основные
pointwise RoBERTa результаты сохраняются без изменений.

### 7.3. Shuffled-label negative control

Pooled shuffled-label test находится около случайного уровня: 0.4765 на Llama и
0.5151 на Qwen. Это соответствует назначению отрицательного контроля: после
разрушения связи `text -> train label` устойчивый положительный pooled signal не
сохраняется.

Отдельные pointwise AUC могут заметно отклоняться от 0.5. Их нельзя использовать как
самостоятельное свидетельство сигнала: каждая точка мала (48 или 72 пары), shuffle
seed был один и зафиксирован заранее, multiplicity correction не выполнялась, а
article-bootstrap CI отражает вариацию test articles при уже фиксированном обученном
контроле и не включает вариацию по возможным shuffle seeds. Повторять seeds после
просмотра результата запрещено протоколом.

## 8. Вывод

Оба обязательных Stage-7 quality controls завершены. Length-only контроль показал,
что различия длины действительно вносят вклад в обнаружимость отдельных методов и
рабочих точек, поэтому этот фактор должен быть явно указан в итоговой интерпретации.
Однако pooled length-only AUC существенно ниже primary RoBERTa на обеих LM.
Shuffled-label baseline не показывает устойчивого положительного pooled signal и не
даёт оснований считать, что основной результат воспроизводится после разрушения
train labels.

Quality Controls являются диагностическими; frozen primary detector, Stage-6 test,
основные ROC-AUC и Stage-8 Pareto inputs не изменяются.
