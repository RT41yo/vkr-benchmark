# Stage 7 — итоговый отчёт: эмпирический стегоанализ и особенности реализации

Статус: **экспериментальная и аналитическая части завершены; итоговая визуализация подготовлена.** Парето-анализ и многокритериальное ранжирование не выполняются и остаются Stage 8.

## 1. Цель и границы этапа

Stage 7 отвечает на два самостоятельных вопроса:

1. можно ли по одному только транспортируемому тексту отличить stegotext от обычной генерации той же языковой модели;
2. насколько результаты benchmark зависят от реализационных факторов, которые не следует смешивать с основными Stage-6 метриками: вычислительной точности, численной арифметики RRC и tokenization/text-channel roundtrip.

Постановка детектора — passive, text-only, prompt-unaware. Детектору не передаются prompt, token IDs, method ID, secret/key, PPL/KL/BER, статус декодирования или другие benchmark metadata.

## 2. Dataset и изоляция test

Frozen test полностью наследуется от Stage 6: 1800 stegotexts, включая все 97 hard decode failures с доступным transport text. Для каждого stegotext формируется matched ordinary cover той же LM, prompt и sender carrier length; для RRC это фактическая переменная длина sender sequence.

Stage-7 train/validation сформированы из отдельных article groups. После воспроизведённого Qwen/RRC cutoff одного validation embedding итоговый detector dataset содержит:

- 5639 matched pairs / 11278 text records;
- train: 2880 pairs / 5760 records;
- validation: 959 pairs / 1918 records;
- external Stage-6 test: 1800 pairs / 3600 records;
- 152 article groups;
- классы cover/stego строго сбалансированы 1:1 в каждой сохранённой паре.

Единственное исключение — Qwen RRC validation run `0b0e22af25613edb`, который воспроизводимо достиг 2048 carrier tokens без termination candidate. Он исключён как **пара** stego+cover согласно заранее документированному §11 протокола; split и test не менялись.

Dataset SHA-256: `43ea3b2ded135a8004a2ada7f3c3897ee3873baf0cd9283408418f99298587d9`.

## 3. Детекторы и обучение

### 3.1. Основной детектор

Основной detector — `FacebookAI/roberta-base`, revision `e2da8e2f811d1448a5b465c236feacd80ffbac7b`. Для каждой исходной LM обучается отдельный pooled binary classifier.

Фиксированная конфигурация:

- text-only input;
- `max_length=512`, truncate-right, dynamic padding;
- AdamW, learning rate `2e-5`, weight decay `0.01`;
- максимум 4 эпохи;
- linear schedule, warmup 10%;
- microbatch 4 × gradient accumulation 8 = effective batch 32;
- seeds 711, 712, 713;
- выбор checkpoint только по pooled validation ROC-AUC;
- test не используется для выбора seed, epoch, threshold или гиперпараметров.

Все шесть primary runs достигли лучшего validation ROC-AUC на эпохе 4. Seed 713 выбран для обеих LM:

| LM | seed 711 | seed 712 | seed 713 | выбран |
|---|---:|---:|---:|---|
| Llama-3.2-3B | 0.7983 | 0.7976 | **0.8032** | 713, epoch 4 |
| Qwen3-4B-Base | 0.7887 | 0.7829 | **0.7902** | 713, epoch 4 |

Training curves показывают одновременно устойчивое снижение mean batch loss и рост validation ROC-AUC:

- `results/stage7/figures/roberta_training_llama-3.2-3b.svg`;
- `results/stage7/figures/roberta_training_qwen3-4b-base.svg`.

### 3.2. E8 ablation

Дополнительно выполнена validation-only серия с горизонтом до 8 эпох. Средний best validation ROC-AUC вырос относительно primary E4 на `+0.00477` для Llama и `+0.00390` для Qwen. Однако 8-epoch run использует другой linear LR schedule уже на эпохах 1–4, поэтому это **не чистый эффект дополнительных эпох 5–8**. На Qwen seed 713 E8 best AUC оказался ниже primary на `−0.00216`.

Ablation не участвовал в выборе frozen test detector и не меняет primary checkpoint. Визуализация: `results/stage7/figures/roberta_e4_vs_e8_validation.svg`.

### 3.3. Baseline

Baseline — char TF-IDF n-grams 3–5 + Logistic Regression. TF-IDF fit выполняется только на train; threshold фиксируется по pooled validation balanced accuracy.

## 4. External test: основная обнаружимость

Основной результат Stage 7 — 30 per-point ROC-AUC для frozen RoBERTa E4: 15 operating points × 2 LM. 95% CI рассчитаны article-cluster bootstrap по 24 test article groups, 2000 resamples, seed 731. Pooled ROC-AUC является вторичным агрегатом и не равен среднему 15 pointwise AUC.

### 4.1. Pooled test

| LM | TF-IDF ROC-AUC [95% CI] | RoBERTa E4 ROC-AUC [95% CI] | RoBERTa balanced accuracy |
|---|---:|---:|---:|
| Llama-3.2-3B | 0.6984 [0.6773; 0.7217] | **0.8014 [0.7881; 0.8157]** | 0.7449 |
| Qwen3-4B-Base | 0.7094 [0.6851; 0.7344] | **0.7830 [0.7668; 0.8005]** | 0.7250 |

Pooled ROC curves:

- `results/stage7/figures/roc_curve_llama-3.2-3b.svg`;
- `results/stage7/figures/roc_curve_qwen3-4b-base.svg`.

Confusion matrices при единственном threshold на LM, выбранном **до test**:

- `results/stage7/figures/confusion_matrix_roberta_llama-3.2-3b.svg`;
- `results/stage7/figures/confusion_matrix_roberta_qwen3-4b-base.svg`.

### 4.2. Pointwise RoBERTa ROC-AUC

| Method / point | Llama | Qwen |
|---|---:|---:|
| Bins b1 | 0.9975 | 0.9783 |
| Bins b4 | 0.9994 | 0.9787 |
| Bins b6 | 0.9996 | 0.9970 |
| Huffman e2 | 0.9948 | 0.9857 |
| Huffman e4 | 0.9608 | 0.9653 |
| Huffman e8 | 0.7477 | 0.9136 |
| AC p32-k128 | 0.8794 | 0.6957 |
| AC p32-k2048 | 0.6535 | 0.5365 |
| AC p32-k50000 | 0.4363 | 0.4922 |
| ADG default | 0.5214 | 0.5052 |
| Discop default | 0.3972 | 0.5074 |
| DAIRstega a8-b1-k100 | 0.9703 | 0.9280 |
| DAIRstega a16-b075-k100 | 0.9298 | 0.7418 |
| DAIRstega a32-b05-k100 | 0.9940 | 0.9848 |
| RRC payload1024-margin40 | 0.4606 | 0.5486 |

Полные per-point CI и baseline сравнения представлены в:

- `results/stage7/analysis/roc_auc_llama-3.2-3b.svg`;
- `results/stage7/analysis/roc_auc_qwen3-4b-base.svg`;
- `results/stage7/analysis/stage6_stage7_operating_points.csv`.

ROC-AUC около 0.5 не доказывает идеальную необнаружимость. Значение ниже 0.5 также не инвертируется post hoc: например, Discop/Llama `0.3972 [0.3061; 0.4959]` фиксируется в исходном направлении score.

## 5. Quality controls

### 5.1. Length-only classifier

Отдельный classifier получает только три признака: character count, whitespace word count и число RoBERTa tokens до truncation.

| LM | Length-only ROC-AUC [95% CI] | Primary RoBERTa ROC-AUC |
|---|---:|---:|
| Llama | 0.6295 [0.6097; 0.6513] | 0.8014 |
| Qwen | 0.6163 [0.5851; 0.6493] | 0.7830 |

Следовательно, длина текста несёт реальный диагностический сигнал, но pooled обнаружимость основного детектора одной длиной не объясняется. Эффект сильно неоднороден по operating points: Bins достигает length-only AUC 0.8515 (Llama b4) и 0.8681 (Qwen b6), тогда как RRC остаётся около случайного уровня: 0.4535 / 0.4687.

### 5.2. Shuffled-label negative control

После заранее зафиксированного перемешивания **только train labels** pooled test ROC-AUC составляет 0.4765 на Llama и 0.5151 на Qwen. Устойчивый положительный signal исчезает, что соответствует назначению negative control. Один shuffle seed не позволяет оценивать вариативность по случайным перестановкам, поэтому seeds после просмотра test не повторяются.

Сводная визуализация primary, baseline и QC: `results/stage7/figures/quality_controls_pooled.svg`.

## 6. RRC matched vs unmatched length

Основная RRC оценка использует matched cover длины, равной соответствующей sender sequence. Дополнительный post-test diagnostic заменяет cover на отдельную 256-token ordinary generation, не меняя stego score.

Для RoBERTa:

- Llama: 0.46065 → 0.45409, delta `−0.00656`, CI delta включает 0;
- Qwen: 0.54861 → 0.58420, delta `+0.03559`, 95% CI delta `[0.00608; 0.06858]`.

Qwen delta является номинальным post-test diagnostic без multiplicity correction; абсолютный unmatched ROC-AUC CI `[0.4735; 0.6940]` включает 0.5. Поэтому результат показывает чувствительность к политике длины, но не заменяет matched-length main metric и не является самостоятельным доказательством обнаружимости RRC.

## 7. Arithmetic Coding precision

Validation-only factorial diagnostic: precision 16/32/48, `top_k=2048`, 256 carrier tokens, 16 article groups, обе LM, всего 96 runs.

| LM | precision | median run-mean KL(stego||ref) | median run-mean TVD | exact secret |
|---|---:|---:|---:|---:|
| Llama | 16 | 0.034219 | 0.023641 | 15/16 |
| Llama | 32 | 0.010333 | 0.007079 | 16/16 |
| Llama | 48 | 0.008657 | 0.005930 | 16/16 |
| Qwen | 16 | 0.022355 | 0.015297 | 14/16 |
| Qwen | 32 | 0.008131 | 0.005565 | 13/16 |
| Qwen | 48 | 0.007275 | 0.004988 | 16/16 |

p16 даёт устойчиво большее искажение относительно p32. Для p48−p32 exploratory paired intervals по KL/TVD включают 0; это не equivalence test и не доказательство отсутствия выгоды p48. Все reverse-KL шаги бесконечны из-за различия support и сохраняются как `inf`, а не заменяются большим конечным числом.

Графики: `results/stage7/analysis/ac_precision_kl.svg`, `ac_precision_tvd.svg`.

## 8. RRC precision margin и численная арифметика

### 8.1. precision_margin

Проверены `0/10/20/40/60` на 16 validation groups для обеих LM: 160 planned runs.

Итог: 152 completed embeddings, 123 exact, 29 soft failures, 5 nonterminations, 3 encoder precision failures. Все три precision failures возникли только при margin 0. Все пять nonterminations относятся к одной Qwen article/secret trajectory `s7p0082` при всех margins.

Для margin 10/20/60 все jointly completed trajectories совпадают с frozen margin 40 по sender/receiver IDs; margin 0 часто меняет trajectory. На наблюдавшейся выборке margin 10 достаточен, но универсальная достаточность не доказана. Frozen benchmark margin 40 сохраняется как консервативный режим.

Визуализация: `results/stage7/figures/rrc_precision_margin_outcomes.svg`.

### 8.2. Decimal vs normalized FP64 boundary diagnostic

RRC использует высокоточную Decimal interval arithmetic. Offline diagnostic показывает, что последовательная FP64 cumulative partition может давать нулевую ширину крайне маловероятным положительным токенам; Decimal при 349 significant digits на исследованных probes нулевых положительных интервалов не создаёт.

Это сравнение **нормализованных границ**, а не полноценная FP64 реализация RRC на абсолютном диапазоне `2^1024`.

### 8.3. Qwen nontermination

Для проблемного prompt `s7p0082` targeted replay воспроизводит исходный Qwen cutoff: 2048 tokens, 0 termination candidates, final `log2(width)=576.3161`. Numerical residual между фактическим сужением Decimal-интервала и суммой selected surprisal остаётся порядка `1e-13` bit, что не поддерживает гипотезу о Decimal rounding как причине медленного сужения именно этой trajectory.

После шага 512 распределение резко концентрируется: в шагах 513–2048 выбранный токен всегда совпадает с max-probability token; суммарное сужение за эти 1536 токенов составляет лишь около 0.835 bit. В поздних 512-token windows наблюдается lag-51 repetition. Это сильная диагностическая ассоциация с model-distribution collapse/repetition, но не доказательство универсальной первопричины RRC nontermination.

Для сопоставленного Llama replay embedding завершился за 223 tokens. Визуализация обеих interval trajectories: `results/stage7/figures/rrc_interval_width_diagnostic.svg`.

## 9. Tokenization и text-channel reliability

Read-only audit охватывает все 1800 canonical Stage-6 runs. Sender token IDs сравниваются с сохранёнными receiver IDs после нормативного `token IDs → text → retokenization → IDs` канала.

Итог:

- token-exact: 1481 / 1800 = 82.28%;
- token mismatch: 319 / 1800 = 17.72%;
- decode outcomes: 1482 exact, 221 soft, 97 hard;
- все 1481 token-exact runs имеют exact secret;
- среди 319 mismatches: 1 exact secret, 221 soft failures, 97 hard failures;
- все 97 hard failures относятся к decode phase и совпадают с token mismatch.

Таким образом, token mismatch очень сильно ассоциирован с failure extraction, но причинность не утверждается без sender-token direct decode replay. Единственный exact-secret run при несовпавших token IDs также сохраняется как наблюдаемый факт.

Визуализация: `results/stage7/figures/tokenization_decode_cross_tab.svg`.

## 10. Связь Stage 6 distribution distortion и Stage 7 detectability

Exploratory Spearman correlations по 15 operating points каждой LM показывают сильную положительную связь RoBERTa ROC-AUC с медианными Stage-6 distribution metrics:

| Stage-6 metric | Llama rho | Qwen rho |
|---|---:|---:|
| KL(stego||ref), median | 0.8786 | 0.8714 |
| TVD, median | 0.8929 | 0.8571 |
| raw-LM PPL, median | −0.0143 | 0.5286 |
| bits/token, median | −0.2393 | 0.1036 |

Это описательная связь, не причинный вывод: operating points зависимы внутри методов, multiplicity correction не выполнялась, а Stage-6 агрегаты и Stage-7 detector sample имеют разные условия включения failures.

## 11. Основные ограничения

1. ROC-AUC около 0.5 означает только неуспех конкретного detector family в конкретном protocol, а не доказательство perfect security.
2. Основной RoBERTa truncate-right ограничен 512 tokens; в test 33/3600 texts превышают лимит, особенно RRC/Qwen.
3. Train/validation содержит один воспроизводимый Qwen RRC embedding cutoff, поэтому RRC training sample условен на завершившихся embeddings.
4. Bootstrap CI отражает вариацию 24 test articles при фиксированном обученном detector; training-seed uncertainty хранится отдельно.
5. Pointwise intervals не скорректированы на множественные сравнения.
6. Length-only QC выявил реальный confound для части методов; этот фактор нельзя игнорировать при интерпретации steganalysis.
7. Tokenization study показывает ассоциации по frozen artifacts, а не controlled causal replay.
8. RRC numerical diagnostic targeted и не оценивает частоту проблем на генеральной совокупности prompts.

## 12. Итог Stage 7

Stage 7 выполняет все экспериментальные требования нормативного протокола:

- сформирован независимый paired cover/stego detector dataset;
- обучены и зафиксированы основной RoBERTa и TF-IDF baseline;
- external Stage-6 test открыт только после pre-test lock;
- рассчитаны 30 primary pointwise ROC-AUC с article-cluster CI и дополнительные classification metrics;
- сохранены prediction scores и checkpoint hashes;
- выполнены length-only и shuffled-label quality controls;
- выполнена unmatched-length RRC диагностика;
- исследованы AC precision, RRC precision margin и Decimal/FP64 boundary effects;
- выполнен read-only tokenization/text-channel audit всех 1800 Stage-6 runs;
- построены ROC curves, confusion matrices, training curves и диагностические figures;
- Stage-6 canonical artifacts не изменены;
- Pareto/multicriteria analysis намеренно оставлен Stage 8.

Наиболее общий эмпирический вывод этапа: обнаружимость существенно зависит от метода и operating point. Сильное distribution distortion у Bins/Huffman и части DAIRstega сопровождается высокой обнаружимостью, тогда как ADG, Discop, RRC и наиболее широкий AC point во многих случаях находятся около ROC-AUC 0.5. Одновременно Stage 7 показывает, что практическая надёжность канала определяется не только теоретическим распределением метода: tokenization, finite precision, termination behavior и length policy являются самостоятельными реализационными факторами и должны сохраняться в итоговом сравнении Stage 8 как ограничения интерпретации, а не смешиваться с Pareto axes post hoc.

## 13. Карта визуальных артефактов

Основные figure для отчёта и презентации:

1. `roberta_training_llama-3.2-3b.svg` — training loss + validation ROC-AUC по трём seeds;
2. `roberta_training_qwen3-4b-base.svg` — то же для Qwen;
3. `roberta_e4_vs_e8_validation.svg` — validation-only ablation E4 vs E8;
4. `roc_auc_llama-3.2-3b.svg`, `roc_auc_qwen3-4b-base.svg` — 15 operating points с 95% CI;
5. `roc_curve_llama-3.2-3b.svg`, `roc_curve_qwen3-4b-base.svg` — pooled ROC curves;
6. `confusion_matrix_roberta_*.svg` — pooled confusion matrices;
7. `quality_controls_pooled.svg` — primary/baseline/length-only/shuffled comparison;
8. `tokenization_decode_cross_tab.svg` — token roundtrip × decode outcome;
9. `ac_precision_kl.svg`, `ac_precision_tvd.svg` — AC precision diagnostics;
10. `rrc_precision_margin_outcomes.svg` — RRC margin outcomes;
11. `rrc_interval_width_diagnostic.svg` — Llama termination vs Qwen late-width plateau.

`results/stage7/analysis/stage7_visualization_manifest.json` фиксирует SHA-256 всех новых figures и их frozen inputs.
