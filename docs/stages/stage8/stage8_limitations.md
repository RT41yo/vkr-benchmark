# Этап 8.5 — ограничения и границы применимости

Ниже ограничения интерпретации, а не основания менять frozen результаты. Полный экспериментальный контекст: specification v1.0, ADR-0012/0018/0020/0022/0028, Stage 6–7 reports и Stage 8.0–8.4 contracts/reports.

| Область | Ограничение | Следствие для вывода |
|---|---|---|
| Охват методов и параметров | 7 методов, 15 заранее выбранных точек; не полный sweep и не все методы литературы | Никакой глобальной оптимальности и универсального рейтинга |
| Обобщаемость | Две base LM, английский CNN/DailyMail, 24 test article groups, конкретные prompts, общий sampling regime | Не переносить на все LM, языки, домены, температуры и adversaries |
| Повторы и зависимости | 72/48 runs на точку, общие статьи и секреты, 15 точек не независимая случайная выборка | Описательные корреляции без p-values; common-repeat sensitivity не изолирует причинность |
| Разные tokenizer и detectors | Отдельный detector для каждой LM, разные token units и revision | Не сравнивать абсолютный PPL и BPT как универсальную шкалу, не объединять raw AUC в общий рейтинг |
| RRC termination | Fixed payload 1024 bits, variable length, cap 2048; остальные fixed 256 tokens | Сохранять отдельную семантику и streaming-only sensitivity |
| Знаменатели | Numeric metrics по status=ok, reliability по всем runs, BER по успешным декодированиям, detector по текстам включая 97 hard failures | Не выдавать BPT и throughput за гарантированно доставленный payload; не удалять failures |
| KL и TVD | P_reference после общей обработки, Q_stego induced distribution; условные per-step метрики на фактических траекториях | Не отождествлять с KL распределений целых текстов/человеческого языка; +inf не сглаживать, near-zero не приравнивать к математическому равенству |
| Детектор | Pooled text-only RoBERTa и TF-IDF, seed/epoch выбраны по validation; ограничение 512 RoBERTa tokens | Оценка конкретного наблюдателя; method-specific, prompt-aware и другие детекторы не изучались |
| AUC uncertainty | 95% article-cluster bootstrap CI; не скорректированы на множественные сравнения; 24 группы | CI, включающий 0.5, не доказательство равенства; CI ниже 0.5 не доказательство безопасности; не инвертировать test AUC |
| Контроли | Length-only и shuffled labels, unmatched-length RRC | Диагностика, не causal decomposition; Llama shuffled-label CI не включает 0.5, не объявлять точным chance |
| Текстовое качество | PPL/NLL по исходной raw LM | Не заменяют человеческую оценку естественности или семантики |
| Вычислительная эффективность | Конкретное оборудование и вычислительный путь; instrumentation исключена; throughput реконструирован из сохранённых per-run float/длин | Не универсальная скорость и не goodput; прямой raw result.json audit throughput не проведён в portable snapshot |
| Pareto | Point estimates, без совместного bootstrap фронтов; частично общие источники неопределённости | Membership не доверительная оценка, не рейтинг; high overlap при насыщении не доказательство стабильности dominance |
| Text-channel | Сильная ассоциация mismatch/failure, без прямого sender-ID decode для всех проблемных runs | Не утверждать причинность каждого отказа; не моделировались правки/активные атаки на текст |
| AC/RRC precision | Validation-only исследования по 16 группам; разные семантики precision и precision_margin | Не добавлять diagnostic points к основным, не переоптимизировать benchmark |
| RRC FP64 и cutoff | Offline normalized boundary probes; targeted validation replay одного cutoff; пять margin attempts одного prompt | Не end-to-end FP64 benchmark, не оценка общей частоты nontermination; не переносить cutoff в Stage-6 denominator |
| Условность test RRC | В validation исключена одна пара подтверждённого cutoff; Stage-6 test целиком сохранён | Detectability RRC условна на завершённых embedding; не скрывать исключение |
| Воспроизводимость | Portable snapshot не содержит исходные raw run artifacts и raw predictions; пользователь подтвердил строгий audit локально на предыдущих checkpoints | 8.5 использует committed summaries; полный raw audit и clean-environment reproduction — отдельно, Stage 9 |

## Что не утверждается

Не утверждается, что AUC≈0.5 доказывает perfect security, что все точки Core равноценны, что корреляция устанавливает причинность, что один метод выигрывает при любых критериях, что получены статистически значимые различия между всеми парами точек, или что научная новизна доказана относительно всей литературы. Weighted ranking/composite score не выполнялись. Совместное изменение LM, tokenizer и detector не позволяет изолировать эффект весов LM. Анализ не меняет параметры методов, frozen predictions, denominators или определения метрик. Финальный freeze и отдельный контроль воспроизводимости ещё предстоят.
