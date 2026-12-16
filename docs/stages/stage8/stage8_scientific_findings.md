# Этап 8.5 — основные научные наблюдения

Сводка для отчёта, презентации и будущей статьи. Числа округлены из E01–E21 (`results/stage8/rq_synthesis/rq_evidence_matrix.csv`); полный контекст и ограничения в `stage8_research_questions.md` и `stage8_limitations.md`. Приоритет — научная интерпретация, не рейтинг методов.

| ID | Наблюдение | Количественное основание | RQ / evidence |
|---|---|---|---|
| F1 | Устойчивость отдельных рангов не гарантирует устойчивости многокритериального вывода | TVD ρ=0.993; BPT–TVD J=0.667; encode time ρ=0.986, BPT–encode time J=0.333 | RQ1 / E01–E04 |
| F2 | Высокая размерность снижает селективность фронта в этом наборе | Core 15/15 и 14/15; J=0.933, но 0 общих dominance edges из union=1; mean меняет Llama Core, throughput меняет Qwen Core | RQ1/RQ3 / E03,E04,E11 |
| F3 | KL/TVD связаны с наблюдаемой обнаружимостью сильнее, чем BPT | ρ(TVD,AUC)=0.893/0.857; reverse KL=0.879/0.871; BPT–AUC=-0.239/+0.104 | RQ2/RQ3 / E05,E09 |
| F4 | Near-zero distortion не эквивалентно доказанной неразличимости | Discop/RRC обе KL/TVD порядка 1e-16; Discop Llama AUC 0.3972 [0.3061;0.4960]; ADG имеет малое ненулевое искажение | RQ2 / E06 |
| F5 | Два направления KL раскрывают разные свойства | 24/30 full forward KL=+inf; AC k128→k50000 TVD падает ~273/1057 раз, но forward KL=+inf | RQ2/RQ3 / E06 |
| F6 | Ёмкость не определяет универсальный компромисс | BPT–PPL ρ=0.811/0.789; BPT–exact -0.497/-0.451; Huffman BPT–TVD -1/-1, DAIR +1/+1 (n=3) | RQ3 / E05,E10 |
| F7 | Надёжность следует измерять end-to-end через текст | 1481/1481 exact при совпавших IDs; 1/319 при несовпадении; все 97 hard failures среди mismatches | RQ4 / E12 |
| F8 | Численная точность и режим остановки — самостоятельные факторы | AC 16 vs 32: paired TVD CI положительны; RRC margin0: 3 precision failures; Qwen cutoff при всех margin; FP64 zero-width при положительном весе | RQ4 / E13–E18 |

F1–F8 — наблюдения на конкретном дизайне, не утверждения о причинности, глобальной оптимальности или идеальной безопасности. Вклад исследования состоит в едином воспроизводимом сравнении множества рабочих точек с отдельными осями искажения, эмпирической обнаружимости, качества, ёмкости, надёжности и стоимости; количественной оценке переносимости выводов; раздельном учёте реализационных диагностик.

## Рекомендуемое ядро презентации Stage 8

1. Дизайн, знаменатели, frozen dataset v2.0.
2. Trade-offs: `capacity_tvd.svg`, `capacity_ppl.svg`, `tvd_roberta_auc.svg` (Stage 8.2); raw AUC с CI и forward KL support violations.
3. Pareto: `capacity_tvd.svg`, `capacity_exact.svg`, `membership.svg` (Stage 8.3); насыщение Core и конкретная пара доминирования.
4. Межмодельная устойчивость: `metric_rank_stability.svg`, `front_overlap.svg`, `dominance_overlap.svg` (Stage 8.4).
5. Реализационные факторы: `tokenization_decode_cross_tab.svg`, `ac_precision_tvd.svg`, `rrc_precision_margin_outcomes.svg`, `rrc_interval_width_diagnostic.svg` (Stage 7; выбор графиков под объём презентации).
6. Краткие ответы на RQ1–RQ4, поддержка гипотезы и ограничения.

Это план изложения, а не новые визуализации. На 8.6 таблицы и графики должны ссылаться на эти же evidence IDs и frozen данные.
