// ============================================================
// Этап 7 ВКР: эмпирический стегоанализ и особенности реализации
// ============================================================

#set page(paper: "presentation-16-9", margin: (x: 34pt, y: 28pt))
#set text(font: "New Computer Modern", size: 12pt, lang: "ru")
#set heading(numbering: none)

#let accent = rgb("#1f5fbf")
#let soft = rgb("#eef4ff")
#let dark = rgb("#1f2937")
#let muted = rgb("#5b6472")
#let good = rgb("#0f7b55")
#let warn = rgb("#b45309")
#let bad = rgb("#b42318")

#let slidecounter = counter("slide")

#let slide-title(body) = {
  slidecounter.step()
  text(size: 17pt, weight: "bold", fill: accent)[
    #context slidecounter.display(). #body
  ]
  v(5pt)
  line(length: 100%, stroke: 0.6pt + accent)
  v(9pt)
}

#let note(body) = block(
  width: 100%, fill: soft,
  stroke: (paint: accent, thickness: 0.5pt),
  radius: 4pt, inset: 8pt,
)[#body]

#let card(title, body) = block(
  fill: luma(248),
  stroke: (paint: luma(215), thickness: 0.4pt),
  radius: 5pt, inset: 8pt, width: 100%,
)[
  #text(size: 12pt, weight: "bold", fill: accent)[#title]
  #v(3pt)
  #text(size: 10.6pt)[#body]
]

#let goodbox(body) = block(
  fill: rgb("#e8f8f1"), stroke: (paint: good, thickness: 0.4pt),
  radius: 4pt, inset: 8pt, width: 100%,
)[#body]

#let warnbox(body) = block(
  fill: rgb("#fff6e8"), stroke: (paint: warn, thickness: 0.4pt),
  radius: 4pt, inset: 8pt, width: 100%,
)[#body]

#let small(body) = text(size: 10pt)[#body]
#let tiny(body) = text(size: 8.8pt, fill: muted)[#body]

#let fig(path, h: 210pt) = align(center)[
  #image(path, height: h)
]

// ===================================
// Титульный слайд
// ===================================
#v(1fr)
#align(center)[
  #text(size: 23pt, weight: "bold", fill: accent)[Этап 7 ВКР] \
  #v(5pt)
  #text(size: 16pt, weight: "bold")[Эмпирический стегоанализ и особенности реализации]
  #v(14pt)
  #text(size: 12pt)[RoBERTa + TF-IDF · 15 рабочих точек · 2 языковые модели]
  #v(22pt)
  #text(size: 10.5pt, fill: muted)[Р.В. Тетеревлев · #datetime.today().display("[day].[month].[year]")]
]
#v(1fr)
#pagebreak()


// ===================================
// 1
// ===================================
#slide-title[Экспериментальный дизайн и изоляция test]

#grid(columns: (1.03fr, 0.97fr), gutter: 12pt,
  card("Что проверяем")[
    Stage 7 отвечает на два вопроса:

    #v(4pt)
    *1. Обнаружимость.* Можно ли по одному только транспортируемому тексту отличить stegotext от обычной генерации той же LM?

    #v(5pt)
    *2. Реализационные факторы.* Насколько на распределение и надежность влияют precision, tokenization, text-channel roundtrip, политика длины и численная арифметика RRC?

    #v(7pt)
    Детектор — *passive, text-only, prompt-unaware*: без prompt, token IDs, method ID, secret/key, KL/PPL/BER и статуса декодирования.
  ],

  card("Данные и split")[
    *External test = frozen Stage 6*:

    #v(2pt)
    1800 stegotexts + matched ordinary covers. \
    Все 97 hard failures сохранены в test.

    #v(5pt)
    *Train:* 2880 пар. \
    *Validation:* 959 пар. \
    *External test:* 1800 пар. \
    *Всего:* 5639 matched pairs / 11278 texts.

    #v(5pt)
    Разделение выполнено по article groups; test не использовался ни для обучения, ни для выбора seed/epoch/threshold.
  ],
)

#v(8pt)
#grid(columns: (1fr, 1fr, 1fr), gutter: 8pt,
  goodbox[#align(center)[#text(size: 18pt, weight: "bold", fill: good)[15] #small[ рабочих точек]]],
  goodbox[#align(center)[#text(size: 18pt, weight: "bold", fill: good)[2] #small[ языковые модели]]],
  goodbox[#align(center)[#text(size: 18pt, weight: "bold", fill: good)[24] #small[ test article groups]]],
)

#v(7pt)
#note[
  #small[*Pre-test lock:* frozen checkpoint и все правила финальной оценки были зафиксированы до открытия external Stage-6 test.]
]
#pagebreak()


// ===================================
// 2
// ===================================
#slide-title[Обучение основного RoBERTa-детектора]

#grid(columns: (1fr, 1fr), gutter: 10pt,
  [
    #fig("../../../results/stage7/figures/roberta_training_llama-3.2-3b.svg", h: 225pt)
    #align(center)[#tiny[Llama-3.2-3B: mean batch loss и validation ROC-AUC по seeds 711/712/713]]
  ],
  [
    #fig("../../../results/stage7/figures/roberta_training_qwen3-4b-base.svg", h: 225pt)
    #align(center)[#tiny[Qwen3-4B-Base: mean batch loss и validation ROC-AUC по seeds 711/712/713]]
  ],
)

#v(5pt)
#grid(columns: (1.1fr, 0.9fr), gutter: 10pt,
  note[
    #small[
      Основной classifier: `FacebookAI/roberta-base`, max length 512, AdamW `2e-5`, effective batch 32, максимум 4 эпохи. \
      *Все 6 primary runs достигли best validation ROC-AUC на эпохе 4.*
    ]
  ],
  goodbox[
    #small[
      *Frozen checkpoint:* seed *713*, epoch *4* для обеих LM. \
      Validation ROC-AUC: *0.8032* Llama и *0.7902* Qwen.
    ]
  ],
)
#pagebreak()


// ===================================
// 3
// ===================================
#slide-title[External test: pooled обнаружимость]

#grid(columns: (0.8fr, 1.2fr), gutter: 11pt,
  card("Pooled ROC-AUC")[
    #table(
      columns: (0.38fr, 0.31fr, 0.31fr),
      stroke: 0.28pt,
      inset: 4pt,
      table.header([*LM*], [*TF-IDF*], [*RoBERTa*]),
      [Llama], [0.6984], [*0.8014*],
      [Qwen], [0.7094], [*0.7830*],
    )

    #v(8pt)
    #small[
      RoBERTa заметно сильнее char TF-IDF baseline на обеих LM.

      #v(5pt)
      95% CI рассчитаны article-cluster bootstrap: *2000* resamples по *24* test articles.

      #v(5pt)
      Balanced accuracy RoBERTa: *0.7449* Llama и *0.7250* Qwen.
    ]
  ],
  [
    #grid(columns: (1fr, 1fr), gutter: 7pt,
      [#fig("../../../results/stage7/figures/roc_curve_llama-3.2-3b.svg", h: 205pt)],
      [#fig("../../../results/stage7/figures/roc_curve_qwen3-4b-base.svg", h: 205pt)],
    )
    #align(center)[#tiny[Pooled ROC curves; threshold для confusion matrix выбран только по validation.]]
  ],
)

#v(7pt)
#note[
  #small[*Интерпретация:* detector signal существует на обеих LM, но pooled AUC — агрегат. Основной научный результат Stage 7 — pointwise оценка всех 15 рабочих точек.]
]
#pagebreak()


// ===================================
// 4
// ===================================
#slide-title[Confusion matrices при frozen validation threshold]

#grid(columns: (1fr, 1fr), gutter: 12pt,
  [
    #fig("../../../results/stage7/figures/confusion_matrix_roberta_llama-3.2-3b.svg", h: 225pt)
    #align(center)[#tiny[Llama-3.2-3B · balanced accuracy = 0.7449]]
  ],
  [
    #fig("../../../results/stage7/figures/confusion_matrix_roberta_qwen3-4b-base.svg", h: 225pt)
    #align(center)[#tiny[Qwen3-4B-Base · balanced accuracy = 0.7250]]
  ],
)

#v(6pt)
#note[
  #small[Матрицы используют *единственный threshold на LM*, выбранный по pooled validation balanced accuracy до открытия test. Threshold не подбирался отдельно для методов или рабочих точек.]
]

#v(6pt)
#tiny[ROC-AUC остается основной threshold-free метрикой обнаружимости; confusion matrix показывает практическое поведение уже при одном заранее зафиксированном пороге.]
#pagebreak()


// ===================================
// 5
// ===================================
#slide-title[Обнаружимость зависит от метода и рабочей точки]

#grid(columns: (1fr, 1fr), gutter: 9pt,
  [
    #fig("../../../results/stage7/analysis/roc_auc_llama-3.2-3b.svg", h: 235pt)
    #align(center)[#tiny[Llama-3.2-3B: RoBERTa ROC-AUC и 95% CI]]
  ],
  [
    #fig("../../../results/stage7/analysis/roc_auc_qwen3-4b-base.svg", h: 235pt)
    #align(center)[#tiny[Qwen3-4B-Base: RoBERTa ROC-AUC и 95% CI]]
  ],
)

#v(4pt)
#grid(columns: (1fr, 1fr), gutter: 10pt,
  warnbox[
    #small[
      *Высокая обнаружимость:* Bins, большая часть Huffman и часть DAIRstega — ROC-AUC часто > 0.9.
    ]
  ],
  goodbox[
    #small[
      *Около случайного уровня:* ADG, Discop, RRC и AC `p32-k50000` во многих случаях находятся около ROC-AUC 0.5.
    ]
  ],
)

#v(5pt)
#tiny[ROC-AUC около 0.5 означает неуспех данного detector family в данном protocol, а не доказательство perfect security. Значения < 0.5 не инвертируются post hoc.]
#pagebreak()


// ===================================
// 6
// ===================================
#slide-title[Quality controls: что именно детектор использует]

#grid(columns: (1.15fr, 0.85fr), gutter: 11pt,
  [
    #fig("../../../results/stage7/figures/quality_controls_pooled.svg", h: 235pt)
  ],
  card("Два контрольных эксперимента")[
    *Length-only classifier* получает только:
    character count, word count и RoBERTa token count.

    #v(4pt)
    ROC-AUC: *0.6295* Llama, *0.6163* Qwen. \
    Значит, длина несет часть диагностического сигнала, но не объясняет основной RoBERTa result.

    #v(7pt)
    *Shuffled-label TF-IDF:* train labels заранее перемешаны, тексты не меняются.

    #v(4pt)
    Test ROC-AUC: *0.4765* Llama, *0.5151* Qwen. \
    После разрушения связи text ↔ label устойчивый положительный signal исчезает.
  ],
)

#v(6pt)
#note[
  #small[Для отдельных Bins-точек длина сама по себе очень информативна; для RRC length-only ROC-AUC остается около 0.45–0.47. Поэтому length confound нужно учитывать *по рабочим точкам*, а не только pooled.]
]
#pagebreak()


// ===================================
// 7
// ===================================
#slide-title[Tokenization и надежность текстового канала]

#grid(columns: (1.05fr, 0.95fr), gutter: 12pt,
  [
    #fig("../../../results/stage7/figures/tokenization_decode_cross_tab.svg", h: 235pt)
  ],
  card("Read-only audit всех 1800 Stage-6 runs")[
    *1481 / 1800* — token sequence сохранилась точно. \
    *319 / 1800* — token mismatch после
    `token IDs → text → retokenization → IDs`.

    #v(6pt)
    Decode outcome:

    *1482* exact secret \
    *221* soft failure \
    *97* hard failure

    #v(6pt)
    Все *1481 token-exact* runs восстановили secret точно.

    Среди *319 mismatches*:
    *1 exact*, *221 soft*, *97 hard*.
  ],
)

#v(6pt)
#warnbox[
  #small[*Вывод:* token mismatch очень сильно ассоциирован с ошибками извлечения. Это наблюдаемая связь; причинность без отдельного controlled direct-token replay не утверждается.]
]
#pagebreak()


// ===================================
// 8
// ===================================
#slide-title[Вычислительная точность: Arithmetic Coding и RRC]

#grid(columns: (1fr, 1fr), gutter: 10pt,
  card("Arithmetic Coding: precision 16 / 32 / 48")[
    #grid(columns: (1fr, 1fr), gutter: 3pt,
      [#fig("../../../results/stage7/analysis/ac_precision_kl.svg", h: 112pt)],
      [#fig("../../../results/stage7/analysis/ac_precision_tvd.svg", h: 112pt)],
    )

    #small[
      При `top_k = 2048` precision 16 дает устойчиво большее искажение, чем precision 32. \
      Для p48−p32 exploratory intervals включают 0: улучшение p48 над p32 не установлено.
    ]
  ],

  card("RRC: precision_margin 0 / 10 / 20 / 40 / 60")[
    #fig("../../../results/stage7/figures/rrc_precision_margin_outcomes.svg", h: 180pt)

    #small[
      160 planned runs: 152 completed, 123 exact, 29 soft failures, 5 nonterminations, 3 precision failures. \
      *Все 3 precision failures — только margin 0.*
    ]
  ],
)

#v(5pt)
#note[
  #small[На наблюдаемой выборке margin 10 уже совпадает с frozen margin 40 по jointly completed trajectories, но универсальная достаточность не доказана. В benchmark остается консервативный `precision_margin = 40`.]
]
#pagebreak()


// ===================================
// 9
// ===================================
#slide-title[RRC: Decimal, FP64 и Qwen nontermination]

#grid(columns: (1.15fr, 0.85fr), gutter: 11pt,
  [
    #fig("../../../results/stage7/figures/rrc_interval_width_diagnostic.svg", h: 240pt)
  ],
  card("Что показала targeted диагностика")[
    *Decimal* используется для высокоточной интервальной арифметики RRC. В normalized FP64 cumulative partition крайне малые положительные вероятности могут получить zero-width interval; при Decimal precision 349 на исследованных probes таких потерь нет.

    #v(6pt)
    Проблемный Qwen prompt `s7p0082` воспроизводимо не завершает embedding за 2048 токенов.

    #v(5pt)
    После шага 512 распределение практически схлопывается на max-probability token; за следующие 1536 токенов интервал сужается всего примерно на *0.835 bit*.

    #v(5pt)
    Numerical residual порядка `1e-13` bit не поддерживает гипотезу, что именно Decimal rounding вызывает этот cutoff.
  ],
)

#v(5pt)
#tiny[Это targeted diagnostic одной trajectory: он объясняет наблюдаемый случай, но не оценивает частоту такой проблемы на генеральной совокупности prompts.]
#pagebreak()


// ===================================
// 10
// ===================================
#slide-title[Итоги этапа 7]

#grid(columns: (1fr, 1fr), gutter: 11pt,
  card("Главные эмпирические выводы")[
    1. Обнаружимость существенно зависит от *метода и operating point*.

    #v(4pt)
    2. Высокое distribution distortion у Bins/Huffman и части DAIRstega сопровождается высокой обнаружимостью; ADG, Discop, RRC и широкий AC point часто находятся около ROC-AUC 0.5.

    #v(4pt)
    3. Length-only QC показывает реальный, но неполный confound.

    #v(4pt)
    4. Практическая надежность определяется не только теорией распределений: tokenization, precision, termination behavior и length policy являются самостоятельными факторами.
  ],

  card("Что передается в Stage 8")[
    * Frozen Stage-6 operating points. \
    * 30 pointwise RoBERTa ROC-AUC + CI. \
    * TF-IDF baseline и QC results. \
    * Tokenization/text-channel limitations. \
    * AC/RRC precision diagnostics. \
    * RRC length/nontermination diagnostics.

    #v(8pt)
    *Не выполняем на Stage 7:* Pareto selection, weighted ranking, composite score и выбор «лучшего» метода.
  ],
)

#v(8pt)
#goodbox[
  #small[
    *Stage 7 завершает ось эмпирической необнаружимости и фиксирует реализационные ограничения.* \
    Stage 8 объединит эти результаты с емкостью, искажением, надежностью и вычислительной стоимостью в итоговый многокритериальный анализ.
  ]
]
#pagebreak()
