// ============================================================
// Этап 9 ВКР: итоговая воспроизводимость
// Компиляция из корня: typst compile --root . docs/stages/stage9/stage_9.typ /tmp/stage_9.pdf
// ============================================================
#set page(paper: "presentation-16-9", margin: (x: 34pt, y: 28pt))
#set text(font: ("New Computer Modern", "DejaVu Serif"), size: 12pt, lang: "ru")
#set heading(numbering: none)
#set par(leading: 0.62em)

#let accent = rgb("#1f5fbf")
#let soft = rgb("#eef4ff")
#let muted = rgb("#5b6472")
#let good = rgb("#0f7b55")
#let warn = rgb("#b45309")
#let slidecounter = counter("slide")
#let slide-title(body) = {
  slidecounter.step()
  text(size: 17pt, weight: "bold", fill: accent)[#context slidecounter.display(). #body]
  v(5pt)
  line(length: 100%, stroke: 0.6pt + accent)
  v(9pt)
}
#let note(body) = block(width: 100%, fill: soft, stroke: 0.5pt + accent, radius: 4pt, inset: 8pt)[#body]
#let card(title, body) = block(width: 100%, fill: luma(248), stroke: 0.4pt + luma(215), radius: 5pt, inset: 8pt)[
  #text(size: 12pt, weight: "bold", fill: accent)[#title]
  #v(3pt)
  #body
]
#let small(body) = text(size: 10.5pt)[#body]
#let source(body) = text(size: 8.5pt, fill: muted)[#body]
#let big(body) = text(size: 23pt, weight: "bold", fill: accent)[#body]
#let fig(path, h: 220pt) = align(center)[#image(path, height: h)]

#v(1fr)
#align(center)[
  #text(size: 23pt, weight: "bold", fill: accent)[Этап 9 ВКР] \
  #v(6pt)
  #text(size: 18pt, weight: "bold")[Итоговая проверка воспроизводимости] \
  #v(12pt)
  #text(size: 13pt)[Генеративная лингвистическая стеганография: \
  подготовка исследовательского бенчмарка v1.0]
  #v(16pt)
  #text(size: 12pt)[7 методов · 2 модели · 11 контрольных запусков]
  #v(20pt)
  #text(size: 10.5pt, fill: muted)[Р.В. Тетеревлев · декабрь 2026 г.]
]
#v(1fr)
#pagebreak()
#slide-title[Цель и границы этапа]
#grid(columns: (1fr, 1fr), gutter: 12pt,
  card("Проверяем")[Восстановление окружения, повторение контрольных запусков, повторное получение аналитических результатов],
  card("Не повторяем")[Все 1800 генераций, обучение и инференс стегодетекторов. Не меняем исторические результаты и критерии],
)
#v(9pt)
#note[Контрольный набор определяется до повторных запусков. Воспроизводимость ошибки не равна успешному декодированию]
#pagebreak()
#slide-title[Исходная доказательная база]
#grid(columns: (1fr,1fr), gutter: 12pt,
  card("Основной эксперимент")[#big[1800] запусков \
    30 рабочих точек (15 на модель) \
    1482 точных, 221 мягкая и 97 жестких ошибок],
  card("Аудит до replay")[1800/1800 каталогов \
    96 входных хешей Stage 8 \
    109 хешей итогового манифеста \
    53 файла контрольного набора],
)
#v(8pt)
#note[SHA-256 фиксирует целостность файлов, но сам по себе не доказывает воспроизводимость вычислений]
#pagebreak()
#slide-title[Восстановление программного окружения]
#table(columns: (1fr,1fr), inset: 5pt, stroke: 0.35pt + luma(205),
  [*Компонент*], [*Проверенное значение*],
  [Python / PyTorch], [3.12.14 / 2.7.1+cu128],
  [Transformers / Tokenizers], [4.52.4 / 0.21.1],
  [GPU / CUDA PyTorch], [RTX 5070 Ti / 12.8],
  [Внешние зависимости], [Идентичны исходному окружению],
  [Регрессионные тесты], [654/654 в новой .venv],
)
#v(8pt)
#note[Новая копия исходного кода и новая .venv на прежнем физическом оборудовании; локальные веса используются без копирования]
#pagebreak()
#slide-title[Фиксация моделей и восстановление данных]
#grid(columns: (1fr,1fr), gutter: 12pt,
  card("Модели")[#big[18/18] файлов Llama и Qwen проверены по новой контрольной точке. \
    7/7 файлов RoBERTa - по историческим хешам],
  card("Промпты")[#big[24/24] промпта Stage 6 восстановлены из 80 контекстов CNN/DailyMail. \
    SHA-256 и два манифеста совпали],
)
#v(8pt)
#note[Хеши LLM фиксируют состояние Stage 9, но не доказывают идентичность весов Stage 6]
#pagebreak()
#slide-title[Контрольный набор]
#table(columns: (1.2fr, 1.5fr, 1.1fr), inset: 5pt, stroke: 0.35pt + luma(205),
  [*Модель*], [*Методы / точки*], [*Исторический исход*],
  [Llama], [7 методов, по одной точке], [7 точных],
  [Qwen], [AC и RRC], [2 точных],
  [Qwen], [Bins b6], [Мягкая ошибка],
  [Llama], [Huffman e2], [Жесткая ошибка],
)
#v(8pt)
#note[Все запуски: s6p0001, r01, кроме Huffman e2 (r02). Охвачены оба режима остановки; набор диагностический]
#pagebreak()
#slide-title[Критерии воспроизведения]
#grid(columns: (1fr,1fr), gutter: 12pt,
  card("Точное совпадение")[Конфигурации, токены, текст, число битов и токенов, BPT, BER, исход и диагностика ошибки],
  card("Численный допуск")[Для сопоставимых конечных метрик: $|x_"new" - x_"ref"| <= max(10^(-8), 10^(-6) |x_"ref"|)$. Дополнительные пороги Discop и RRC],
)
#v(8pt)
#note[Временные отклонения - диагностические. Классификация exact не означает побайтовое совпадение всех файлов]
#pagebreak()
#slide-title[Результат контрольного воспроизведения]
#grid(columns: (1fr,1fr), gutter: 12pt,
  card("Классификация")[#big[11/11 exact] \
    0 нарушений критериев. \
    53/53 исходных файла неизменны],
  card("Исторические исходы")[9 точных декодирований. \
    Bins Qwen: BER = 0,0032552083. \
    Huffman Llama: MethodError],
)
#v(8pt)
#note[Все сравниваемые невременные характеристики совпали точно. Повторение двух ошибок - положительный результат проверки воспроизводимости]
#source[results/stage9/replay_summary.json; replay_report.md]
#pagebreak()
#slide-title[Аналитическая воспроизводимость]
#grid(columns: (1fr,1fr), gutter: 12pt,
  card("6/6 verified")[Датасет v2.0; корреляции и компромиссы; Парето-фронты; межмодельная устойчивость; RQ1–RQ4; визуализации],
  card("Контроль входов")[96/96 входных хешей. \
    Raw prediction audit: verified. \
    109/109 итоговых хешей],
)
#v(8pt)
#note[Проверки проведены в исходном окружении на замороженных входах. Нового обучения и инференса детекторов не было]
#pagebreak()
#slide-title[Границы подтверждённого результата]
#grid(columns: (1fr,1fr), gutter: 12pt,
  card("Подтверждено")[Восстановимость окружения на том же хосте; точный replay 11 запусков; аналитическая обработка исходных данных],
  card("Не утверждаем")[Повторяемость всех 1800 запусков, переносимость на другие GPU, побайтовую идентичность всех файлов, повторное обучение детекторов],
)
#v(8pt)
#note[Научные выводы Stage 8 не изменены; Stage 9 укрепляет доказательную базу, а не расширяет экспериментальный дизайн]
#pagebreak()
#slide-title[Итоговый комплект бенчмарка v1.0]
#grid(columns: (1fr,1fr), gutter: 12pt,
  card("Переносимая часть")[Код, конфигурации, тесты, спецификация, отчеты, руководство, манифесты и аналитические результаты],
  card("Локальная часть")[Сырые эксперименты, детекторные данные и веса, контрольные replay. Отдельная резервная копия],
)
#v(8pt)
#note[Финальная приемка: тесты, SHA-256, проверка презентации, фиксация Git-тегом v1.0 после merge]
