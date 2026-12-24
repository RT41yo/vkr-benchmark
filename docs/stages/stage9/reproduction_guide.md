# Руководство по воспроизведению бенчмарка v1.0

## 1. Область и уровни

Выполнять команды в Bash из корня репозитория. Релизный тег `v1.0` фиксирует код и переносимые результаты после приемки; подтвержденный replay использовал исходный код коммита `a366447` (последующие изменения Stage 9 - документация, окружение и вспомогательные сценарии). Для точного повторения использовать ту же платформу и версии из `environment/stage9_final/`. Не заменять исторические конфигурации.

## 2. Чистое окружение

```bash
export VKR_SOURCE=/absolute/path/to/original/vkr-benchmark
export VKR_CLEAN=/absolute/path/to/new/vkr-benchmark-clean
mkdir "$VKR_CLEAN"
git -C "$VKR_SOURCE" archive v1.0 | tar -xf - -C "$VKR_CLEAN"
cd "$VKR_CLEAN"
python3.12 --version # ожидается 3.12.14
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install pip==26.2.1
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r environment/stage9_final/requirements_final.txt
python -m pip install --no-deps .
export PYTHONPATH=src
python -m pip check
pytest -q
```

Ожидается 654 теста. Проверить `torch.__version__`, `torch.version.cuda`, `torch.cuda.is_available()`, `torch.cuda.is_bf16_supported()` и `torch.backends.cudnn.version()` (2.7.1+cu128, 12.8, True, True, 90701). Сравнить `pip freeze --all` с зафиксированными внешними зависимостями, исключив сам локальный проект. Исторический pytest 9.1.1 установлен по точному списку, а не через `[dev]`. Сборочные зависимости и wheel-хеши отдельно не закреплены.

## 3. Модели и данные

Получить разрешенные локальные файлы моделей заявленных ревизий из `configs/models/*.local.json`; Llama требует соблюдения условий доступа/лицензии. Можно использовать ссылки на проверенные локальные файлы:

```bash
mkdir -p models
for m in llama-3.2-3b qwen3-4b-base; do
  ln -s "$(realpath "$VKR_SOURCE/models/$m")" "models/$m"
done
python - <<'PY'
import json, hashlib
from pathlib import Path
m=json.loads(Path('environment/stage9_final/model_assets_manifest.json').read_text())
n=0
for model in m['generative_models']:
    for name, a in model['assets'].items():
        p=Path(model['local_path'])/name
        assert p.stat().st_size==a['size_bytes'], p
        with p.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==a['sha256'], p
        n+=1
assert n==18
print('LLM assets: 18/18 verified')
PY
python scripts/prepare_stage3_cnndm_contexts.py
python scripts/prepare_stage6_main_prompts.py
printf '%s\n' '3ef913dcf1cbffe2efdbf8aac2348aef245682235dab76ee4e4d1afc19c3c098  data/stage6/main_prompts.jsonl' | sha256sum -c
cmp "$VKR_SOURCE/results/stage3/paper_reproduction/cnndm_context_manifest.json" results/stage3/paper_reproduction/cnndm_context_manifest.json
cmp "$VKR_SOURCE/results/stage5/stage6_prompt_manifest.json" results/stage5/stage6_prompt_manifest.json
```

Ожидаются 80 контекстов и 24 промпта. Возможен сетевой доступ к закрепленному CNN/DailyMail (ревизия `3adf6249f0cc8409a97a4d38471529ef5f7dc496`). RoBERTa `FacebookAI/roberta-base` - ревизия `e2da8e2f811d1448a5b465c236feacd80ffbac7b`, семь исторических хешей в локальном `results/stage7/checkpoints/roberta_base_snapshot.json`, копия в итоговом манифесте моделей. Для повторной локальной проверки использовать `scripts/prepare_stage7_roberta_base.py --revision <revision> --snapshot <local_snapshot>` в исходном репозитории с историческим манифестом.

## 4. Контрольные эксперименты

Из чистой копии, после проверки окружения, создать новый корень результатов; повторять только в новом каталоге. Время - ориентировочно 29 минут суммарно по измеренным запускам на контрольной платформе, без накладных расходов.

```bash
(
set -e
root=results/stage9/replay/clean_env
test ! -e "$root"
mkdir -p "$root"
while read -r sweep method point rep id; do
  python -u scripts/run_stage5_sweep.py "configs/experiments/stage6_main_${sweep}.json" \
    --method "$method" --method-point "$point" --generation-point main \
    --prompt-id s6p0001 --replicate "$rep" --results-root "$root" --skip-summary-parquet
  test -f "$root/runs/$id/result.json"
done <<'CASES'
streaming_llama bins b1 r01 869cc2c136042b9e
streaming_llama huffman e4 r01 327f58e0ac2bb26e
streaming_llama arithmetic_coding p32-k50000 r01 23c184239176c761
streaming_llama adg default r01 0c72bd9eea6b6d05
streaming_llama discop default r01 9da9c6edc6106b3b
streaming_llama dairstega a16-b075-k100 r01 07824df336aebe74
rrc_llama rrc payload1024-margin40 r01 ad9dfefce41dead6
streaming_qwen arithmetic_coding p32-k50000 r01 174b2e8af78cc0f8
rrc_qwen rrc payload1024-margin40 r01 2f03242cb8d0150d
streaming_qwen bins b6 r01 70478d780e951f44
streaming_llama huffman e2 r02 b21f4bcef3f3e340
CASES
)
```

Ожидается 10 ok и 1 error; последняя ошибка штатно регистрируется runner. До запуска сохранить SHA-256 исходных 53 файлов по [протоколу](reproducibility_protocol.md). Для сравнения необходим оригинальный архив 11 запусков. Из исходного репозитория (активировать его `.venv`):

```bash
cd "$VKR_SOURCE"
source .venv/bin/activate
export PYTHONPATH=src
python scripts/compare_stage9_replays.py --original-runs "$VKR_SOURCE/results/runs" \
  --replay-runs "$VKR_CLEAN/results/stage9/replay/clean_env/runs" \
  --output-dir "$HOME/stage9-comparison-new"
sha256sum -c "$HOME/stage9-original-runs.sha256"
```

Каталог отчета должен быть новым (не перезаписывать frozen отчеты). Ожидается 11 exact, включая две исторические ошибки. Допуски и классификация - в протоколе; нельзя менять после просмотра результатов.

## 5. Аналитическая проверка

В исходном окружении с полной локальной доказательной базой (см. раздел 6):

```bash
python scripts/audit_stage7_stage6_sources.py --dry-run
python scripts/audit_stage8_inputs.py --require-predictions
python scripts/build_stage8_dataset.py --verify
python scripts/analyze_stage8_tradeoffs.py --verify
python scripts/analyze_stage8_pareto.py --verify
python scripts/analyze_stage8_cross_model.py --verify
python scripts/build_stage8_rq_evidence.py --verify
python scripts/build_stage8_presentation_figures.py --verify
python scripts/finalize_stage9_manifest.py --verify
```

Ожидаются 96 входных хешей, 6/6 аналитических блоков и 109 исторических хешей Stage 8. Без сырых предсказаний строгий аудит не считается пройденным. Повторного обучения/инференса детекторов эта процедура не выполняет. Научные результаты и ограничения - в отчетах Stage 7–8.

## 6. Локальная доказательная база

Git-архив не заменяет архив локальных данных. Сохранить исходные `results/` (включая 1800 каталогов, summary.parquet, Stage 7 predictions/raw, checkpoints и диагностику), `data/` (включая локальные контексты/тексты), `models/detectors/`, фактические веса обеих LLM и закрепленный snapshot RoBERTa, сырые результаты replay в чистой копии, журнал replay и исходные SHA-256. Сохранять на отдельном носителе с проверкой читаемости и контрольных сумм. При передаче соблюдать лицензии и ограничения распространения текстов, весов и данных. Символические ссылки сами по себе не сохраняют веса; сохранять их цели отдельно. Не публиковать секреты доступа, кеши учетных данных или весь домашний каталог.

## 7. Презентация и ограничения

`typst compile --root . docs/stages/stage9/stage_9.typ /tmp/stage_9.pdf` (проверенная локальная версия Typst 0.15.1; шрифт New Computer Modern или DejaVu Serif). Релизный манифест создается при локальной приемке, проверяет зафиксированные файлы и исторические 109 хешей, не является архивом сырых данных. Подтверждена проверка на одном хосте, не переносимость на другие GPU; результаты replay относятся только к заранее выбранному набору.
