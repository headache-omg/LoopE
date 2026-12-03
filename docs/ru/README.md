# LoopE

[English](../../README.md) · [日本語](../ja/README.md) · [繁體中文](../zh-Hant/README.md) · [Français](../fr/README.md) · [Español](../es/README.md) · Русский

**LoopE (Loop Elevation)** — это архитектура ИИ-вывода и графовой памяти на чистом Rust, основанная на условных итерациях (Attention-Drip) и внешних базах данных `.loope`. Без Self-Attention и полного перебора Top-K она разделяет вывод и обучение, обеспечивая **малое потребление памяти, низкое энергопотребление и высокую скорость работы**.

### Ключевая архитектура

- **Размерность `D` как стандарт производительности**: все подключённые базы используют единую настраиваемую размерность неквантованных векторов `f32` `D` (по умолчанию `256D`, любое положительное целое), без конкатенации размерностей по числу источников.
- **Подключение нескольких баз `.loope` (основная память + дополнительный оверлей)**:
  - **Основная БД (`PreLearning`)**: предкомпилированные бинарные файлы `LOOPEB03` только для чтения (с обратной совместимостью с `LOOPEB02`), собираемые из `.jsqnl`. При запуске читаются только компактный заголовок и таблица смещений; узлы, векторы, центроиды категорий, рёбра, индексы и тексты загружаются по требованию.
  - **Двухуровневое партиционирование категорий и ICF-маршрутизация**: узлы физически размещаются в непрерывных диапазонах `[node_start, node_end)` по основным и подкатегориям. Маршрутизация по обратной частоте категорий (ICF) и центроидам сужает область поиска и сразу возвращает `Break` при недостатке оснований.
  - **Языковые теги при монтировании**: одновременное подключение баз на разных языках через `--db ja:PATH` / `--db en:PATH` с автоматическим выбором по языку запроса.
  - **Дополнительная БД (`PostLearning` / `INJECT`)**: лёгкий записываемый `.loope`-оверлей, позволяющий мгновенно добавлять новые узлы и перекрёстные связи без изменения основных баз.
- **Графовый поиск без Top-K (`GraphEngine`)**:
  1. Поиск входных кандидатов по индексу признаков за `O(log M)` с двухуровневой ICF-маршрутизацией.
  2. Итеративное выполнение `DripStages` в пределах бюджета `L-par` с обходом только рёбер выбранной партиции, физического соседства и перекрёстных ссылок оверлея.
  3. Переоценка кандидатов относительно фиксированного `anchor_vector` и обновляемого `current_vector` с учётом `G-par` (удержание темы) и `E-par` (выразительная энергия) для выбора `Emit`, `Finish` или `Break`.
  4. Отложенное чтение текстового содержимого с диска только для итоговых (`Emit`) узлов.
- **Встроенный шлюз безопасности**: встроенный отказобезопасный (fail-closed) шлюз безопасности на путях вывода, компиляции и инъекции.

### Быстрый старт

Запустите `cargo run --bin loope-gui -- --port 8787` и откройте `http://127.0.0.1:8787`. Без путей к базам интерфейс создаёт демонстрационную базу. `import` преобразует поддерживаемые наборы данных в JSQNL, `supervise` формирует JSQNL с помощью модели-учителя, а `calibrate` настраивает профиль компилятора. Обычные запросы используют подключённые базы.

```sh
# Запуск тестов и примера достижимости
cargo test --offline --all-targets
cargo run --offline --example reachability

# Компиляция основной БД только для чтения (PreLearning)
cargo run --release --bin loope-compile -- build \
  --output knowledge-256d.loope \
  --dim 256 \
  /path/to/dataset.jsqnl

# Динамическое добавление узла в оверлей (PostLearning / INJECT)
cargo run --release --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "Заметка" \
  --body "Знание, добавленное в оверлей без изменения основной базы." \
  --cross-link knowledge-256d:0

# Запрос по нескольким БД без полного перебора Top-K
cargo run --release --bin loope-compile -- query \
  --db en:knowledge-256d.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "volcano magma"

# Инспекция заголовка по требованию
cargo run --release --bin loope-compile -- info knowledge-256d.loope

# Запуск Web GUI (HTTP-сервер на стандартной библиотеке Rust)
cargo run --release --bin loope-gui -- --port 8787 \
  --db en:knowledge-256d.loope \
  --overlay overlay.loope
```

### Структура модулей

| Модуль | Назначение |
| --- | --- |
| [`src/core.rs`](../../src/core.rs) | `LoopE`, `LoopDecision` (`Continue` / `Emit` / `Finish` / `Return` / `Break`), `SequenceExit` |
| [`src/parameters.rs`](../../src/parameters.rs) | `EPar` (целое с шагом 0.001), `GPar` (`0..=10`), `LPar` (десятичное целое произвольной точности) |
| [`src/learning.rs`](../../src/learning.rs) | Трейты `PreLearning` и `PostLearning` |
| [`src/knowledge.rs`](../../src/knowledge.rs) | `KnowledgeRecord`, `LoopeDb`, `LoopeCodec`, `cosine_similarity`, `normalize_f32` |
| [`src/drip.rs`](../../src/drip.rs) | `AttentionDrip`, `DripStages`, `ReevaluationPolicy`, `emotion_alignment` |
| [`src/inference.rs`](../../src/inference.rs) | `DripVectorState` (фиксированный `anchor_vector` + обновляемый `current_vector`), `Inference` |
| [`src/compiler.rs`](../../src/compiler.rs) | Компилятор `LOOPEB03`, on-demand `BinaryGraphDb`, мультибазовый `MemoryBank`, `BinaryPreLearner`, `OverlayPostLearner` |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | Двухуровневая ICF-маршрутизация и движок вывода без Top-K (`GraphEngine`) |
| [`src/safety.rs`](../../src/safety.rs) | Встроенный отказобезопасный шлюз безопасности (fail-closed) |
| [`src/teacher.rs`](../../src/teacher.rs) | Поддержка итеративной калибровки компилятора (`CompilerProfile`) |

## Лицензия

LoopE распространяется по [лицензии MIT](../../LICENSE).
