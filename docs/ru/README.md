# LoopE

[English](../../README.md) · [日本語](../ja/README.md) · [繁體中文](../zh-Hant/README.md) · [Français](../fr/README.md) · [Español](../es/README.md) · Русский

**LoopE (Loop Elevation)** — движок вывода по графовой памяти на чистом Rust без GPU, без Softmax и без полного перебора Top-K. Он объединяет бинарные БД `LOOPEB04` с чтением по требованию, **3-ступенчатый конвейер Drip (`Attention-Drip v2` + `Bamboo-Drip` + `Espresso-Drip`)**, многоходовые сессии `DripSession` (`chat`), атомарные оверлеи (`INJECT`) и **256-ступенчатый fail-closed шлюз безопасности** на этапе монтирования и каждой стадии Drip.

### Ключевая архитектура

- **Общая размерность векторов `D`**: все подключённые БД разделяют настраиваемую неквантованную размерность `f32` `D` (по умолчанию `256D`).
- **Мультибазовое монтирование (`LOOPEB04` + атомарный оверлей)**:
  - **Основная БД (`PreLearning`)**: бинарный формат `LOOPEB04` / `LOOPEB03` (совместим с `LOOPEB02`) со 192-байтным самоописывающимся заголовком, унифицированными 6-байтными взвешенными постингами, смежными векторами `[Key|Value]`, сбалансированным лимитом категорий (`<= 8 192`) и встроенной полярностью DI.
  - **Per-DB ICF-маршрутизация и языковые теги**: независимые квоты на каждую БД (`--db ja:PATH` / `--db en:PATH` / `--db any:PATH`) и немедленный `Break` при недостатке оснований.
  - **Записываемый оверлей (`PostLearning` / `INJECT`)**: транзакционное добавление узлов с автоматическим откатом в памяти при ошибке записи на диск.
- **3-ступенчатый конвейер Drip (`GraphEngine` / `DripSession`)**:
  1. **Attention-Drip v2**: разделение Q/K/V, 4-головочный non-Softmax шлюз (тема / намерение / полярность DI / `E-par`), локальная перекрёстная проверка `k <= 16` и многоходовой обход по остаточному покрытию.
  2. **Bamboo-Drip**: привязка чисел и единиц к узлам `@BAMBOO_V1`, точные вычисления на CPU с пошаговым объяснением и самопроверяемая дистилляция из GSM8K (`distill-bamboo`).
  3. **Espresso-Drip**: перевекторизация предложений из отобранных узлов, дедупликация, выравнивание по порядку запроса и детерминированный синтез.
- **256-ступенчатый fail-closed шлюз безопасности**: сквозная проверка на `Compile`, `Inject`, `Mount`, `Query`, `DripV2`, `Bamboo`, `Espresso` и `Emit` с криптографической цепочкой доказательств (`DripGateProof`) и встроенным самотестированием.

### Быстрый старт

```sh
cargo test --offline --all-targets
cargo run --release --bin loope-compile -- build --format v4 --output knowledge-v4.loope --dim 256 /path/to/dataset.jsqnl
cargo run --release --bin loope-compile -- distill-bamboo --output bamboo.jsqnl --gsm8k /path/to/gsm8k_train.jsonl
cargo run --release --bin loope-compile -- build --format v4 --output bamboo-v4.loope --dim 256 bamboo.jsqnl
cargo run --release --bin loope-compile -- chat --db en:knowledge-v4.loope --db any:bamboo-v4.loope
cargo run --release --bin loope-gui -- --port 8787 --db en:knowledge-v4.loope --overlay overlay.loope
```

### Структура модулей

| Модуль | Назначение |
| --- | --- |
| [`src/core.rs`](../../src/core.rs) | `LoopE`, `LoopDecision`, `SequenceExit` |
| [`src/parameters.rs`](../../src/parameters.rs) | `EPar`, `GPar`, `LPar` |
| [`src/learning.rs`](../../src/learning.rs) | Трейты `PreLearning` и `PostLearning` |
| [`src/knowledge.rs`](../../src/knowledge.rs) | `KnowledgeRecord`, `LoopeDb`, `cosine_similarity`, `normalize_f32` |
| [`src/drip.rs`](../../src/drip.rs) | `AttentionDrip`, `DripStages`, `ReevaluationPolicy` |
| [`src/drip_v2.rs`](../../src/drip_v2.rs) | Attention-Drip v2 (Q/K/V, 4-головочный non-Softmax шлюз, остаточное покрытие) |
| [`src/bamboo_drip.rs`](../../src/bamboo_drip.rs) | Bamboo-Drip (`@BAMBOO_V1`, точный CPU-вычислитель, `distill-bamboo`) |
| [`src/espresso_drip.rs`](../../src/espresso_drip.rs) | Espresso-Drip (детерминированный синтез по предложениям) |
| [`src/format_v4.rs`](../../src/format_v4.rs) | Формат `LOOPEB04` (192B, 6B постинги, встроенный DI, компактный payload) |
| [`src/learn_opt.rs`](../../src/learn_opt.rs) | Разделение заголовка/текста, стемминг и синонимы с защитой DI |
| [`src/lexicon.rs`](../../src/lexicon.rs) | Компактный бинарный загрузчик словарей |
| [`src/polarity.rs`](../../src/polarity.rs) | Наблюдение полярности DI и отрицаний (опция [`src/polarity_unidic.rs`](../../src/polarity_unidic.rs)) |
| [`src/inference.rs`](../../src/inference.rs) | `DripVectorState`, `Inference` |
| [`src/compiler.rs`](../../src/compiler.rs) | Компилятор `LOOPEB04`/`LOOPEB03`, on-demand `BinaryGraphDb`, `MemoryBank` с 256-ступенчатым аудитом |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | Мультибазовый движок `GraphEngine` и `DripSession` |
| [`src/safety.rs`](../../src/safety.rs) | 256-ступенчатый fail-closed шлюз, `DripGateProof` и canary-самопроверка |
| [`src/teacher.rs`](../../src/teacher.rs) | Калибровка и учительская супервизия (`CompilerProfile`, `supervise`) |

## Лицензия

LoopE распространяется по [лицензии MIT](../../LICENSE).
