# LoopE

[English](../../README.md) · [日本語](../ja/README.md) · [繁體中文](../zh-Hant/README.md) · [Français](../fr/README.md) · [Español](../es/README.md) · Русский

**LoopE (Loop Elevation)** — движок вывода с графовой памятью, написанный на Rust. Он работает на CPU и отвечает на основе записей из файлов `.loope`, используя условные итерации вместо Softmax и полного перебора Top-K. С базами `LOOPEB04` запрос проходит через **трёхэтапный конвейер Drip**: `Attention-Drip v2` ищет подтверждения, `Bamboo-Drip` вычисляет, а `Espresso-Drip` сжимает текст. Если не хватает подтверждений или нужного числа, LoopE возвращает `Break`, а не угадывает.

## Быстрый старт

Установите Git и актуальную стабильную версию Rust с Cargo. Для первой сборки может понадобиться доступ к сети, чтобы загрузить зафиксированные зависимости.

```sh
git clone https://github.com/headache-omg/LoopE.git
cd LoopE
cargo run --release --locked --bin loope-gui -- --port 8787
```

1. Откройте [локальную демонстрацию](http://127.0.0.1:8787) на том же компьютере. Сервер принимает подключения только на `127.0.0.1`.
2. Введите `LoopE とは何ですか？` («Что такое LoopE?») и нажмите **Run Drip**. Демонстрационные записи и часть интерфейса — на японском языке.
3. В разделах **Drip Step Trace** и **Visited Nodes (Lazy Seek)** посмотрите, какие решения и записи привели к ответу.

Чтобы остановить сервер, нажмите Ctrl+C. Если порт 8787 занят, укажите другой. Демонстрация содержит две записи в памяти и использует прежний путь Attention-Drip. Чтобы попробовать трёхэтапный конвейер, [создайте собственную память](#создание-собственной-памяти-и-запросы-к-ней).

## Архитектура

```mermaid
flowchart TD
    Source["Источник JSQNL"] --> Build["build (PreLearning)"]
    Build --> Base["Базы только для чтения"]
    Notes["Новые записи и перекрёстные ссылки"] --> Inject["inject (PostLearning)"]
    Inject --> Overlay["Записываемый оверлей"]
    Base --> Mount["MemoryBank: проверка при монтировании"]
    Overlay --> Mount
    Query["CLI / chat / Web GUI"] --> Gate["256-этапная проверка запроса"]
    Gate -->|Block| Stop["Break"]
    Gate -->|Allow| Route["Выбор по языку и категории"]
    Mount --> Route
    Route -->|мало подтверждений| Stop
    Route -->|LOOPEB04| V2["1. Attention-Drip v2"]
    Route -->|нет LOOPEB04| V1["Attention-Drip"]
    V2 --> Bamboo["2. Bamboo-Drip<br/>только узлы с методами"]
    Bamboo -->|нет нужного числа| Stop
    Bamboo --> Espresso["3. Espresso-Drip<br/>два узла или больше"]
    Espresso --> Emit["256-этапная проверка вывода"]
    V1 --> Emit
    Emit --> Result["Ответ и трассировка Drip"]
    Emit -->|Block| Stop
```

### Основные принципы

- **Общая размерность `D`**: все подключённые базы используют неквантованные векторы `f32` одинаковой размерности. По умолчанию это 256, допустимый диапазон — от 1 до 65 536.
- **Основные базы и оверлей**:
  - **Основная база (`PreLearning`)**: файл только для чтения, скомпилированный из JSQNL. Узлы, векторы, рёбра и тексты читаются с диска по мере необходимости. В `LOOPEB04` есть самоописывающийся заголовок размером 192 байта, взвешенные постинги по 6 байт и смежные векторы `[Key|Value]`. Можно подключать и `LOOPEB03`, и `LOOPEB02`.
  - **Оверлей (`PostLearning` / `INJECT`)**: записываемый файл `.loope` для новых записей и ссылок на записи основных баз. Основные файлы не меняются, а при ошибке сохранения состояние в памяти остаётся прежним.
- **Маршрутизация**: индексы признаков и двухуровневые категории сужают поиск. Если подключено несколько баз `LOOPEB04`, у каждой есть своя доля кандидатов.
- **Языковые метки**: подключайте базы с `ja:`, `en:` или `any:`. Язык определяется только по письменности: кана и китайские иероглифы дают `ja`, буквы ASCII — `en`, а для остальных запросов поиск идёт по всем базам. **Запросы только на кириллице ищут во всех базах, но латинское слово в запросе переключает его на `en`. Поэтому для базы на русском языке используйте `any:`.**
- **Трёхэтапный конвейер Drip** (работает, если среди подходящих для запроса баз есть хотя бы одна `LOOPEB04`):
  1. **Attention-Drip v2** сравнивает до 16 локальных кандидатов, используя отдельные векторы Query, Key и Value и четыре головы: тема, намерение, полярность DI и стиль `E-par`. Затем он ищет ответ на ещё не охваченные части запроса. Для головы полярности нужен словарь, заданный через `LOOPE_POLARITY`.
  2. **Bamboo-Drip** подставляет числа и единицы из запроса в сохранённый метод `@BAMBOO_V1`, выполняет детерминированные вычисления `f64` и объясняет шаги.
  3. **Espresso-Drip** выбирает предложения из двух или более узлов, убирает повторы и следует порядку запроса. Добавляются только фиксированные связки.
- **256-этапный шлюз безопасности**: детерминированный фильтр вредоносного содержимого на основе правил. Он охватывает `Compile`, `Inject`, `Mount`, `Query`, `DripV2`, `Bamboo`, `Espresso` и `Emit`. Если проверка заблокирована или не завершена, соответствующий шаг останавливается. `DripGateProof` связывает проверки монтирования, запроса и этапов Drip, чтобы выявлять пропуски. Это контроль целостности, а не криптографическая защита. В больших базах при монтировании выборочно проверяется не более 24 записей.

### Параметры

| Параметр | Значение по умолчанию (CLI) | Описание |
| --- | --- | --- |
| `--epar` | `3.5` | Желаемая выразительность, от `0` до `10` с шагом `0.001` |
| `--gpar` | `8.0` | Насколько строго держаться исходной темы, от `0` до `10` |
| `--lpar` | `6` | Лимит итераций, десятичное целое число любой длины |
| `--hops` | `4` | Максимум узлов, посещаемых в пределах `L-par` |
| `--threshold` | `0.25` | Порог сходства, от `0` до `1` |

## Сравнение с другими подходами

| Подход | Обычный механизм | Отличия и сходства с LoopE |
| --- | --- | --- |
| Transformer | Самовнимание объединяет представления токенов с помощью обученных весов. | LoopE итеративно обходит записи графа без Softmax и обученных нейронных весов. Он не генерирует свободный текст, поэтому для сравнения качества ответов нужна задача, посильная обеим системам. |
| Генерация с дополненной выборкой (RAG) | Находит внешние подтверждения и передаёт их генератору. | LoopE тоже находит внешние подтверждения, но составляет ответ из сохранённых текстов, шаблонов вычислений и фиксированных связок. |
| Поиск и рассуждение на графах | Обходит связи по алгоритму поиска или правилам вывода. | LoopE обходит рёбра, соседние записи и перекрёстные ссылки, ориентируясь на неохваченные части запроса и лимит `L-par`. |

## Воспроизведение тестов производительности

```sh
cargo test --locked --all-targets
cargo run --release --locked --example reachability
cargo run --release --locked --example graph_query_bench
```

- [Достижимость](../../examples/reachability.rs) проверяет пять небольших ориентированных графов с лимитами в 1 и 4 итерации. Среди них есть тупик, цикл и цель за пределами лимита.
- [Тест запросов к графу](../../examples/graph_query_bench.rs) подключает две базы `LOOPEB03` по одной записи и проверяет два известных запроса и один запрос без совпадений. После 50 прогревочных раундов измеряются 1000 раундов всех трёх запросов. Сборка, монтирование и HTTP не учитываются.

В Linux эта команда измеряет пиковое потребление памяти процессом, включая компиляцию и монтирование баз:

```sh
cargo build --release --locked --example graph_query_bench
python3 - <<'PYTHON'
import os

path = "./target/release/examples/graph_query_bench"
pid = os.posix_spawn(path, [path], os.environ)
_, status, usage = os.wait4(pid, 0)
print(f"Peak process RSS: {usage.ru_maxrss} KiB")
raise SystemExit(os.waitstatus_to_exitcode(status))
PYTHON
```

### Результаты

Измерено в Linux x86-64, в режиме release, с rustc 1.99.1, на ревизии `0bb6e4b`:

| Проверка | Результат |
| --- | --- |
| Полный набор тестов | **56 / 56 пройдено** |
| Достижимость | До прямой цели — 1 вычисление. До цели в 3 переходах — 3 вычисления при лимите 4. Остальные три случая вернули `None`. |
| Запросы к графу (3000 измерений) | **p50 48,73 мкс**, **p95 71,95 мкс** |
| Пиковая память процесса (RSS) | **18 092 КиБ** |

Эти замеры относятся к очень маленьким базам `LOOPEB03`. Они не показывают скорость трёхэтапного конвейера, работу с большими базами или качество ответов.

## Создание собственной памяти и запросы к ней

В JSQNL каждая строка содержит одну запись JSON. Строки, начинающиеся с `--`, — комментарии. Сохраните этот пример как `dataset.jsqnl`:

```json
{"external_id":1,"kind":"Concept","category":"geology","title":"Volcano","prompt":"What is a volcano?","body":"A volcano is an opening in the crust where magma reaches the surface."}
{"external_id":2,"kind":"Concept","category":"biology","title":"Photosynthesis","prompt":"What is photosynthesis?","body":"Photosynthesis is how plants turn light into chemical energy."}
```

**1. Создайте основную базу.** Укажите `--format v4`: формат по умолчанию, `LOOPEB03`, не запускает трёхэтапный конвейер.

```sh
cargo run --release --locked --bin loope-compile -- build \
  --format v4 --dim 256 --output knowledge-v4.loope dataset.jsqnl
```

**2. Создайте базу для вычислений.** Команда записывает 28 встроенных формул на японском и английском. Добавьте `--gsm8k /path/to/gsm8k_train.jsonl`, чтобы извлечь дополнительные методы из GSM8K. Сохраняются только те, что воспроизводят исходный ответ.

```sh
cargo run --release --locked --bin loope-compile -- distill-bamboo --output bamboo.jsqnl
cargo run --release --locked --bin loope-compile -- build \
  --format v4 --dim 256 --output bamboo-v4.loope bamboo.jsqnl
```

**3. Добавьте запись в оверлей.** В `--cross-link` указываются имя подключённой базы и ID узла.

```sh
cargo run --release --locked --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "Note" \
  --body "Knowledge appended to the overlay DB without modifying base DBs." \
  --cross-link knowledge-v4:0
```

**4. Выполните один запрос.** Результат в формате JSON содержит ответ, трассировку и время выполнения.

```sh
cargo run --release --locked --bin loope-compile -- query \
  --db en:knowledge-v4.loope \
  --db any:bamboo-v4.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "volcano magma"
```

**5. Начните диалог.** Попробуйте `What is the area of a circle with radius 5?`. Без радиуса вернётся `Break`. Сессия помнит последнюю тему и последнее вычисление. `/reset` очищает их, `/exit` завершает работу.

```sh
cargo run --release --locked --bin loope-compile -- chat \
  --db en:knowledge-v4.loope \
  --db any:bamboo-v4.loope
```

**6. Просмотрите сведения о файле или откройте веб-интерфейс.**

```sh
cargo run --release --locked --bin loope-compile -- info knowledge-v4.loope
cargo run --release --locked --bin loope-gui -- --port 8787 \
  --db en:knowledge-v4.loope \
  --overlay overlay.loope
```

Другие команды:

- `import` преобразует в JSQNL наборы данных `simpleqa`, `gsm8k`, `mmmlu`, `bpo`, `deepsearchqa`, `aqua`, `frontierscience`, `wmt24pp` и `longwriter`.
- `supervise` размечает записи, а `calibrate` настраивает профиль компилятора. Обеим командам нужен сервер моделей, совместимый с OpenAI. Адрес по умолчанию — `127.0.0.1:1234`.

## Модули

| Модуль | Назначение |
| --- | --- |
| [`src/core.rs`](../../src/core.rs) | Управление циклом `LoopE`, `LoopDecision` (`Continue` / `Emit` / `Finish` / `Return` / `Break`), `SequenceExit` |
| [`src/parameters.rs`](../../src/parameters.rs) | `EPar`, `GPar`, `LPar` |
| [`src/learning.rs`](../../src/learning.rs) | Трейты `PreLearning` и `PostLearning` |
| [`src/knowledge.rs`](../../src/knowledge.rs) | `KnowledgeRecord`, `LoopeDb`, `LoopeCodec`, векторные функции |
| [`src/inference.rs`](../../src/inference.rs) | `Inference` и `DripVectorState` (постоянный опорный вектор и обновляемый текущий) |
| [`src/drip.rs`](../../src/drip.rs) | `AttentionDrip`, `DripStages`, `ReevaluationPolicy` |
| [`src/drip_v2.rs`](../../src/drip_v2.rs) | Attention-Drip v2: оценка Q/K/V, четыре головы, учёт неохваченных частей запроса |
| [`src/bamboo_drip.rs`](../../src/bamboo_drip.rs) | Bamboo-Drip: подстановка чисел, арифметический вычислитель, встроенные формулы, извлечение из GSM8K |
| [`src/espresso_drip.rs`](../../src/espresso_drip.rs) | Espresso-Drip: выбор предложений и детерминированный синтез |
| [`src/compiler.rs`](../../src/compiler.rs) | Компилятор баз, `BinaryGraphDb` с чтением по требованию, `MemoryBank` с проверкой монтирования и оверлеями |
| [`src/format_v4.rs`](../../src/format_v4.rs) | Структура `LOOPEB04`, взвешенные постинги, компактное хранение содержимого |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | `GraphEngine` и многоходовые сессии `DripSession` |
| [`src/safety.rs`](../../src/safety.rs) | 256-этапный шлюз безопасности, `SafetySeal`, `DripGateProof`, самопроверка |
| [`src/learn_opt.rs`](../../src/learn_opt.rs) | Дополнительные настройки индекса: разделение заголовка и текста, стемминг, расширение синонимами |
| [`src/lexicon.rs`](../../src/lexicon.rs) | Экспериментальный загрузчик карты лексики (`LOOPE_LEXICON`) |
| [`src/polarity.rs`](../../src/polarity.rs) | Экспериментальная проверка полярности DI и отрицаний (`LOOPE_POLARITY`) |
| [`src/polarity_unidic.rs`](../../src/polarity_unidic.rs) | Японский токенизатор для проверки полярности (`--features unidic`) |
| [`src/teacher.rs`](../../src/teacher.rs) | Разметка записей и калибровка компилятора с помощью локальной модели |

## Лицензия

LoopE распространяется по [лицензии MIT](../../LICENSE).
