# LoopE

[English](../../README.md) · [日本語](../ja/README.md) · [繁體中文](../zh-Hant/README.md) · [Français](../fr/README.md) · Español · [Русский](../ru/README.md)

**LoopE (Loop Elevation)** es un motor de inferencia con memoria en grafos escrito en Rust. Funciona en la CPU y responde a partir de registros guardados en archivos `.loope`, mediante iteración condicional en lugar de Softmax o un recorrido Top-K completo. Con bases `LOOPEB04`, la consulta pasa por un **pipeline Drip de 3 etapas**: `Attention-Drip v2` busca evidencia, `Bamboo-Drip` calcula y `Espresso-Drip` condensa. Si falta evidencia o un número necesario, LoopE devuelve `Break` en vez de adivinar.

## Inicio rápido

Instala Git y una versión estable reciente de Rust con Cargo. La primera compilación puede necesitar conexión a la red para descargar las dependencias bloqueadas.

```sh
git clone https://github.com/headache-omg/LoopE.git
cd LoopE
cargo run --release --locked --bin loope-gui -- --port 8787
```

1. Abre [la demo local](http://127.0.0.1:8787) en el mismo equipo. El servidor solo escucha en `127.0.0.1`.
2. Escribe `LoopE とは何ですか？` («¿Qué es LoopE?») y haz clic en **Run Drip**. Los datos de la demo y parte de la interfaz están en japonés.
3. Consulta **Drip Step Trace** y **Visited Nodes (Lazy Seek)** para ver las decisiones y los registros que hay detrás de la respuesta.

Pulsa Ctrl+C para detener el servidor. Si el puerto 8787 está ocupado, indica otro. La demo contiene dos registros en memoria y usa la ruta Attention-Drip anterior. Para probar el pipeline de 3 etapas, [crea tu propia memoria](#crear-y-consultar-tu-propia-memoria).

## Arquitectura

```mermaid
flowchart TD
    Source["Fuente JSQNL"] --> Build["build (PreLearning)"]
    Build --> Base["Bases de solo lectura"]
    Notes["Registros nuevos y enlaces cruzados"] --> Inject["inject (PostLearning)"]
    Inject --> Overlay["Overlay escribible"]
    Base --> Mount["MemoryBank: auditoría de montaje"]
    Overlay --> Mount
    Query["CLI / chat / Web GUI"] --> Gate["Control de la consulta en 256 etapas"]
    Gate -->|Block| Stop["Break"]
    Gate -->|Allow| Route["Enrutamiento por idioma y categoría"]
    Mount --> Route
    Route -->|evidencia insuficiente| Stop
    Route -->|LOOPEB04| V2["1. Attention-Drip v2"]
    Route -->|sin LOOPEB04| V1["Attention-Drip"]
    V2 --> Bamboo["2. Bamboo-Drip<br/>solo nodos de método"]
    Bamboo -->|falta un número| Stop
    Bamboo --> Espresso["3. Espresso-Drip<br/>dos o más nodos"]
    Espresso --> Emit["Control de la salida en 256 etapas"]
    V1 --> Emit
    Emit --> Result["Respuesta y traza Drip"]
    Emit -->|Block| Stop
```

### Diseño central

- **Una dimensión común `D`**: todas las bases montadas usan vectores `f32` sin cuantizar de la misma dimensión. El valor predeterminado es 256 y el intervalo válido va de 1 a 65 536.
- **Bases y overlay**:
  - **Base (`PreLearning`)**: archivo de solo lectura compilado desde JSQNL. Los nodos, vectores, aristas y textos se leen del disco bajo demanda. `LOOPEB04` tiene un encabezado autodescriptivo de 192 bytes, postings ponderados de 6 bytes y vectores `[Key|Value]` adyacentes. También se pueden montar `LOOPEB03` y `LOOPEB02`.
  - **Overlay (`PostLearning` / `INJECT`)**: archivo `.loope` escribible para registros nuevos y enlaces a los registros base. Los archivos base no cambian y, si falla el guardado, el estado en memoria queda como estaba.
- **Enrutamiento**: los índices de características y dos niveles de categorías reducen la búsqueda. Con varias bases `LOOPEB04` montadas, cada una conserva su propia cuota de candidatos.
- **Etiquetas de idioma**: monta las bases con `ja:`, `en:` o `any:`. La detección solo mira el tipo de escritura: los kanas y caracteres chinos indican `ja`, las letras ASCII indican `en` y lo demás busca en todas las bases. **Las consultas en español se clasifican normalmente como `en`, así que usa `any:` para una base en español.**
- **Pipeline Drip de 3 etapas** (se ejecuta cuando al menos una base apta para la consulta es `LOOPEB04`):
  1. **Attention-Drip v2** compara hasta 16 candidatos locales con vectores Query, Key y Value separados y cuatro cabezas: tema, intención, polaridad DI y estilo `E-par`. Después sigue las partes de la consulta aún sin cubrir. La cabeza de polaridad necesita un léxico indicado en `LOOPE_POLARITY`.
  2. **Bamboo-Drip** asigna los números y unidades de la consulta a un método `@BAMBOO_V1` guardado, realiza un cálculo `f64` determinista y explica los pasos.
  3. **Espresso-Drip** selecciona frases de dos o más nodos, elimina repeticiones y sigue el orden de la consulta. Solo añade expresiones de enlace fijas.
- **Puerta de seguridad de 256 etapas**: filtro determinista, basado en reglas, contra contenido dañino. Abarca `Compile`, `Inject`, `Mount`, `Query`, `DripV2`, `Bamboo`, `Espresso` y `Emit`. Un control bloqueado o incompleto detiene ese paso. `DripGateProof` enlaza los controles del montaje, la consulta y las etapas Drip para detectar las que se hayan omitido. Es un control de integridad, no una protección criptográfica. En bases grandes, la auditoría de montaje revisa una muestra de 24 registros como máximo.

### Parámetros

| Parámetro | Valor predeterminado (CLI) | Significado |
| --- | --- | --- |
| `--epar` | `3.5` | Intensidad expresiva preferida, de `0` a `10` en pasos de `0.001` |
| `--gpar` | `8.0` | Grado de apego al tema original, de `0` a `10` |
| `--lpar` | `6` | Límite de iteraciones, un entero decimal de cualquier tamaño |
| `--hops` | `4` | Máximo de nodos seguidos dentro del límite `L-par` |
| `--threshold` | `0.25` | Umbral de similitud, de `0` a `1` |

## Relación con otros enfoques

| Enfoque | Mecanismo habitual | Diferencias y similitudes con LoopE |
| --- | --- | --- |
| Transformer | La autoatención combina representaciones de tokens mediante pesos aprendidos. | LoopE itera sobre registros de un grafo sin Softmax ni pesos neuronales aprendidos. No genera texto libre, por lo que comparar la calidad de las respuestas exige una tarea que ambos puedan realizar. |
| Generación aumentada por recuperación (RAG) | Recupera evidencia externa y la pasa a un generador. | LoopE también recupera evidencia externa, pero compone la respuesta con textos guardados, plantillas de cálculo y expresiones de enlace fijas. |
| Búsqueda y razonamiento en grafos | Sigue relaciones mediante un algoritmo de búsqueda o reglas de inferencia. | LoopE sigue aristas, registros cercanos y enlaces cruzados, guiado por las partes sin cubrir de la consulta y limitado por `L-par`. |

## Reproducir los benchmarks

```sh
cargo test --locked --all-targets
cargo run --release --locked --example reachability
cargo run --release --locked --example graph_query_bench
```

- [Alcanzabilidad](../../examples/reachability.rs) ejecuta cinco grafos dirigidos pequeños con límites de 1 y 4 iteraciones, incluidos un callejón sin salida, un ciclo y un objetivo fuera del límite.
- [Benchmark de consultas](../../examples/graph_query_bench.rs) monta dos bases `LOOPEB03` de un registro y comprueba dos consultas conocidas y una sin coincidencias. Tras 50 rondas de calentamiento, mide 1000 rondas de las tres. No incluye la compilación, el montaje ni HTTP.

En Linux, este comando mide el pico de memoria del proceso, incluidos la compilación y el montaje de las bases:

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

### Resultados

Mediciones en Linux x86-64, modo release, con rustc 1.99.1 y la revisión `0bb6e4b`:

| Prueba | Resultado |
| --- | --- |
| Conjunto completo de pruebas | **56 / 56 superadas** |
| Alcanzabilidad | El objetivo directo requirió 1 evaluación. El objetivo a 3 saltos requirió 3 y un límite de 4. Los otros tres casos devolvieron `None`. |
| Consultas (3000 mediciones) | **p50 48,73 µs**, **p95 71,95 µs** |
| Pico de memoria del proceso (RSS) | **18 092 KiB** |

Estos tiempos corresponden a bases `LOOPEB03` muy pequeñas. No miden el pipeline de 3 etapas, las bases grandes ni la calidad de las respuestas.

## Crear y consultar tu propia memoria

JSQNL contiene un registro JSON por línea. Las líneas que empiezan por `--` son comentarios. Guarda este ejemplo como `dataset.jsqnl`:

```json
{"external_id":1,"kind":"Concept","category":"geology","title":"Volcano","prompt":"What is a volcano?","body":"A volcano is an opening in the crust where magma reaches the surface."}
{"external_id":2,"kind":"Concept","category":"biology","title":"Photosynthesis","prompt":"What is photosynthesis?","body":"Photosynthesis is how plants turn light into chemical energy."}
```

**1. Crea una base.** Indica `--format v4`, porque el formato predeterminado, `LOOPEB03`, no activa el pipeline de 3 etapas.

```sh
cargo run --release --locked --bin loope-compile -- build \
  --format v4 --dim 256 --output knowledge-v4.loope dataset.jsqnl
```

**2. Crea una base de cálculo.** Este comando escribe 28 fórmulas integradas en japonés e inglés. Añade `--gsm8k /path/to/gsm8k_train.jsonl` para extraer más métodos de GSM8K. Solo se conservan los que reproducen la respuesta original.

```sh
cargo run --release --locked --bin loope-compile -- distill-bamboo --output bamboo.jsqnl
cargo run --release --locked --bin loope-compile -- build \
  --format v4 --dim 256 --output bamboo-v4.loope bamboo.jsqnl
```

**3. Añade un registro a un overlay.** `--cross-link` recibe el nombre de la base montada y el ID de un nodo.

```sh
cargo run --release --locked --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "Note" \
  --body "Knowledge appended to the overlay DB without modifying base DBs." \
  --cross-link knowledge-v4:0
```

**4. Ejecuta una consulta.** El resultado es un JSON con la respuesta, la traza y los tiempos.

```sh
cargo run --release --locked --bin loope-compile -- query \
  --db en:knowledge-v4.loope \
  --db any:bamboo-v4.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "volcano magma"
```

**5. Conversa.** Prueba `What is the area of a circle with radius 5?`. Sin el radio, devuelve `Break`. La sesión recuerda el último tema y el último cálculo. `/reset` los borra y `/exit` cierra la sesión.

```sh
cargo run --release --locked --bin loope-compile -- chat \
  --db en:knowledge-v4.loope \
  --db any:bamboo-v4.loope
```

**6. Inspecciona un archivo o abre la interfaz web.**

```sh
cargo run --release --locked --bin loope-compile -- info knowledge-v4.loope
cargo run --release --locked --bin loope-gui -- --port 8787 \
  --db en:knowledge-v4.loope \
  --overlay overlay.loope
```

Otros comandos:

- `import` convierte a JSQNL los conjuntos de datos `simpleqa`, `gsm8k`, `mmmlu`, `bpo`, `deepsearchqa`, `aqua`, `frontierscience`, `wmt24pp` y `longwriter`.
- `supervise` etiqueta registros y `calibrate` ajusta un perfil del compilador. Ambos necesitan un servidor de modelos compatible con OpenAI, por defecto en `127.0.0.1:1234`.

## Módulos

| Módulo | Función |
| --- | --- |
| [`src/core.rs`](../../src/core.rs) | Control de bucle `LoopE`, `LoopDecision` (`Continue` / `Emit` / `Finish` / `Return` / `Break`), `SequenceExit` |
| [`src/parameters.rs`](../../src/parameters.rs) | `EPar`, `GPar`, `LPar` |
| [`src/learning.rs`](../../src/learning.rs) | Traits `PreLearning` y `PostLearning` |
| [`src/knowledge.rs`](../../src/knowledge.rs) | `KnowledgeRecord`, `LoopeDb`, `LoopeCodec`, funciones vectoriales |
| [`src/inference.rs`](../../src/inference.rs) | `Inference` y `DripVectorState` (vector de anclaje fijo y vector actual variable) |
| [`src/drip.rs`](../../src/drip.rs) | `AttentionDrip`, `DripStages`, `ReevaluationPolicy` |
| [`src/drip_v2.rs`](../../src/drip_v2.rs) | Attention-Drip v2: puntuación Q/K/V, cuatro cabezas, seguimiento de las partes sin cubrir de la consulta |
| [`src/bamboo_drip.rs`](../../src/bamboo_drip.rs) | Bamboo-Drip: asignación de números, evaluador aritmético, fórmulas integradas, extracción desde GSM8K |
| [`src/espresso_drip.rs`](../../src/espresso_drip.rs) | Espresso-Drip: selección de frases y síntesis determinista |
| [`src/compiler.rs`](../../src/compiler.rs) | Compilador de bases, `BinaryGraphDb` bajo demanda, `MemoryBank` con auditoría de montaje y overlays |
| [`src/format_v4.rs`](../../src/format_v4.rs) | Estructura de `LOOPEB04`, postings ponderados, contenidos compactos |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | `GraphEngine` y sesiones multiturno `DripSession` |
| [`src/safety.rs`](../../src/safety.rs) | Puerta de seguridad de 256 etapas, `SafetySeal`, `DripGateProof`, autodiagnóstico |
| [`src/learn_opt.rs`](../../src/learn_opt.rs) | Opciones de indexación: separación de título y cuerpo, stemming, expansión de sinónimos |
| [`src/lexicon.rs`](../../src/lexicon.rs) | Cargador experimental de mapas léxicos (`LOOPE_LEXICON`) |
| [`src/polarity.rs`](../../src/polarity.rs) | Controles experimentales de polaridad DI y negación (`LOOPE_POLARITY`) |
| [`src/polarity_unidic.rs`](../../src/polarity_unidic.rs) | Tokenizador japonés para los controles de polaridad (`--features unidic`) |
| [`src/teacher.rs`](../../src/teacher.rs) | Etiquetado de registros y calibración del compilador con un modelo local |

## Licencia

LoopE se distribuye bajo la [licencia MIT](../../LICENSE).
