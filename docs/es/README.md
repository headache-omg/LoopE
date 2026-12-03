# LoopE

[English](../../README.md) · [日本語](../ja/README.md) · [繁體中文](../zh-Hant/README.md) · [Français](../fr/README.md) · Español · [Русский](../ru/README.md)

**LoopE (Loop Elevation)** es una arquitectura de inferencia de IA y memoria en grafos escrita íntegramente en Rust, centrada en la iteración condicional (Attention-Drip) y bases de datos externas `.loope`. Sin Self-Attention ni búsquedas Top-K por fuerza bruta, separa la inferencia del aprendizaje para lograr una ejecución **rápida, de baja memoria y bajo consumo energético**.

### Diseño central

- **La dimensión `D` como estándar de rendimiento**: todas las bases montadas comparten una resolución vectorial `f32` sin cuantizar configurable `D` (por defecto `256D`, cualquier entero positivo), sin concatenar dimensiones por cada fuente.
- **Montaje multibase (Memoria base + Memoria superpuesta)**:
  - **Base de solo lectura (`PreLearning`)**: archivos binarios `LOOPEB03` precompilados (compatibles con `LOOPEB02`) a partir de `.jsqnl`. Al iniciar solo carga un encabezado compacto y la tabla pivote; nodos, vectores, centroides, aristas, índices y textos se leen bajo demanda.
  - **Particionamiento por categorías en 2 niveles y enrutamiento ICF**: los nodos se agrupan físicamente en rangos contiguos `[node_start, node_end)` por categoría principal/secundaria. El enrutamiento por Frecuencia Inversa de Categoría (ICF) y centroides acota la búsqueda y devuelve `Break` de inmediato si falta evidencia.
  - **Montaje etiquetado por idioma**: monta múltiples idiomas simultáneamente mediante `--db ja:PATH` / `--db en:PATH` con enrutamiento automático según el idioma de la consulta.
  - **Base superpuesta (`PostLearning` / `INJECT`)**: capa `.loope` ligera y escribible que añade nuevos nodos y enlaces cruzados al instante sin modificar las bases de solo lectura.
- **Recorrido de grafos sin Top-K (`GraphEngine`)**:
  1. Determina candidatos iniciales mediante índice de características `O(log M)` y enrutamiento ICF de 2 niveles.
  2. Itera `DripStages` dentro del presupuesto `L-par`, recorriendo únicamente aristas de la partición, vecindad física y enlaces cruzados del overlay.
  3. Reevalúa candidatos frente al vector fijo `anchor_vector` y al vector dinámico `current_vector` usando `G-par` (adherencia temática) y `E-par` (energía expresiva) para decidir `Emit`, `Finish` o `Break`.
  4. Lee el texto desde disco de forma diferida solo para los nodos emitidos (`Emit`).
- **Puerta de seguridad integrada**: incorpora una puerta de seguridad de fallo seguro (fail-closed) en las rutas de inferencia, compilación e inyección.

### Inicio rápido

Ejecuta `cargo run --bin loope-gui -- --port 8787` y abre `http://127.0.0.1:8787`. Sin rutas de bases de datos, la interfaz crea una base de demostración. `import` convierte los conjuntos de datos compatibles a JSQNL, `supervise` genera JSQNL con un modelo supervisor y `calibrate` ajusta el perfil del compilador. Las consultas normales utilizan las bases montadas.

```sh
# Ejecutar pruebas y ejemplo de alcanzabilidad
cargo test --offline --all-targets
cargo run --offline --example reachability

# Compilar una base de solo lectura (PreLearning)
cargo run --release --bin loope-compile -- build \
  --output knowledge-256d.loope \
  --dim 256 \
  /path/to/dataset.jsqnl

# Inyectar dinámicamente en una base superpuesta (PostLearning / INJECT)
cargo run --release --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "Nota" \
  --body "Conocimiento añadido al overlay sin modificar las bases principales." \
  --cross-link knowledge-256d:0

# Consultar múltiples bases sin escaneo Top-K
cargo run --release --bin loope-compile -- query \
  --db en:knowledge-256d.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "volcano magma"

# Inspeccionar metadatos del encabezado bajo demanda
cargo run --release --bin loope-compile -- info knowledge-256d.loope

# Iniciar la interfaz Web (servidor HTTP con biblioteca estándar de Rust)
cargo run --release --bin loope-gui -- --port 8787 \
  --db en:knowledge-256d.loope \
  --overlay overlay.loope
```

### Módulos

| Módulo | Función |
| --- | --- |
| [`src/core.rs`](../../src/core.rs) | `LoopE`, `LoopDecision` (`Continue` / `Emit` / `Finish` / `Return` / `Break`), `SequenceExit` |
| [`src/parameters.rs`](../../src/parameters.rs) | `EPar` (entero con paso de 0.001), `GPar` (`0..=10`), `LPar` (entero decimal de precisión arbitraria) |
| [`src/learning.rs`](../../src/learning.rs) | Traits `PreLearning` y `PostLearning` |
| [`src/knowledge.rs`](../../src/knowledge.rs) | `KnowledgeRecord`, `LoopeDb`, `LoopeCodec`, `cosine_similarity`, `normalize_f32` |
| [`src/drip.rs`](../../src/drip.rs) | `AttentionDrip`, `DripStages`, `ReevaluationPolicy`, `emotion_alignment` |
| [`src/inference.rs`](../../src/inference.rs) | `DripVectorState` (`anchor_vector` fijo + `current_vector` evolutivo), `Inference` |
| [`src/compiler.rs`](../../src/compiler.rs) | Compilador `LOOPEB03`, `BinaryGraphDb` bajo demanda, `MemoryBank` multibase, `BinaryPreLearner`, `OverlayPostLearner` |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | Enrutamiento ICF de 2 niveles y motor de inferencia multibase sin Top-K (`GraphEngine`) |
| [`src/safety.rs`](../../src/safety.rs) | Puerta de seguridad integrada de fallo seguro (fail-closed) |
| [`src/teacher.rs`](../../src/teacher.rs) | Soporte de calibración iterativa del compilador (`CompilerProfile`) |

## Licencia

LoopE se distribuye bajo la [licencia MIT](../../LICENSE).
