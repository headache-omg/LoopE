# LoopE

[English](../../README.md) · [日本語](../ja/README.md) · [繁體中文](../zh-Hant/README.md) · [Français](../fr/README.md) · Español · [Русский](../ru/README.md)

**LoopE (Loop Elevation)** es un motor de inferencia de memoria en grafos en Rust puro, sin GPU, sin Softmax y sin escaneo Top-K exhaustivo. Combina bases binarias `LOOPEB04` bajo demanda, un **pipeline Drip de 3 etapas (`Attention-Drip v2` + `Bamboo-Drip` + `Espresso-Drip`)**, sesiones multiturno `DripSession` (`chat`), overlays atómicos (`INJECT`) y una **puerta de seguridad fail-closed encadenada de 256 etapas** en el montaje y cada etapa Drip.

### Diseño central

- **Dimensión vectorial compartida `D`**: todas las bases montadas comparten una resolución `f32` sin cuantizar configurable `D` (por defecto `256D`).
- **Montaje multibase (`LOOPEB04` + Overlay atómico)**:
  - **Base de solo lectura (`PreLearning`)**: binarios `LOOPEB04` / `LOOPEB03` (compatibles con `LOOPEB02`) con encabezado autodescriptivo de 192B, postings ponderados de 6B, vectores `[Key|Value]` adyacentes, categorías equilibradas (`<= 8,192`) y metadatos de polaridad DI integrados.
  - **Enrutamiento ICF por base y montaje multilingüe**: cuotas independientes por base (`--db ja:PATH` / `--db en:PATH` / `--db any:PATH`) y `Break` inmediato cuando falta evidencia.
  - **Overlay escribible (`PostLearning` / `INJECT`)**: actualización transaccional con reversión automática en memoria si falla el guardado en disco.
- **Pipeline Drip de 3 etapas (`GraphEngine` / `DripSession`)**:
  1. **Attention-Drip v2**: separación Q/K/V, puerta no-Softmax de 4 cabezas (tema / intención / polaridad DI / `E-par`), verificación cruzada local `k <= 16` y recorrido multisalto por cobertura residual.
  2. **Bamboo-Drip**: enlace de números y unidades sobre nodos `@BAMBOO_V1`, aritmética exacta en CPU con explicación paso a paso y destilación autoverificada desde GSM8K (`distill-bamboo`).
  3. **Espresso-Drip**: revectorización por oración de evidencia multinodo, deduplicación, alineación al orden de la consulta y síntesis determinista.
- **Puerta de seguridad encadenada de 256 etapas**: aplicada en `Compile`, `Inject`, `Mount`, `Query`, `DripV2`, `Bamboo`, `Espresso` y `Emit` mediante pruebas criptográficas encadenadas (`DripGateProof`) y canario de integridad en tiempo de ejecución.

### Inicio rápido

```sh
cargo test --offline --all-targets
cargo run --release --bin loope-compile -- build --format v4 --output knowledge-v4.loope --dim 256 /path/to/dataset.jsqnl
cargo run --release --bin loope-compile -- distill-bamboo --output bamboo.jsqnl --gsm8k /path/to/gsm8k_train.jsonl
cargo run --release --bin loope-compile -- build --format v4 --output bamboo-v4.loope --dim 256 bamboo.jsqnl
cargo run --release --bin loope-compile -- chat --db en:knowledge-v4.loope --db any:bamboo-v4.loope
cargo run --release --bin loope-gui -- --port 8787 --db en:knowledge-v4.loope --overlay overlay.loope
```

### Módulos

| Módulo | Función |
| --- | --- |
| [`src/core.rs`](../../src/core.rs) | `LoopE`, `LoopDecision`, `SequenceExit` |
| [`src/parameters.rs`](../../src/parameters.rs) | `EPar`, `GPar`, `LPar` |
| [`src/learning.rs`](../../src/learning.rs) | Traits `PreLearning` y `PostLearning` |
| [`src/knowledge.rs`](../../src/knowledge.rs) | `KnowledgeRecord`, `LoopeDb`, `cosine_similarity`, `normalize_f32` |
| [`src/drip.rs`](../../src/drip.rs) | `AttentionDrip`, `DripStages`, `ReevaluationPolicy` |
| [`src/drip_v2.rs`](../../src/drip_v2.rs) | Attention-Drip v2 (Q/K/V, 4 cabezas no-Softmax, cobertura residual) |
| [`src/bamboo_drip.rs`](../../src/bamboo_drip.rs) | Bamboo-Drip (`@BAMBOO_V1`, evaluador exacto en CPU, `distill-bamboo`) |
| [`src/espresso_drip.rs`](../../src/espresso_drip.rs) | Espresso-Drip (síntesis determinista por oración) |
| [`src/format_v4.rs`](../../src/format_v4.rs) | Formato `LOOPEB04` (192B, postings 6B, DI integrado, payloads compactos) |
| [`src/learn_opt.rs`](../../src/learn_opt.rs) | Separación título/cuerpo, stemming determinista y sinónimos con protección DI |
| [`src/lexicon.rs`](../../src/lexicon.rs) | Cargador binario ligero de léxicos |
| [`src/polarity.rs`](../../src/polarity.rs) | Observación de polaridad DI y negación (opcional [`src/polarity_unidic.rs`](../../src/polarity_unidic.rs)) |
| [`src/inference.rs`](../../src/inference.rs) | `DripVectorState`, `Inference` |
| [`src/compiler.rs`](../../src/compiler.rs) | Compilador `LOOPEB04`/`LOOPEB03`, `BinaryGraphDb` bajo demanda, `MemoryBank` con sello de 256 etapas |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | Motor multibase `GraphEngine` y `DripSession` |
| [`src/safety.rs`](../../src/safety.rs) | Puerta de seguridad de 256 etapas, `DripGateProof` y canario de integridad |
| [`src/teacher.rs`](../../src/teacher.rs) | Calibración y supervisión (`CompilerProfile`, `supervise`) |

## Licencia

LoopE se distribuye bajo la [licencia MIT](../../LICENSE).
