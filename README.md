# LoopE

English · [日本語](docs/ja/README.md) · [繁體中文](docs/zh-Hant/README.md) · [Français](docs/fr/README.md) · [Español](docs/es/README.md) · [Русский](docs/ru/README.md)

**LoopE (Loop Elevation)** is a pure-Rust AI inference and graph-memory architecture built around conditional iteration (Attention-Drip) and external `.loope` databases. Without Self-Attention or brute-force Top-K scans, it separates inference from learning for **low-memory, low-power, high-speed** execution.

### Core Design

- **Dimension `D` as the Performance Standard**: All mounted databases share a configurable unquantized `f32` vector resolution `D` (default `256D`, any positive integer) rather than concatenating dimensions per asset.
- **Multi-DB Mounting (Base Memory + Overlay Memory)**:
  - **Base DB (`PreLearning`)**: Read-only `LOOPEB03` binaries (backward-compatible with `LOOPEB02`) pre-compiled from `.jsqnl` sources. Startup reads only a compact header and pivot table; nodes, vectors, category centroids, edges, indices, and payloads are fetched on demand.
  - **2-Level Category Partitioning & ICF Pre-Routing**: Nodes are physically grouped into contiguous `[node_start, node_end)` ranges per major/minor category. Queries pre-route via Inverse Category Frequency (ICF) and category centroids, immediately returning `Break` when evidence is insufficient.
  - **Language-Tagged Mounts**: Mount multilingual DBs simultaneously via `--db ja:PATH` / `--db en:PATH` with automatic query-language routing.
  - **Overlay DB (`PostLearning` / `INJECT`)**: Lightweight writable `.loope` overlay that appends new nodes and cross-links immediately without modifying read-only base DBs.
- **Non-Top-K Graph Traversal (`GraphEngine`)**:
  1. Locate entry candidates via `O(log M)` feature-index lookup and 2-level ICF routing across mounted DBs.
  2. Iterate `DripStages` within the `L-par` budget, traversing only partition-local relation edges, physical locality windows, and overlay cross-links.
  3. Re-evaluate candidates against a fixed `anchor_vector` and evolving `current_vector` using `G-par` (topic stickiness) and `E-par` (expressive energy) to choose `Emit`, `Finish`, or `Break`.
  4. Lazy-seek text payloads from disk only for emitted nodes.
- **Built-in Safety Gate**: Includes a built-in fail-closed safety gate integrated across inference, compilation, and injection paths.

### Quick Start

To try a query before preparing a dataset, run `cargo run --bin loope-gui -- --port 8787` and open `http://127.0.0.1:8787`. With no database paths the GUI builds demo memory. For your own data, `import` converts supported datasets to JSQNL. `supervise` produces teacher-supervised JSQNL, while `calibrate` tunes a compiler profile. Ordinary graph queries use the mounted databases.

```sh
# Run tests and reachability example
cargo test --offline --all-targets
cargo run --offline --example reachability

# Compile a read-only base DB (PreLearning)
cargo run --release --bin loope-compile -- build \
  --output knowledge-256d.loope \
  --dim 256 \
  /path/to/dataset.jsqnl

# Dynamically inject into a writable overlay DB (PostLearning / INJECT)
cargo run --release --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "Note" \
  --body "Knowledge appended to the overlay DB without modifying base DBs." \
  --cross-link knowledge-256d:0

# Query across mounted DBs without Top-K scanning
cargo run --release --bin loope-compile -- query \
  --db en:knowledge-256d.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "volcano magma"

# Inspect header metadata on demand
cargo run --release --bin loope-compile -- info knowledge-256d.loope

# Launch Web GUI (pure Rust stdlib HTTP server)
cargo run --release --bin loope-gui -- --port 8787 \
  --db en:knowledge-256d.loope \
  --overlay overlay.loope
```

### Modules

| Module | Role |
| --- | --- |
| [`src/core.rs`](src/core.rs) | `LoopE`, `LoopDecision` (`Continue` / `Emit` / `Finish` / `Return` / `Break`), `SequenceExit` |
| [`src/parameters.rs`](src/parameters.rs) | `EPar` (0.001-step integer), `GPar` (`0..=10`), `LPar` (arbitrary-precision decimal integer) |
| [`src/learning.rs`](src/learning.rs) | `PreLearning` and `PostLearning` traits |
| [`src/knowledge.rs`](src/knowledge.rs) | `KnowledgeRecord`, `LoopeDb`, `LoopeCodec`, `cosine_similarity`, `normalize_f32` |
| [`src/drip.rs`](src/drip.rs) | `AttentionDrip`, `DripStages`, `ReevaluationPolicy`, `emotion_alignment` |
| [`src/inference.rs`](src/inference.rs) | `DripVectorState` (fixed `anchor_vector` + evolving `current_vector`), `Inference` |
| [`src/compiler.rs`](src/compiler.rs) | `LOOPEB03` compiler, on-demand `BinaryGraphDb`, multi-DB `MemoryBank`, `BinaryPreLearner`, `OverlayPostLearner` |
| [`src/graph_engine.rs`](src/graph_engine.rs) | 2-level ICF routing & non-Top-K multi-DB inference engine (`GraphEngine`) |
| [`src/safety.rs`](src/safety.rs) | Built-in fail-closed safety gate |
| [`src/teacher.rs`](src/teacher.rs) | Iterative compiler calibration support (`CompilerProfile`) |

## License and attribution

LoopE is licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution and [ATTRIBUTION.md](ATTRIBUTION.md) for the additional offline redistribution permission and requested online credit. JSQNL is a separate project under its own license.
