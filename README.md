# LoopE

English · [日本語](docs/ja/README.md) · [繁體中文](docs/zh-Hant/README.md) · [Français](docs/fr/README.md) · [Español](docs/es/README.md) · [Русский](docs/ru/README.md)

**LoopE (Loop Elevation)** is a Rust engine for querying local graph memory. Use it to prototype a searchable knowledge base, inspect which records a query reached and how it got there, or add project-specific notes through a writable overlay while keeping your compiled base database read-only. The bundled browser demo lets you try a query and inspect its trace before preparing any data.

## Quick Start

Install a current stable Rust toolchain with Cargo and Git. Cargo may need network access on the first build to fetch the locked dependencies.

```sh
git clone https://github.com/headache-omg/LoopE.git
cd LoopE
cargo run --release --locked --bin loope-gui -- --port 8787
```

1. Open [the local demo](http://127.0.0.1:8787) on the machine running the command. With no database arguments, the server uses bundled in-memory records. The current demo includes Japanese text and UI labels.
2. Paste `LoopE とは何ですか？` into the query box and click **Run Drip**.
3. Check the **Drip Step Trace** and **Visited Nodes (Lazy Seek)** panels to see the decisions and records behind the response.

Press Ctrl+C in the terminal to stop the server. If port 8787 is in use, pass a different port and use it in the browser URL. For your own dataset, see [Build and query your own memory](#build-and-query-your-own-memory).

## Architecture

```mermaid
flowchart TD
    Source["JSQNL source"] --> Build["Compile / PreLearning"]
    Build --> Base["Read-only .loope base DB"]
    Notes["New records and cross-links"] --> Inject["Inject / PostLearning"]
    Inject --> Overlay["Writable overlay DB"]
    Base --> Bank["MemoryBank (shared vector dimension)"]
    Overlay --> Bank
    Bank --> Route["Language selection, ICF routing and feature-index lookup"]
    Query["CLI or Web GUI query"] --> Gate["Query safety gate"]
    Gate --> Route
    Gate --> Stop["Early Break"]
    Route --> Drip["Attention-Drip: re-evaluate local candidates"]
    Route --> Stop
    Drip -->|Emit and continue within budget| Drip
    Drip -->|Finish, Break or budget exhaustion| Fetch["Read emitted node payloads on demand"]
    Fetch --> Result["Result with status and trace"]
    Stop --> Result
```

### Core Design

- **Shared vector dimension `D`**: All mounted databases share a configurable unquantized `f32` vector resolution `D` (default `256D`, any positive integer) rather than concatenating dimensions per asset.
- **Multi-DB Mounting (Base Memory + Overlay Memory)**:
  - **Base DB (`PreLearning`)**: Read-only `LOOPEB04` / `LOOPEB03` binaries (backward-compatible with `LOOPEB02`) pre-compiled from `.jsqnl` sources. `LOOPEB04` adds a 192B self-describing header, unified 6B weighted postings, adjacent `[Key|Value]` vectors, balanced category caps (`<= 8,192`), and embedded DI polarity metadata while staying fully on-demand.
  - **2-Level Category Partitioning & Per-DB ICF Routing**: Guarantees independent denominators and category quotas per mounted DB so coarse DBs never starve fine-grained DBs, returning `Break` immediately when evidence is insufficient.
  - **Language-Tagged Mounts**: Mount multilingual DBs simultaneously via `--db ja:PATH` / `--db en:PATH` with automatic query-language routing.
  - **Overlay DB (`PostLearning` / `INJECT`)**: Lightweight writable `.loope` overlay that appends new nodes and cross-links immediately without modifying read-only base DBs.
- **3-Stage Drip Pipeline (`GraphEngine` / `DripSession`)**:
  1. **Attention-Drip v2**: Q/K/V separation, structured 4-head non-Softmax gate (topic / intent / DI polarity / `E-par`), local `k <= 16` candidate cross-check, and residual-coverage multi-hop traversal across heterogeneous DBs in milliseconds.
  2. **Bamboo-Drip**: Binds numbers and unit hints from queries into `@BAMBOO_V1` method nodes and executes exact CPU arithmetic + step-by-step explanations (fail-closed `Break` when required slots are missing). Includes `loope-compile distill-bamboo` for self-verified distillation from GSM8K.
  3. **Espresso-Drip**: Re-vectorizes narrowed multi-node evidence at sentence level for residual selection, deduplication, query-order alignment, and deterministic synthesis.
- **256-Stage Fail-Closed Interlocked Safety Gate**: Enforced end-to-end across `Compile`, `Inject`, `Mount`, `Query`, `DripV2`, `Bamboo`, `Espresso`, and `Emit` with chained cryptographic proofs (`DripGateProof`) and a runtime integrity canary.

## How it relates to other approaches

| Approach | Typical mechanism | Where LoopE differs or overlaps |
| --- | --- | --- |
| Transformer | Self-attention mixes token representations in a Transformer model. | LoopE uses graph records and conditional iteration without self-attention. Comparing answer quality requires a task and output format both systems can support. |
| Retrieval-augmented generation (RAG) | Retrieves external evidence and supplies it to a generator. Retriever implementations vary. | LoopE routes through external memory and assembles emitted payloads. A retrieval comparison can use the same corpus and score evidence IDs independently of generation. |
| Graph search and reasoning | Traverses relations using a traversal policy, search algorithm or inference rules. | LoopE also traverses a graph, with candidate selection informed by indexed features, categories, local neighborhoods and overlay links. A bounded graph walk is a useful baseline for shared reachability tasks. |

These approaches can overlap. The measurements below cover LoopE on a small fixture.

## Reproduce the benchmarks

```sh
cargo test --locked --all-targets
cargo run --release --locked --example reachability
cargo run --release --locked --example graph_query_bench
```

- [Reachability](examples/reachability.rs) runs the same five directed graph cases with iteration limits of 1 and 4. It reports the resulting token and the number of evaluations for each case, including a dead end, a cycle and a goal beyond the budget.
- [Graph query benchmark](examples/graph_query_bench.rs) compiles and mounts two one-record, language-tagged base databases at the default 256 dimensions. It checks the status and first emitted record ID for two known queries and checks for an empty `Break` on an unmatched query. It runs 50 warm-up rounds and 1,000 measured rounds of all three queries. It reports nearest-rank p50 and p95 wall-clock latency for `GraphEngine::run` in one process, including on-demand query reads and excluding build, mount, result assertions and HTTP overhead.

On Linux, use Python 3 to measure the benchmark process's peak RSS in KiB. This includes fixture compilation and mounting, warm-up and measured queries. It excludes Cargo and the Rust build.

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

### Results

One run on x86-64 Linux 7.3.5 (Intel Core i7-1165G7), with Rust 1.100.1 and the locked dependencies in release mode. Engine source revision `ff79fdd263a3b391f1a013e27bb3d196d5ce47fa`.

| Workload | Result |
| --- | --- |
| Reachability | The direct goal was reached in 1 evaluation with either limit. The three-hop goal was reached in 3 evaluations with limit 4 only. The dead end, cycle and five-hop goal returned no token with either limit. |
| Warm graph queries | All 3 fixtures matched their expected status and first record. Across 3,000 timed queries, p50 was 204.84 µs and p95 was 360.54 µs. |
| Peak benchmark process RSS | 17,764 KiB, including fixture setup. |
| Cold startup, larger-corpus quality and other-system baselines | Pending |

For a comparison run, publish the source revision, corpus and query fixtures, labeled evidence or answers, exact commands and configuration, hardware, OS, toolchain, and warm or cold cache procedure. Keep the corpus and query order fixed across systems, document how each system gets access to the corpus, and predefine the scoring rules. Report evidence recall and correct abstention for retrieval, an answer rubric for generation where applicable, and latency percentiles and peak RSS under the same test conditions. Record the compile or indexing cost separately.

## Build and query your own memory

Replace `/path/to/dataset.jsqnl` with your JSQNL source. The `import` subcommand converts supported datasets to JSQNL, `supervise` produces teacher-supervised JSQNL, and `calibrate` tunes a compiler profile. Ordinary graph queries use the mounted databases.

```sh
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

## Modules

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

## License

LoopE is available under the [MIT License](LICENSE).
