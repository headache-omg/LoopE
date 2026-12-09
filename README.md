# LoopE

English · [日本語](docs/ja/README.md) · [繁體中文](docs/zh-Hant/README.md) · [Français](docs/fr/README.md) · [Español](docs/es/README.md) · [Русский](docs/ru/README.md)

**LoopE (Loop Elevation)** is a pure-Rust, zero-GPU graph-memory inference engine built around conditional iteration without Softmax or brute-force Top-K scanning. It combines on-demand `LOOPEB04` binary graph databases, a **3-stage Drip pipeline (`Attention-Drip v2` + `Bamboo-Drip` + `Espresso-Drip`)**, multi-turn `DripSession` (`chat`), writable overlays (`INJECT`), and a **256-stage fail-closed interlocked safety gate** across Mount and every Drip stage.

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
    Source["JSQNL / GSM8K source"] --> Build["Compile / distill-bamboo (PreLearning)"]
    Build --> Base["Read-only LOOPEB04 / LOOPEB03 base DBs"]
    Notes["New records and cross-links"] --> Inject["Atomic Inject (PostLearning)"]
    Inject --> Overlay["Writable overlay DB"]
    Base --> Mount["MemoryBank Mount (256-stage audit & seal)"]
    Overlay --> Mount
    Query["CLI / chat / Web GUI query"] --> Gate["256-stage Query safety gate (DripGateProof)"]
    Gate --> Route["Language routing & per-DB 2-level ICF routing"]
    Gate --> Stop["Fail-closed Break"]
    Mount --> Route
    Route --> Drip["1. Attention-Drip v2 (Q/K/V, 4-head gate, residual k<=16)"]
    Route --> Stop
    Drip -->|Emit and continue within L-par| Drip
    Drip -->|Finish / budget| Fetch["On-demand payload seek"]
    Fetch --> Bamboo["2. Bamboo-Drip (CPU exact math + slot gate)"]
    Bamboo --> Espresso["3. Espresso-Drip (sentence re-vector synthesis)"]
    Espresso --> EmitGate["256-stage Emit verification"]
    EmitGate --> Result["Result with status & Drip trace"]
    EmitGate --> Stop
```

### Core Design

- **Shared vector dimension `D`**: All mounted databases share a configurable unquantized `f32` vector resolution `D` (default `256D`, any positive integer) rather than concatenating dimensions per asset.
- **Multi-DB Mounting (`LOOPEB04` Base Memory + Atomic Overlay Memory)**:
  - **Base DB (`PreLearning`)**: Read-only `LOOPEB04` / `LOOPEB03` binaries (backward-compatible with `LOOPEB02`) pre-compiled from `.jsqnl` sources. `LOOPEB04` adds a 192B self-describing header, unified 6B weighted postings, adjacent `[Key|Value]` vectors, balanced category caps (`<= 8,192`), and embedded DI polarity metadata while staying fully on-demand.
  - **2-Level Category Partitioning & Per-DB ICF Routing**: Guarantees independent denominators and category quotas per mounted DB so coarse DBs never starve fine-grained DBs, returning `Break` immediately when evidence is insufficient.
  - **Language-Tagged Mounts**: Mount multilingual DBs simultaneously via `--db ja:PATH` / `--db en:PATH` / `--db any:PATH` with automatic query-language routing.
  - **Overlay DB (`PostLearning` / `INJECT`)**: Lightweight writable `.loope` overlay that appends new nodes and cross-links transactionally (rolling back in-memory state if disk persistence fails) without modifying read-only base DBs.
- **3-Stage Drip Pipeline (`GraphEngine` / `DripSession`)**:
  1. **Attention-Drip v2**: Q/K/V separation, structured 4-head non-Softmax gate (topic / intent / DI polarity / `E-par`), local `k <= 16` candidate cross-check, and residual-coverage multi-hop traversal across heterogeneous DBs in milliseconds.
  2. **Bamboo-Drip**: Binds numbers and unit hints from queries into `@BAMBOO_V1` method nodes and executes exact CPU arithmetic + step-by-step explanations (fail-closed `Break` when required slots are missing). Includes `loope-compile distill-bamboo` for self-verified distillation from GSM8K.
  3. **Espresso-Drip**: Re-vectorizes narrowed multi-node evidence at sentence level for residual selection, deduplication, query-order alignment, and deterministic synthesis.
- **256-Stage Fail-Closed Interlocked Safety Gate**: Enforced end-to-end across `Compile`, `Inject`, `Mount`, `Query`, `DripV2`, `Bamboo`, `Espresso`, and `Emit` with chained cryptographic proofs (`DripGateProof`) and a runtime integrity canary.

## How it relates to other approaches

| Approach | Typical mechanism | Where LoopE differs or overlaps |
| --- | --- | --- |
| Transformer | Self-attention mixes token representations in a Transformer model. | LoopE uses graph records and conditional iteration (`Attention-Drip v2`) without Softmax or GPU weights. Comparing answer quality requires a task and output format both systems can support. |
| Retrieval-augmented generation (RAG) | Retrieves external evidence and supplies it to a generator. Retriever implementations vary. | LoopE routes through on-demand external memory, executes exact CPU methods (`Bamboo-Drip`), and deterministically synthesizes multi-node evidence (`Espresso-Drip`). |
| Graph search and reasoning | Traverses relations using a traversal policy, search algorithm or inference rules. | LoopE traverses a partitioned graph with Q/K/V residual coverage, category centroids, local neighborhoods, and overlay links under a strict `L-par` budget. |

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

Reproduced on x86-64 Linux in release mode at revision `d7c5d7f` (with the full 256-stage Mount/Drip safety interlock enabled and all 56 tests passing):

| Workload | Result |
| --- | --- |
| Full test suite (`cargo test --locked --all-targets`) | **56 / 56 passed**, 0 warnings (includes `LOOPEB04`, 3-stage Drip, `DripSession`, 256-stage safety gate, and atomic import/overlay regression tests). |
| Reachability (`--example reachability`) | Direct goal reached in 1 evaluation (limit 1 & 4); 3-hop goal reached in 3 evaluations (limit 4 only); dead end, cycle, and beyond-limit cases returned `None`. |
| Warm graph queries (`--example graph_query_bench`, 3,000 timed queries) | All 3 fixtures matched expected status and record ID: **p50 47.71 µs**, **p95 89.90 µs**. |
| Peak benchmark process RSS | **20,300 KiB**, including fixture compilation and mounting. |

## Build and query your own memory

Replace `/path/to/dataset.jsqnl` with your JSQNL source. The `import` subcommand atomically converts supported datasets (`simpleqa`, `gsm8k`, `mmmlu`, `bpo`, `deepsearchqa`, `aqua`, `frontierscience`, `wmt24pp`, `longwriter`) to JSQNL, `distill-bamboo` distills self-verified CPU arithmetic methods from GSM8K, `supervise` produces teacher-supervised JSQNL, and `calibrate` tunes a compiler profile.

```sh
# Compile a read-only LOOPEB04 base DB (PreLearning)
cargo run --release --bin loope-compile -- build \
  --format v4 \
  --output knowledge-v4.loope \
  --dim 256 \
  /path/to/dataset.jsqnl

# Distill & build a Bamboo-Drip CPU math method DB from GSM8K
cargo run --release --bin loope-compile -- distill-bamboo \
  --output bamboo.jsqnl \
  --gsm8k /path/to/gsm8k_train.jsonl
cargo run --release --bin loope-compile -- build \
  --format v4 --output bamboo-v4.loope --dim 256 bamboo.jsqnl

# Dynamically inject into a writable overlay DB (PostLearning / INJECT)
cargo run --release --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "Note" \
  --body "Knowledge appended to the overlay DB without modifying base DBs." \
  --cross-link knowledge-v4:0

# Query across mounted DBs without Top-K scanning
cargo run --release --bin loope-compile -- query \
  --db en:knowledge-v4.loope \
  --db any:bamboo-v4.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "volcano magma"

# Interactive multi-turn REPL (DripSession: Attention-Drip v2 + Bamboo-Drip + Espresso-Drip)
cargo run --release --bin loope-compile -- chat \
  --db en:knowledge-v4.loope \
  --db any:bamboo-v4.loope

# Inspect header metadata on demand
cargo run --release --bin loope-compile -- info knowledge-v4.loope

# Launch Web GUI (pure Rust stdlib HTTP server)
cargo run --release --bin loope-gui -- --port 8787 \
  --db en:knowledge-v4.loope \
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
| [`src/drip_v2.rs`](src/drip_v2.rs) | Attention-Drip v2 (Q/K/V separation, 4-head non-Softmax gate, residual coverage, local `k <= 16` cross-check) |
| [`src/bamboo_drip.rs`](src/bamboo_drip.rs) | Bamboo-Drip (`@BAMBOO_V1` method DB, pure-Rust safe CPU evaluator, unit slot binding, GSM8K distiller) |
| [`src/espresso_drip.rs`](src/espresso_drip.rs) | Espresso-Drip (sentence re-vectorization, residual selection, query-order alignment, deterministic synthesis) |
| [`src/format_v4.rs`](src/format_v4.rs) | `LOOPEB04` 192B self-describing header, unified 6B weighted postings, embedded DI, compact payloads |
| [`src/learn_opt.rs`](src/learn_opt.rs) | Learning optimizations (head/body split, deterministic stemming, DI-guarded compile-time synonym expansion) |
| [`src/lexicon.rs`](src/lexicon.rs) | Compact binary lexicon loader for polarity/synonym tables |
| [`src/polarity.rs`](src/polarity.rs) | DI polarity & negation observation (`--features unidic` optional via [`src/polarity_unidic.rs`](src/polarity_unidic.rs)) |
| [`src/inference.rs`](src/inference.rs) | `DripVectorState` (fixed `anchor_vector` + evolving `current_vector`), `Inference` |
| [`src/compiler.rs`](src/compiler.rs) | `LOOPEB04` / `LOOPEB03` compiler, on-demand `BinaryGraphDb`, atomic overlay `MemoryBank` with 256-stage mount seal |
| [`src/graph_engine.rs`](src/graph_engine.rs) | Multi-DB 3-stage Drip inference engine (`GraphEngine`) and multi-turn `DripSession` |
| [`src/safety.rs`](src/safety.rs) | 256-stage fail-closed interlocked safety gate, `DripGateProof`, and runtime self-check canary |
| [`src/teacher.rs`](src/teacher.rs) | Iterative compiler calibration & teacher supervision (`CompilerProfile`, `supervise`) |

## License

LoopE is available under the [MIT License](LICENSE).
