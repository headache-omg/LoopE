# LoopE

English · [日本語](docs/ja/README.md) · [繁體中文](docs/zh-Hant/README.md) · [Français](docs/fr/README.md) · [Español](docs/es/README.md) · [Русский](docs/ru/README.md)

**LoopE (Loop Elevation)** is a graph-memory inference engine written in Rust. It runs on the CPU and answers from records stored in `.loope` files, using conditional iteration instead of Softmax or a full Top-K scan. With `LOOPEB04` databases, a query passes through a **3-stage Drip pipeline**: `Attention-Drip v2` finds evidence, `Bamboo-Drip` calculates, and `Espresso-Drip` condenses. When the evidence or a required number is missing, LoopE returns `Break` instead of guessing.

## Quick Start

Install Git and a current stable Rust toolchain with Cargo. The first build may need network access to fetch the locked dependencies.

```sh
git clone https://github.com/headache-omg/LoopE.git
cd LoopE
cargo run --release --locked --bin loope-gui -- --port 8787
```

1. Open [the local demo](http://127.0.0.1:8787) on the same machine. The server listens on `127.0.0.1` only.
2. Enter `LoopE とは何ですか？` ("What is LoopE?") and click **Run Drip**. The demo records and part of the UI are in Japanese.
3. Check **Drip Step Trace** and **Visited Nodes (Lazy Seek)** to see the decisions and records behind the answer.

Press Ctrl+C to stop the server. If port 8787 is in use, pass another port. The demo holds two in-memory records and uses the earlier Attention-Drip path. To try the 3-stage pipeline, [build your own memory](#build-and-query-your-own-memory).

## Architecture

```mermaid
flowchart TD
    Source["JSQNL source"] --> Build["build (PreLearning)"]
    Build --> Base["Read-only base DBs"]
    Notes["New records and cross-links"] --> Inject["inject (PostLearning)"]
    Inject --> Overlay["Writable overlay DB"]
    Base --> Mount["MemoryBank: mount audit"]
    Overlay --> Mount
    Query["CLI / chat / Web GUI"] --> Gate["256-stage query gate"]
    Gate -->|Block| Stop["Break"]
    Gate -->|Allow| Route["Language and category routing"]
    Mount --> Route
    Route -->|not enough evidence| Stop
    Route -->|LOOPEB04| V2["1. Attention-Drip v2"]
    Route -->|no LOOPEB04| V1["Attention-Drip"]
    V2 --> Bamboo["2. Bamboo-Drip<br/>method nodes only"]
    Bamboo -->|missing number| Stop
    Bamboo --> Espresso["3. Espresso-Drip<br/>two or more nodes"]
    Espresso --> Emit["256-stage output check"]
    V1 --> Emit
    Emit --> Result["Answer and Drip trace"]
    Emit -->|Block| Stop
```

### Core Design

- **One shared dimension `D`**: all mounted databases use the same number of unquantized `f32` dimensions. The default is 256 and the valid range is 1 to 65,536.
- **Base and overlay databases**:
  - **Base (`PreLearning`)**: read-only files compiled from JSQNL. Nodes, vectors, edges and text are read from disk on demand. `LOOPEB04` has a 192-byte self-describing header, 6-byte weighted postings and adjacent `[Key|Value]` vectors. `LOOPEB03` and `LOOPEB02` can also be mounted.
  - **Overlay (`PostLearning` / `INJECT`)**: a writable `.loope` file for new records and links to base records. Base files stay unchanged, and a failed save leaves the in-memory state as it was.
- **Routing**: feature indexes and two-level categories narrow the search. With several `LOOPEB04` databases mounted, each one keeps its own share of the candidates.
- **Language tags**: mount with `ja:`, `en:` or `any:`. Detection uses the script only: kana or Chinese characters select `ja`, ASCII letters select `en`, and anything else searches every database. Use `any:` for databases in other languages.
- **3-stage Drip pipeline** (runs when at least one database eligible for the query is `LOOPEB04`):
  1. **Attention-Drip v2** compares up to 16 local candidates using separate query, key and value vectors and four heads: topic, intent, DI polarity and `E-par` style. It then follows the parts of the query that are still uncovered. The polarity head needs a lexicon set through `LOOPE_POLARITY`.
  2. **Bamboo-Drip** binds numbers and units from the query to a stored `@BAMBOO_V1` method, then runs deterministic `f64` arithmetic and explains the steps.
  3. **Espresso-Drip** selects sentences from two or more nodes, removes repetition and follows the order of the query. It adds only fixed connecting phrases.
- **256-stage safety gate**: a deterministic, rule-based filter for harmful content that covers `Compile`, `Inject`, `Mount`, `Query`, `DripV2`, `Bamboo`, `Espresso` and `Emit`. A blocked or incomplete check stops that step. `DripGateProof` links the mount, query and Drip checks to catch skipped stages. It is an integrity check, not cryptographic protection. The mount audit samples up to 24 records in large databases.

### Parameters

| Parameter | CLI default | Meaning |
| --- | --- | --- |
| `--epar` | `3.5` | Preferred expressive intensity, `0` to `10` in steps of `0.001` |
| `--gpar` | `8.0` | How strongly to stay on the original topic, `0` to `10` |
| `--lpar` | `6` | Iteration budget, a decimal integer of any size |
| `--hops` | `4` | Upper limit on nodes followed within the `L-par` budget |
| `--threshold` | `0.25` | Similarity threshold, `0` to `1` |

## How it relates to other approaches

| Approach | Typical mechanism | Where LoopE differs or overlaps |
| --- | --- | --- |
| Transformer | Self-attention mixes token representations using learned weights. | LoopE iterates over stored graph records without Softmax or learned neural weights. It does not generate free-form text, so comparing answer quality needs a task both can support. |
| Retrieval-augmented generation (RAG) | Retrieves external evidence and passes it to a generator. | LoopE also retrieves external evidence, but builds the answer from stored text, calculation templates and fixed connecting phrases. |
| Graph search and reasoning | Follows relations using a search algorithm or inference rules. | LoopE follows edges, nearby records and cross-links, guided by the uncovered parts of the query and limited by `L-par`. |

## Reproduce the benchmarks

```sh
cargo test --locked --all-targets
cargo run --release --locked --example reachability
cargo run --release --locked --example graph_query_bench
```

- [Reachability](examples/reachability.rs) runs five small directed graphs with iteration limits of 1 and 4, including a dead end, a cycle and a goal beyond the limit.
- [Graph query benchmark](examples/graph_query_bench.rs) mounts two one-record `LOOPEB03` databases and checks two known queries and one unmatched query. After 50 warm-up rounds, it times 1,000 rounds of all three. Build, mount and HTTP time are excluded.

On Linux, this measures the peak memory of the benchmark process, including database compilation and mounting:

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

Measured on x86-64 Linux in release mode with rustc 1.99.1 at revision `0bb6e4b`:

| Workload | Result |
| --- | --- |
| Full test suite | **56 / 56 passed** |
| Reachability | The direct goal took 1 evaluation. The 3-hop goal took 3 and needed limit 4. The other three cases returned `None`. |
| Graph queries (3,000 timed) | **p50 48.73 µs**, **p95 71.95 µs** |
| Peak process memory (RSS) | **18,092 KiB** |

These timings cover very small `LOOPEB03` databases. They do not measure the 3-stage pipeline, large databases or answer quality.

## Build and query your own memory

JSQNL holds one JSON record per line. Lines starting with `--` are comments. Save this example as `dataset.jsqnl`:

```json
{"external_id":1,"kind":"Concept","category":"geology","title":"Volcano","prompt":"What is a volcano?","body":"A volcano is an opening in the crust where magma reaches the surface."}
{"external_id":2,"kind":"Concept","category":"biology","title":"Photosynthesis","prompt":"What is photosynthesis?","body":"Photosynthesis is how plants turn light into chemical energy."}
```

**1. Build a base database.** Pass `--format v4`, because the default is `LOOPEB03`, which does not start the 3-stage pipeline.

```sh
cargo run --release --locked --bin loope-compile -- build \
  --format v4 --dim 256 --output knowledge-v4.loope dataset.jsqnl
```

**2. Build a calculation database.** This writes 28 built-in formulas in Japanese and English. Add `--gsm8k /path/to/gsm8k_train.jsonl` to extract more methods from GSM8K. Only methods that reproduce the original answer are kept.

```sh
cargo run --release --locked --bin loope-compile -- distill-bamboo --output bamboo.jsqnl
cargo run --release --locked --bin loope-compile -- build \
  --format v4 --dim 256 --output bamboo-v4.loope bamboo.jsqnl
```

**3. Add a record to an overlay.** `--cross-link` takes the mounted database name and a node ID.

```sh
cargo run --release --locked --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "Note" \
  --body "Knowledge appended to the overlay DB without modifying base DBs." \
  --cross-link knowledge-v4:0
```

**4. Run one query.** The result is JSON with the answer, the trace and timings.

```sh
cargo run --release --locked --bin loope-compile -- query \
  --db en:knowledge-v4.loope \
  --db any:bamboo-v4.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "volcano magma"
```

**5. Chat.** Try `What is the area of a circle with radius 5?`. Without the radius, it returns `Break`. The session remembers the last topic and calculation. `/reset` clears it and `/exit` quits.

```sh
cargo run --release --locked --bin loope-compile -- chat \
  --db en:knowledge-v4.loope \
  --db any:bamboo-v4.loope
```

**6. Inspect a file or open the Web GUI.**

```sh
cargo run --release --locked --bin loope-compile -- info knowledge-v4.loope
cargo run --release --locked --bin loope-gui -- --port 8787 \
  --db en:knowledge-v4.loope \
  --overlay overlay.loope
```

Other commands:

- `import` converts `simpleqa`, `gsm8k`, `mmmlu`, `bpo`, `deepsearchqa`, `aqua`, `frontierscience`, `wmt24pp` and `longwriter` datasets to JSQNL.
- `supervise` labels records, and `calibrate` tunes a compiler profile. Both need an OpenAI-compatible model server, at `127.0.0.1:1234` by default.

## Modules

| Module | Role |
| --- | --- |
| [`src/core.rs`](src/core.rs) | `LoopE` loop control, `LoopDecision` (`Continue` / `Emit` / `Finish` / `Return` / `Break`), `SequenceExit` |
| [`src/parameters.rs`](src/parameters.rs) | `EPar`, `GPar`, `LPar` |
| [`src/learning.rs`](src/learning.rs) | `PreLearning` and `PostLearning` traits |
| [`src/knowledge.rs`](src/knowledge.rs) | `KnowledgeRecord`, `LoopeDb`, `LoopeCodec`, vector helpers |
| [`src/inference.rs`](src/inference.rs) | `Inference` and `DripVectorState` (fixed anchor vector and evolving current vector) |
| [`src/drip.rs`](src/drip.rs) | `AttentionDrip`, `DripStages`, `ReevaluationPolicy` |
| [`src/drip_v2.rs`](src/drip_v2.rs) | Attention-Drip v2: Q/K/V scoring, four heads, uncovered-query tracking |
| [`src/bamboo_drip.rs`](src/bamboo_drip.rs) | Bamboo-Drip: number binding, arithmetic evaluator, built-in formulas, GSM8K extraction |
| [`src/espresso_drip.rs`](src/espresso_drip.rs) | Espresso-Drip: sentence selection and deterministic synthesis |
| [`src/compiler.rs`](src/compiler.rs) | Database compiler, on-demand `BinaryGraphDb`, `MemoryBank` with mount audit and overlays |
| [`src/format_v4.rs`](src/format_v4.rs) | `LOOPEB04` layout, weighted postings, compact payloads |
| [`src/graph_engine.rs`](src/graph_engine.rs) | `GraphEngine` and multi-turn `DripSession` |
| [`src/safety.rs`](src/safety.rs) | 256-stage safety gate, `SafetySeal`, `DripGateProof`, self-check |
| [`src/learn_opt.rs`](src/learn_opt.rs) | Optional indexing settings: heading/body split, stemming, synonym expansion |
| [`src/lexicon.rs`](src/lexicon.rs) | Experimental vocabulary-map loader (`LOOPE_LEXICON`) |
| [`src/polarity.rs`](src/polarity.rs) | Experimental DI polarity and negation checks (`LOOPE_POLARITY`) |
| [`src/polarity_unidic.rs`](src/polarity_unidic.rs) | Japanese tokenizer for polarity checks (`--features unidic`) |
| [`src/teacher.rs`](src/teacher.rs) | Record labeling and compiler calibration with a local model |

## License

LoopE is available under the [MIT License](LICENSE).
