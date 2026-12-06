# LoopE

[English](../../README.md) · [日本語](../ja/README.md) · 繁體中文 · [Français](../fr/README.md) · [Español](../es/README.md) · [Русский](../ru/README.md)

**LoopE（Loop Elevation）** 是一個以純 Rust 開發、零 GPU 的圖譜記憶推論架構，結合隨選 `LOOPEB04` 二進位圖譜資料庫、**三段式 Drip 管線（`Attention-Drip v2` + `Bamboo-Drip` + `Espresso-Drip`）**、多輪對話 `DripSession`（`chat`），以及跨 Mount 與全 Drip 層的 **256 階段失效安全連鎖閘道**。

### 核心設計

- **以維度 `D` 作為效能規格**：所有掛載資料庫共享統一的非量化 `f32` 向量維度 `D`（預設 `256D`，可指定任意正整數）。
- **多 `.loope` 資料庫掛載（`LOOPEB04` 基底記憶庫 ＋ 原子覆寫層）**：
  - **基底記憶庫（`PreLearning`）**：唯讀 `LOOPEB04` / `LOOPEB03` 檔案（相容 `LOOPEB02`），具備 192B 自描述檔頭、統一 6B 加權倒排索引、相鄰 `[Key|Value]` 向量、均衡分類上限（`<= 8,192`）與內嵌 DI 極性中繼資料，全程隨選讀取。
  - **雙層分類分區與 per-DB ICF 路由**：各掛載庫擁有獨立分母與分類配額，證據不足時立即回傳 `Break`。
  - **語言標籤掛載**：透過 `--db ja:PATH` / `--db en:PATH` / `--db any:PATH` 同時掛載多語資料庫並自動路由。
  - **附加記憶庫（`PostLearning` / `INJECT`）**：可寫入 `.loope` 覆寫層，支援磁碟存檔失敗時自動記憶體回滾。
- **三段式 Drip 推論管線（`GraphEngine` / `DripSession`）**：
  1. **Attention-Drip v2**：Q/K/V 分離、結構化 4 頭非 Softmax 閘道、局部 `k <= 16` 交叉驗證與殘差覆蓋多跳探索。
  2. **Bamboo-Drip**：從查詢抽取數值與單位綁定至 `@BAMBOO_V1` 手法節點，以純 Rust CPU 精確運算並輸出步驟說明（支援 `distill-bamboo` 從 GSM8K 自動蒸餾）。
  3. **Espresso-Drip**：將多節點證據於句子層級重新向量化，依查詢順序去重並決定論式凝縮。
- **256 階段失效安全連鎖閘道**：於 `Compile` / `Inject` / `Mount` / `Query` / `DripV2` / `Bamboo` / `Espresso` / `Emit` 全鏈路強制執行密碼學連鎖證明（`DripGateProof`）與執行期自我檢測金絲雀。

### 快速開始

```sh
cargo test --offline --all-targets
cargo run --release --bin loope-compile -- build --format v4 --output knowledge-v4.loope --dim 256 /path/to/dataset.jsqnl
cargo run --release --bin loope-compile -- distill-bamboo --output bamboo.jsqnl --gsm8k /path/to/gsm8k_train.jsonl
cargo run --release --bin loope-compile -- build --format v4 --output bamboo-v4.loope --dim 256 bamboo.jsqnl
cargo run --release --bin loope-compile -- chat --db en:knowledge-v4.loope --db any:bamboo-v4.loope
cargo run --release --bin loope-gui -- --port 8787 --db en:knowledge-v4.loope --overlay overlay.loope
```

### 模組架構

| 模組 | 職責 |
| --- | --- |
| [`src/core.rs`](../../src/core.rs) | `LoopE`、`LoopDecision`、`SequenceExit` |
| [`src/parameters.rs`](../../src/parameters.rs) | `EPar`、`GPar`、`LPar` |
| [`src/learning.rs`](../../src/learning.rs) | `PreLearning` 與 `PostLearning` 介面 |
| [`src/knowledge.rs`](../../src/knowledge.rs) | `KnowledgeRecord`、`LoopeDb`、`cosine_similarity`、`normalize_f32` |
| [`src/drip.rs`](../../src/drip.rs) | `AttentionDrip`、`DripStages`、`ReevaluationPolicy` |
| [`src/drip_v2.rs`](../../src/drip_v2.rs) | Attention-Drip v2（Q/K/V 分離、4 頭非 Softmax 閘道、殘差覆蓋） |
| [`src/bamboo_drip.rs`](../../src/bamboo_drip.rs) | Bamboo-Drip（`@BAMBOO_V1` CPU 精確計算與 GSM8K 自動蒸餾） |
| [`src/espresso_drip.rs`](../../src/espresso_drip.rs) | Espresso-Drip（句子重向量化與多節點決定論式統合） |
| [`src/format_v4.rs`](../../src/format_v4.rs) | `LOOPEB04` 192B 檔頭、6B 加權索引、內嵌 DI 與精簡酬載 |
| [`src/learn_opt.rs`](../../src/learn_opt.rs) | 標題/本文分離、詞幹還原與 DI 保護同義詞展開 |
| [`src/lexicon.rs`](../../src/lexicon.rs) | 輕量二進位詞典載入器 |
| [`src/polarity.rs`](../../src/polarity.rs) | DI 極性與否定觀測（可選 [`src/polarity_unidic.rs`](../../src/polarity_unidic.rs)） |
| [`src/inference.rs`](../../src/inference.rs) | `DripVectorState`、`Inference` |
| [`src/compiler.rs`](../../src/compiler.rs) | `LOOPEB04` / `LOOPEB03` 編譯器、隨選 `BinaryGraphDb`、256 階段掛載稽核 `MemoryBank` |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | 多庫三段式推論引擎 `GraphEngine` 與 `DripSession` |
| [`src/safety.rs`](../../src/safety.rs) | 256 階段失效安全連鎖閘道、`DripGateProof` 與自我檢測金絲雀 |
| [`src/teacher.rs`](../../src/teacher.rs) | 外部教師校準與監督（`CompilerProfile`、`supervise`） |

## 授權

LoopE 採用 [MIT 授權](../../LICENSE)。
