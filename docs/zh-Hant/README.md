# LoopE

[English](../../README.md) · [日本語](../ja/README.md) · 繁體中文 · [Français](../fr/README.md) · [Español](../es/README.md) · [Русский](../ru/README.md)

**LoopE（Loop Elevation）** 是一個以純 Rust 開發的 AI 推論與圖譜記憶架構，核心為基於 Attention-Drip 的條件式反覆運算，並將知識儲存於外部 `.loope` 資料庫。不依賴 Self-Attention 或全量暴力 Top-K 掃描，致力於實現 **低記憶體、低功耗、高速** 的推論與學習分離架構。

### 核心設計

- **以維度 `D` 作為效能規格**：所有掛載資料庫共享統一的非量化 `f32` 向量維度 `D`（預設 `256D`，可指定任意正整數），不因資料集數量而拼接膨脹維度。
- **多 `.loope` 資料庫掛載（基底記憶庫 ＋ 附加記憶庫）**：
  - **基底記憶庫（`PreLearning`）**：由 `.jsqnl` 等來源預先編譯而成的唯讀 `LOOPEB03` 二進位檔案（向下相容 `LOOPEB02`）。啟動時僅讀取精簡檔頭與樞紐表，節點、向量、分類重心、邊、索引與本文內容皆採隨選讀取（on-demand）。
  - **雙層分類分區與 ICF 先行路由**：編譯時依主分類與子分類將節點實體連續排列於 `[node_start, node_end)` 區間；推論時透過逆分類頻率（ICF）與分類重心縮小搜尋範圍，若依據不足則立即回傳 `Break`。
  - **語言標籤掛載**：支援透過 `--db ja:PATH` / `--db en:PATH` 同時掛載多語系資料庫，並依查詢語言自動路由。
  - **附加記憶庫（`PostLearning` / `INJECT`）**：輕量級可寫入 `.loope` 覆寫層（Overlay），無須修改唯讀基底資料庫即可即時新增節點與跨庫連結，並於推論時同步跨庫查詢。
- **非 Top-K 圖譜探索（`GraphEngine`）**：
  1. 透過 `O(log M)` 特徵索引與雙層 ICF 路由決定入口候選節點。
  2. `LoopE` 在 `L-par` 步數上限內反覆執行 `DripStages`，僅於目標分區內探索關聯邊、實體鄰近視窗與跨庫連結。
  3. 針對固定的 `anchor_vector` 與動態更新的 `current_vector`，結合 `G-par`（主題黏著度）與 `E-par`（表達能量）重新評估，決定 `Emit`、`Finish` 或 `Break`。
  4. 僅對最終確定輸出（`Emit`）的節點進行延遲磁碟讀取。
- **內建安全閘道**：於推論、編譯與注入路徑中內建失效安全（fail-closed）閘道機制。

### 快速開始

執行 `cargo run --bin loope-gui -- --port 8787` 並開啟 `http://127.0.0.1:8787`。未指定資料庫時，介面會建立示範資料庫。`import` 將支援的資料集轉為 JSQNL，`supervise` 產生教師模型監督的 JSQNL，`calibrate` 調整編譯器設定檔。一般查詢使用已掛載的資料庫。

```sh
# 執行測試與可達性範例
cargo test --offline --all-targets
cargo run --offline --example reachability

# 編譯唯讀基底記憶庫 (PreLearning)
cargo run --release --bin loope-compile -- build \
  --output knowledge-256d.loope \
  --dim 256 \
  /path/to/dataset.jsqnl

# 動態注入附加記憶庫 (PostLearning / INJECT)
cargo run --release --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "筆記" \
  --body "在不修改基底資料庫的情況下即時新增至附加記憶庫的知識。" \
  --cross-link knowledge-256d:0

# 多庫掛載非 Top-K 查詢
cargo run --release --bin loope-compile -- query \
  --db en:knowledge-256d.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "volcano magma"

# 檢視檔頭中繼資料
cargo run --release --bin loope-compile -- info knowledge-256d.loope

# 啟動 Web GUI（純 Rust 標準函式庫 HTTP 伺服器）
cargo run --release --bin loope-gui -- --port 8787 \
  --db en:knowledge-256d.loope \
  --overlay overlay.loope
```

### 模組架構

| 模組 | 職責 |
| --- | --- |
| [`src/core.rs`](../../src/core.rs) | `LoopE`、`LoopDecision`（`Continue` / `Emit` / `Finish` / `Return` / `Break`）、`SequenceExit` |
| [`src/parameters.rs`](../../src/parameters.rs) | `EPar`（0.001 精度整數）、`GPar`（`0..=10`）、`LPar`（任意精度十進位整數） |
| [`src/learning.rs`](../../src/learning.rs) | `PreLearning` 與 `PostLearning` 介面 |
| [`src/knowledge.rs`](../../src/knowledge.rs) | `KnowledgeRecord`、`LoopeDb`、`LoopeCodec`、`cosine_similarity`、`normalize_f32` |
| [`src/drip.rs`](../../src/drip.rs) | `AttentionDrip`、`DripStages`、`ReevaluationPolicy`、`emotion_alignment` |
| [`src/inference.rs`](../../src/inference.rs) | `DripVectorState`（固定 `anchor_vector` ＋ 動態 `current_vector`）、`Inference` |
| [`src/compiler.rs`](../../src/compiler.rs) | `LOOPEB03` 編譯器、隨選 `BinaryGraphDb`、多庫 `MemoryBank`、`BinaryPreLearner`、`OverlayPostLearner` |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | 雙層 ICF 路由與非 Top-K 多庫跨庫推論引擎 `GraphEngine` |
| [`src/safety.rs`](../../src/safety.rs) | 內建失效安全閘道 |
| [`src/teacher.rs`](../../src/teacher.rs) | 外部教師模型反覆校準支援模組（`CompilerProfile`） |

## 授權

LoopE 採用 [MIT 授權](../../LICENSE)。
