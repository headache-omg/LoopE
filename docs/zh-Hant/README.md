# LoopE

[English](../../README.md) · [日本語](../ja/README.md) · 繁體中文 · [Français](../fr/README.md) · [Español](../es/README.md) · [Русский](../ru/README.md)

**LoopE（Loop Elevation）** 是以 Rust 撰寫的圖譜記憶推論引擎。它只需 CPU，以條件式迭代取代 Softmax 與完整的 Top-K 掃描，並根據 `.loope` 檔案中的紀錄作答。使用 `LOOPEB04` 資料庫時，查詢會經過**三段式 Drip 管線**：`Attention-Drip v2` 尋找證據，`Bamboo-Drip` 負責計算，`Espresso-Drip` 濃縮內容。若缺少證據或必要數值，LoopE 會回傳 `Break`，不會猜測答案。

## 快速開始

請先安裝 Git，以及包含 Cargo 的最新穩定版 Rust。首次建置時，可能需要網路連線以下載鎖定版本的相依套件。

```sh
git clone https://github.com/headache-omg/LoopE.git
cd LoopE
cargo run --release --locked --bin loope-gui -- --port 8787
```

1. 在同一台電腦開啟[本機示範](http://127.0.0.1:8787)。伺服器只監聽 `127.0.0.1`。
2. 輸入 `LoopE とは何ですか？`（「LoopE 是什麼？」），然後按下 **Run Drip**。示範紀錄與部分介面為日文。
3. 查看 **Drip Step Trace** 與 **Visited Nodes (Lazy Seek)**，了解答案背後的判斷與紀錄。

按 Ctrl+C 可停止伺服器。若 8787 連接埠已被占用，請指定其他連接埠。示範只有兩筆記憶體內紀錄，使用較早的 Attention-Drip 路徑。若要試用三段式管線，請[建立自己的記憶庫](#建立並查詢自己的記憶庫)。

## 架構

```mermaid
flowchart TD
    Source["JSQNL 來源"] --> Build["build (PreLearning)"]
    Build --> Base["唯讀基底資料庫"]
    Notes["新紀錄與交叉連結"] --> Inject["inject (PostLearning)"]
    Inject --> Overlay["可寫入的附加資料庫"]
    Base --> Mount["MemoryBank: 掛載稽核"]
    Overlay --> Mount
    Query["CLI / chat / Web GUI"] --> Gate["256 階段查詢檢查"]
    Gate -->|Block| Stop["Break"]
    Gate -->|Allow| Route["語言與分類路由"]
    Mount --> Route
    Route -->|證據不足| Stop
    Route -->|LOOPEB04| V2["1. Attention-Drip v2"]
    Route -->|沒有 LOOPEB04| V1["Attention-Drip"]
    V2 --> Bamboo["2. Bamboo-Drip<br/>僅限計算方法節點"]
    Bamboo -->|缺少數值| Stop
    Bamboo --> Espresso["3. Espresso-Drip<br/>兩個以上節點"]
    Espresso --> Emit["256 階段輸出檢查"]
    V1 --> Emit
    Emit --> Result["答案與 Drip 追蹤"]
    Emit -->|Block| Stop
```

### 核心設計

- **共用維度 `D`**：所有已掛載的資料庫都使用相同維度的非量化 `f32` 向量。預設為 256，有效範圍為 1 至 65,536。
- **基底與附加資料庫**：
  - **基底（`PreLearning`）**：由 JSQNL 編譯而成的唯讀檔案。節點、向量、邊與文字都會視需要從磁碟讀取。`LOOPEB04` 具備 192 位元組的自描述檔頭、6 位元組的加權倒排項目，以及相鄰的 `[Key|Value]` 向量。也可以掛載 `LOOPEB03` 與 `LOOPEB02`。
  - **附加（`PostLearning` / `INJECT`）**：可寫入的 `.loope` 檔案，用來存放新紀錄與指向基底紀錄的連結。基底檔案不會變更；若儲存失敗，記憶體中的狀態也會維持原樣。
- **路由**：以特徵索引與兩層分類縮小搜尋範圍。掛載多個 `LOOPEB04` 資料庫時，每個資料庫都有自己的候選名額。
- **語言標籤**：以 `ja:`、`en:` 或 `any:` 掛載。系統只依文字種類判斷語言：假名或漢字視為 `ja`，ASCII 字母視為 `en`，其他文字則搜尋所有資料庫。**中文查詢會被判定為 `ja`，因此中文資料庫請使用 `any:`。**
- **三段式 Drip 管線**（適用於該查詢的資料庫中至少有一個是 `LOOPEB04` 時執行）：
  1. **Attention-Drip v2**：分開使用 Query、Key 與 Value 向量，以主題、意圖、DI 極性與 `E-par` 風格四個頭比較最多 16 個局部候選，再繼續尋找查詢中尚未涵蓋的部分。極性頭需要透過 `LOOPE_POLARITY` 指定詞典。
  2. **Bamboo-Drip**：將查詢中的數值與單位套入已儲存的 `@BAMBOO_V1` 方法，以確定性的 `f64` 運算求解並說明步驟。
  3. **Espresso-Drip**：從兩個以上的節點挑選句子、去除重複，並依查詢順序排列。只會加入固定的連接語。
- **256 階段安全閘門**：以確定性規則檢查有害內容，涵蓋 `Compile`、`Inject`、`Mount`、`Query`、`DripV2`、`Bamboo`、`Espresso` 與 `Emit`。若內容遭封鎖或檢查未完成，該步驟就會停止。`DripGateProof` 會串連掛載、查詢與各段 Drip 的檢查，以偵測遭略過的階段。這是完整性檢查，並非密碼學保護。對於大型資料庫，掛載稽核最多抽查 24 筆紀錄。

### 參數

| 參數 | CLI 預設值 | 意義 |
| --- | --- | --- |
| `--epar` | `3.5` | 偏好的情感表達強度，`0` 至 `10`，間隔 `0.001` |
| `--gpar` | `8.0` | 維持原始主題的程度，`0` 至 `10` |
| `--lpar` | `6` | 迭代上限，不限位數的十進位整數 |
| `--hops` | `4` | 在 `L-par` 範圍內追蹤的節點數上限 |
| `--threshold` | `0.25` | 相似度門檻，`0` 至 `1` |

## 與其他方法的關係

| 方法 | 常見機制 | 與 LoopE 的異同 |
| --- | --- | --- |
| Transformer | 使用學習所得的權重，以自注意力混合詞元表示。 | LoopE 不使用 Softmax 或學習所得的神經網路權重，而是在已儲存的圖譜紀錄上迭代。它不會自由生成文字，因此比較答案品質時，需要雙方都能處理的任務。 |
| 檢索增強生成（RAG） | 檢索外部證據，再交給生成模型。 | LoopE 同樣會檢索外部證據，但答案由已儲存的文字、計算範本與固定連接語組成。 |
| 圖搜尋與推理 | 以搜尋演算法或推論規則追蹤關係。 | LoopE 依據查詢中尚未涵蓋的部分，在 `L-par` 限制內追蹤邊、鄰近紀錄與交叉連結。 |

## 重現基準測試

```sh
cargo test --locked --all-targets
cargo run --release --locked --example reachability
cargo run --release --locked --example graph_query_bench
```

- [可達性測試](../../examples/reachability.rs)以迭代上限 1 與 4 執行五個小型有向圖，包含死路、循環，以及超出上限的目標。
- [圖譜查詢基準測試](../../examples/graph_query_bench.rs)會掛載兩個各含一筆紀錄的 `LOOPEB03` 資料庫，並驗證兩個已知查詢與一個無相符結果的查詢。暖機 50 輪後，測量三個查詢各 1,000 輪。結果不含建置、掛載與 HTTP 時間。

在 Linux 上，以下命令可測量基準測試程序的記憶體峰值，包含資料庫編譯與掛載：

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

### 結果

以下數據於 x86-64 Linux、release 模式、rustc 1.99.1、版本 `0bb6e4b` 測得：

| 項目 | 結果 |
| --- | --- |
| 完整測試 | **56 / 56 通過** |
| 可達性 | 直接目標需 1 次評估；三步目標需 3 次評估，且上限須為 4。其餘三例回傳 `None`。 |
| 圖譜查詢（計時 3,000 次） | **p50 48.73 µs**、**p95 71.95 µs** |
| 程序記憶體峰值（RSS） | **18,092 KiB** |

這些時間只涵蓋非常小的 `LOOPEB03` 資料庫，並未測量三段式管線、大型資料庫或答案品質。

## 建立並查詢自己的記憶庫

JSQNL 每行存放一筆 JSON 紀錄，以 `--` 開頭的行是註解。請將以下範例存成 `dataset.jsqnl`：

```json
{"external_id":1,"kind":"Concept","category":"geology","title":"Volcano","prompt":"What is a volcano?","body":"A volcano is an opening in the crust where magma reaches the surface."}
{"external_id":2,"kind":"Concept","category":"biology","title":"Photosynthesis","prompt":"What is photosynthesis?","body":"Photosynthesis is how plants turn light into chemical energy."}
```

**1. 建立基底資料庫。** 請指定 `--format v4`，因為預設的 `LOOPEB03` 不會啟動三段式管線。

```sh
cargo run --release --locked --bin loope-compile -- build \
  --format v4 --dim 256 --output knowledge-v4.loope dataset.jsqnl
```

**2. 建立計算資料庫。** 此命令會輸出 28 個日文與英文的內建公式。加上 `--gsm8k /path/to/gsm8k_train.jsonl` 可從 GSM8K 擷取更多方法，但只保留能重現原始答案的方法。

```sh
cargo run --release --locked --bin loope-compile -- distill-bamboo --output bamboo.jsqnl
cargo run --release --locked --bin loope-compile -- build \
  --format v4 --dim 256 --output bamboo-v4.loope bamboo.jsqnl
```

**3. 將紀錄加入附加資料庫。** `--cross-link` 需指定掛載時的資料庫名稱與節點 ID。

```sh
cargo run --release --locked --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "Note" \
  --body "Knowledge appended to the overlay DB without modifying base DBs." \
  --cross-link knowledge-v4:0
```

**4. 執行單次查詢。** 結果為 JSON，包含答案、追蹤與耗時。

```sh
cargo run --release --locked --bin loope-compile -- query \
  --db en:knowledge-v4.loope \
  --db any:bamboo-v4.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "volcano magma"
```

**5. 對話。** 試著輸入 `What is the area of a circle with radius 5?`。若未提供半徑，則會回傳 `Break`。對話會記住上一個主題與計算；`/reset` 可清除，`/exit` 可離開。

```sh
cargo run --release --locked --bin loope-compile -- chat \
  --db en:knowledge-v4.loope \
  --db any:bamboo-v4.loope
```

**6. 檢視檔案資訊或開啟 Web GUI。**

```sh
cargo run --release --locked --bin loope-compile -- info knowledge-v4.loope
cargo run --release --locked --bin loope-gui -- --port 8787 \
  --db en:knowledge-v4.loope \
  --overlay overlay.loope
```

其他命令：

- `import` 可將 `simpleqa`、`gsm8k`、`mmmlu`、`bpo`、`deepsearchqa`、`aqua`、`frontierscience`、`wmt24pp` 與 `longwriter` 資料集轉換為 JSQNL。
- `supervise` 為紀錄加上標籤，`calibrate` 調整編譯器設定檔。兩者都需要相容 OpenAI API 的模型伺服器，預設位址為 `127.0.0.1:1234`。

## 模組

| 模組 | 職責 |
| --- | --- |
| [`src/core.rs`](../../src/core.rs) | `LoopE` 迭代控制、`LoopDecision`（`Continue` / `Emit` / `Finish` / `Return` / `Break`）、`SequenceExit` |
| [`src/parameters.rs`](../../src/parameters.rs) | `EPar`、`GPar`、`LPar` |
| [`src/learning.rs`](../../src/learning.rs) | `PreLearning` 與 `PostLearning` trait |
| [`src/knowledge.rs`](../../src/knowledge.rs) | `KnowledgeRecord`、`LoopeDb`、`LoopeCodec`、向量輔助函式 |
| [`src/inference.rs`](../../src/inference.rs) | `Inference` 與 `DripVectorState`（固定的錨點向量與持續更新的目前向量） |
| [`src/drip.rs`](../../src/drip.rs) | `AttentionDrip`、`DripStages`、`ReevaluationPolicy` |
| [`src/drip_v2.rs`](../../src/drip_v2.rs) | Attention-Drip v2：Q/K/V 評分、四個頭、追蹤查詢未涵蓋的部分 |
| [`src/bamboo_drip.rs`](../../src/bamboo_drip.rs) | Bamboo-Drip：數值綁定、算術求值器、內建公式、GSM8K 擷取 |
| [`src/espresso_drip.rs`](../../src/espresso_drip.rs) | Espresso-Drip：句子挑選與確定性整合 |
| [`src/compiler.rs`](../../src/compiler.rs) | 資料庫編譯器、隨選讀取的 `BinaryGraphDb`、具掛載稽核與附加資料庫的 `MemoryBank` |
| [`src/format_v4.rs`](../../src/format_v4.rs) | `LOOPEB04` 結構、加權倒排項目、精簡酬載 |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | `GraphEngine` 與多輪對話的 `DripSession` |
| [`src/safety.rs`](../../src/safety.rs) | 256 階段安全閘門、`SafetySeal`、`DripGateProof`、自我檢測 |
| [`src/learn_opt.rs`](../../src/learn_opt.rs) | 選用的索引設定：標題與本文分離、詞幹處理、同義詞展開 |
| [`src/lexicon.rs`](../../src/lexicon.rs) | 實驗性詞彙地圖載入器（`LOOPE_LEXICON`） |
| [`src/polarity.rs`](../../src/polarity.rs) | 實驗性 DI 極性與否定檢查（`LOOPE_POLARITY`） |
| [`src/polarity_unidic.rs`](../../src/polarity_unidic.rs) | 用於極性檢查的日文斷詞器（`--features unidic`） |
| [`src/teacher.rs`](../../src/teacher.rs) | 使用本機模型標記紀錄並校準編譯器 |

## 授權

LoopE 採用 [MIT 授權](../../LICENSE)。
