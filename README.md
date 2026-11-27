# LoopE

<p align="center">
  <a href="#日本語">日本語</a> ·
  <a href="#english">English</a> ·
  <a href="#繁體中文">繁體中文</a> ·
  <a href="#français">Français</a> ·
  <a href="#español">Español</a> ·
  <a href="#русский">Русский</a>
</p>

---

## 日本語

**LoopE（Loop Elevation）** は、Attention-Drip による条件付き反復を中核とし、外部 `.loope` DB に知識を保持する純粋 Rust の AI 推論・記憶アーキテクチャです。Self-Attention や全件総当たり Top-K を使わず、**省メモリ・省電力・高速** な推論と学習の分離を目指します。

### コア設計

- **性能規格は次元数 `D`**: アセット数で次元を連結せず、全マウント DB で共通の表現解像度 `D`（既定 `256D`、任意の正整数、`f32` 非量子化）を使用します。
- **複数 `.loope` マウント（既存記憶 DB ＋ 追加記憶 DB）**:
  - **既存記憶 DB（`PreLearning`）**: `.jsqnl` 等から事前コンパイルした読み取り専用の `LOOPEB03` ファイル群（`LOOPEB02` 後方互換）。起動時は軽量ヘッダとピボット表のみを読み、ノード・ベクトル・カテゴリ重心・エッジ・索引・ペイロードをすべてオンデマンド参照します。
  - **2 階層カテゴリパーティション & ICF 先行ルーティング**: コンパイル時に大分類・小分類ごとの連続領域 `[node_start, node_end)` へ物理配置し、推論時は逆カテゴリ頻度（ICF）と重心で対象パーティションを絞り込みます。根拠不足時は即座に `Break` します。
  - **言語タグ付きマウント**: `--db ja:PATH` / `--db en:PATH` で複数言語の DB を同時マウントし、クエリ言語に応じて自動ルーティングできます。
  - **追加記憶 DB（`PostLearning` / `INJECT`）**: 書き込み可能な軽量 `.loope` オーバーレイ。巨大な既存記憶 DB を書き換えずに新規ノードやクロスリンクを即時追記し、横断参照します。
- **非 Top-K グラフ探索（`GraphEngine`）**:
  1. 全マウント DB に対する `O(log M)` 特徴索引と 2 階層 ICF ルーティングでエントリ候補を決定。
  2. `LoopE` が `L-par` の枠内で `DripStages` を反復し、選択パーティション内の関連エッジ・物理近接配置・クロスリンクのみを局所探索。
  3. 固定の `anchor_vector` と反復更新される `current_vector` に対し、`G-par`（話題固執度）と `E-par`（表現エネルギー）で再評価し、`Emit` / `Finish` / `Break` を選択。
  4. 本文ペイロードは確定（`Emit`）したノードだけ遅延シークで読み込み。
- **組み込み安全ゲート**: コア推論・コンパイル・注入経路に組み込みのフェイルクローズ安全ゲートを備えています。

### クイックスタート

```sh
# テストと到達判定実験
cargo test --offline --all-targets
cargo run --offline --example reachability

# 既存記憶 DB のコンパイル (PreLearning)
cargo run --release --bin loope-compile -- build \
  --output knowledge-256d.loope \
  --dim 256 \
  /path/to/dataset.jsqnl

# 追加記憶 DB への動的注入 (PostLearning / INJECT)
cargo run --release --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "メモ" \
  --body "既存記憶DBを書き換えずに追記した知識。" \
  --cross-link knowledge-256d:0

# 複数 DB マウントでの非 Top-K クエリ
cargo run --release --bin loope-compile -- query \
  --db ja:knowledge-256d.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "富士山 火山"

# ヘッダ検査（オンデマンド）
cargo run --release --bin loope-compile -- info knowledge-256d.loope

# Web GUI（純粋 Rust 標準ライブラリ HTTP サーバ）
cargo run --release --bin loope-gui -- --port 8787 \
  --db ja:knowledge-256d.loope \
  --overlay overlay.loope
```

### モジュール構成

| モジュール | 役割 |
| --- | --- |
| [`src/core.rs`](src/core.rs) | `LoopE`・`LoopDecision`（`Continue` / `Emit` / `Finish` / `Return` / `Break`）・`SequenceExit` |
| [`src/parameters.rs`](src/parameters.rs) | `EPar`（0.001 刻み整数）・`GPar`（0..=10）・`LPar`（任意精度 10 進整数） |
| [`src/learning.rs`](src/learning.rs) | `PreLearning`・`PostLearning` トレイト |
| [`src/knowledge.rs`](src/knowledge.rs) | `KnowledgeRecord`・`LoopeDb`・`LoopeCodec`・`cosine_similarity`・`normalize_f32` |
| [`src/drip.rs`](src/drip.rs) | `AttentionDrip`・`DripStages`・`ReevaluationPolicy`・`emotion_alignment` |
| [`src/inference.rs`](src/inference.rs) | `DripVectorState`（固定 `anchor_vector`＋可変 `current_vector`）・`Inference` |
| [`src/compiler.rs`](src/compiler.rs) | `LOOPEB03` コンパイラ・オンデマンド `BinaryGraphDb`・複数マウント `MemoryBank`・`BinaryPreLearner`・`OverlayPostLearner` |
| [`src/graph_engine.rs`](src/graph_engine.rs) | 2 階層 ICF ルーティング & 非 Top-K 複数 DB 横断推論エンジン `GraphEngine` |
| [`src/safety.rs`](src/safety.rs) | 組み込みフェイルクローズ安全ゲート |
| [`src/teacher.rs`](src/teacher.rs) | 外部教師モデルとの反復校正（`CompilerProfile`）支援モジュール |

---

## English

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

---

## 繁體中文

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
| [`src/core.rs`](src/core.rs) | `LoopE`、`LoopDecision`（`Continue` / `Emit` / `Finish` / `Return` / `Break`）、`SequenceExit` |
| [`src/parameters.rs`](src/parameters.rs) | `EPar`（0.001 精度整數）、`GPar`（`0..=10`）、`LPar`（任意精度十進位整數） |
| [`src/learning.rs`](src/learning.rs) | `PreLearning` 與 `PostLearning` 介面 |
| [`src/knowledge.rs`](src/knowledge.rs) | `KnowledgeRecord`、`LoopeDb`、`LoopeCodec`、`cosine_similarity`、`normalize_f32` |
| [`src/drip.rs`](src/drip.rs) | `AttentionDrip`、`DripStages`、`ReevaluationPolicy`、`emotion_alignment` |
| [`src/inference.rs`](src/inference.rs) | `DripVectorState`（固定 `anchor_vector` ＋ 動態 `current_vector`）、`Inference` |
| [`src/compiler.rs`](src/compiler.rs) | `LOOPEB03` 編譯器、隨選 `BinaryGraphDb`、多庫 `MemoryBank`、`BinaryPreLearner`、`OverlayPostLearner` |
| [`src/graph_engine.rs`](src/graph_engine.rs) | 雙層 ICF 路由與非 Top-K 多庫跨庫推論引擎 `GraphEngine` |
| [`src/safety.rs`](src/safety.rs) | 內建失效安全閘道 |
| [`src/teacher.rs`](src/teacher.rs) | 外部教師模型反覆校準支援模組（`CompilerProfile`） |

---

## Français

**LoopE (Loop Elevation)** est une architecture d'inférence IA et de mémoire en graphe entièrement écrite en Rust, articulée autour de l'itération conditionnelle (Attention-Drip) et de bases de données externes `.loope`. Sans Self-Attention ni balayage Top-K exhaustif, elle sépare l'inférence de l'apprentissage pour offrir une exécution **rapide, économe en mémoire et basse consommation**.

### Architecture de base

- **La dimension `D` comme norme de performance** : toutes les bases montées partagent une résolution vectorielle `f32` non quantifiée configurable `D` (par défaut `256D`, tout entier positif), sans concaténer les dimensions selon le nombre de sources.
- **Montage multi-bases (Mémoire de base + Mémoire additionnelle)** :
  - **Base de lecture seule (`PreLearning`)** : fichiers binaires `LOOPEB03` précompilés (rétrocompatibles `LOOPEB02`) depuis des sources `.jsqnl`. Au démarrage, seuls l'en-tête et la table pivot sont chargés ; nœuds, vecteurs, centroïdes, arêtes, index et contenus sont lus à la demande.
  - **Partitionnement hiérarchique à 2 niveaux & routage ICF** : les nœuds sont stockés dans des plages contiguës `[node_start, node_end)` par catégorie principale/secondaire. Le routage par fréquence inverse de catégorie (ICF) et centroïdes réduit immédiatement l'espace de recherche et renvoie `Break` en cas de preuves insuffisantes.
  - **Montage balisé par langue** : montez plusieurs langues simultanément via `--db ja:PATH` / `--db en:PATH` avec routage automatique selon la langue de la requête.
  - **Base additionnelle (`PostLearning` / `INJECT`)** : couche `.loope` légère et inscriptible permettant d'ajouter immédiatement des nœuds et des liens croisés sans modifier les bases de lecture seule.
- **Exploration de graphe sans Top-K (`GraphEngine`)** :
  1. Sélection des candidats d'entrée via recherche d'index en `O(log M)` et routage ICF à 2 niveaux.
  2. Itération de `DripStages` dans le budget `L-par`, en ne parcourant que les arêtes de la partition, le voisinage physique et les liens croisés.
  3. Réévaluation face au vecteur fixe `anchor_vector` et au vecteur évolutif `current_vector` selon `G-par` (adhérence au sujet) et `E-par` (énergie expressive) pour choisir `Emit`, `Finish` ou `Break`.
  4. Lecture différée sur disque uniquement pour les nœuds effectivement émis (`Emit`).
- **Garde de sécurité intégrée** : intègre une garde de sécurité à sûreté intégrée (fail-closed) sur les chemins d'inférence, de compilation et d'injection.

### Démarrage rapide

```sh
# Exécuter les tests et l'exemple d'atteignabilité
cargo test --offline --all-targets
cargo run --offline --example reachability

# Compiler une base de connaissances en lecture seule (PreLearning)
cargo run --release --bin loope-compile -- build \
  --output knowledge-256d.loope \
  --dim 256 \
  /path/to/dataset.jsqnl

# Injecter dynamiquement dans une base additionnelle (PostLearning / INJECT)
cargo run --release --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "Note" \
  --body "Connaissance ajoutée à l'overlay sans modifier la base principale." \
  --cross-link knowledge-256d:0

# Interroger plusieurs bases sans balayage Top-K
cargo run --release --bin loope-compile -- query \
  --db en:knowledge-256d.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "volcano magma"

# Inspecter l'en-tête à la demande
cargo run --release --bin loope-compile -- info knowledge-256d.loope

# Lancer l'interface Web (serveur HTTP en bibliothèque standard Rust)
cargo run --release --bin loope-gui -- --port 8787 \
  --db en:knowledge-256d.loope \
  --overlay overlay.loope
```

### Structure des modules

| Module | Rôle |
| --- | --- |
| [`src/core.rs`](src/core.rs) | `LoopE`, `LoopDecision` (`Continue` / `Emit` / `Finish` / `Return` / `Break`), `SequenceExit` |
| [`src/parameters.rs`](src/parameters.rs) | `EPar` (entier au pas de 0,001), `GPar` (`0..=10`), `LPar` (entier décimal en précision arbitraire) |
| [`src/learning.rs`](src/learning.rs) | Traits `PreLearning` et `PostLearning` |
| [`src/knowledge.rs`](src/knowledge.rs) | `KnowledgeRecord`, `LoopeDb`, `LoopeCodec`, `cosine_similarity`, `normalize_f32` |
| [`src/drip.rs`](src/drip.rs) | `AttentionDrip`, `DripStages`, `ReevaluationPolicy`, `emotion_alignment` |
| [`src/inference.rs`](src/inference.rs) | `DripVectorState` (`anchor_vector` fixe + `current_vector` évolutif), `Inference` |
| [`src/compiler.rs`](src/compiler.rs) | Compilateur `LOOPEB03`, `BinaryGraphDb` à la demande, `MemoryBank` multi-bases, `BinaryPreLearner`, `OverlayPostLearner` |
| [`src/graph_engine.rs`](src/graph_engine.rs) | Routage ICF à 2 niveaux et moteur d'inférence multi-bases sans Top-K (`GraphEngine`) |
| [`src/safety.rs`](src/safety.rs) | Garde de sécurité intégrée à sûreté intégrée (fail-closed) |
| [`src/teacher.rs`](src/teacher.rs) | Calibration itérative du compilateur (`CompilerProfile`) |

---

## Español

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
| [`src/core.rs`](src/core.rs) | `LoopE`, `LoopDecision` (`Continue` / `Emit` / `Finish` / `Return` / `Break`), `SequenceExit` |
| [`src/parameters.rs`](src/parameters.rs) | `EPar` (entero con paso de 0.001), `GPar` (`0..=10`), `LPar` (entero decimal de precisión arbitraria) |
| [`src/learning.rs`](src/learning.rs) | Traits `PreLearning` y `PostLearning` |
| [`src/knowledge.rs`](src/knowledge.rs) | `KnowledgeRecord`, `LoopeDb`, `LoopeCodec`, `cosine_similarity`, `normalize_f32` |
| [`src/drip.rs`](src/drip.rs) | `AttentionDrip`, `DripStages`, `ReevaluationPolicy`, `emotion_alignment` |
| [`src/inference.rs`](src/inference.rs) | `DripVectorState` (`anchor_vector` fijo + `current_vector` evolutivo), `Inference` |
| [`src/compiler.rs`](src/compiler.rs) | Compilador `LOOPEB03`, `BinaryGraphDb` bajo demanda, `MemoryBank` multibase, `BinaryPreLearner`, `OverlayPostLearner` |
| [`src/graph_engine.rs`](src/graph_engine.rs) | Enrutamiento ICF de 2 niveles y motor de inferencia multibase sin Top-K (`GraphEngine`) |
| [`src/safety.rs`](src/safety.rs) | Puerta de seguridad integrada de fallo seguro (fail-closed) |
| [`src/teacher.rs`](src/teacher.rs) | Soporte de calibración iterativa del compilador (`CompilerProfile`) |

---

## Русский

**LoopE (Loop Elevation)** — это архитектура ИИ-вывода и графовой памяти на чистом Rust, основанная на условных итерациях (Attention-Drip) и внешних базах данных `.loope`. Без Self-Attention и полного перебора Top-K она разделяет вывод и обучение, обеспечивая **малое потребление памяти, низкое энергопотребление и высокую скорость работы**.

### Ключевая архитектура

- **Размерность `D` как стандарт производительности**: все подключённые базы используют единую настраиваемую размерность неквантованных векторов `f32` `D` (по умолчанию `256D`, любое положительное целое), без конкатенации размерностей по числу источников.
- **Подключение нескольких баз `.loope` (основная память + дополнительный оверлей)**:
  - **Основная БД (`PreLearning`)**: предкомпилированные бинарные файлы `LOOPEB03` только для чтения (с обратной совместимостью с `LOOPEB02`), собираемые из `.jsqnl`. При запуске читаются только компактный заголовок и таблица смещений; узлы, векторы, центроиды категорий, рёбра, индексы и тексты загружаются по требованию.
  - **Двухуровневое партиционирование категорий и ICF-маршрутизация**: узлы физически размещаются в непрерывных диапазонах `[node_start, node_end)` по основным и подкатегориям. Маршрутизация по обратной частоте категорий (ICF) и центроидам сужает область поиска и сразу возвращает `Break` при недостатке оснований.
  - **Языковые теги при монтировании**: одновременное подключение баз на разных языках через `--db ja:PATH` / `--db en:PATH` с автоматическим выбором по языку запроса.
  - **Дополнительная БД (`PostLearning` / `INJECT`)**: лёгкий записываемый `.loope`-оверлей, позволяющий мгновенно добавлять новые узлы и перекрёстные связи без изменения основных баз.
- **Графовый поиск без Top-K (`GraphEngine`)**:
  1. Поиск входных кандидатов по индексу признаков за `O(log M)` с двухуровневой ICF-маршрутизацией.
  2. Итеративное выполнение `DripStages` в пределах бюджета `L-par` с обходом только рёбер выбранной партиции, физического соседства и перекрёстных ссылок оверлея.
  3. Переоценка кандидатов относительно фиксированного `anchor_vector` и обновляемого `current_vector` с учётом `G-par` (удержание темы) и `E-par` (выразительная энергия) для выбора `Emit`, `Finish` или `Break`.
  4. Отложенное чтение текстового содержимого с диска только для итоговых (`Emit`) узлов.
- **Встроенный шлюз безопасности**: встроенный отказобезопасный (fail-closed) шлюз безопасности на путях вывода, компиляции и инъекции.

### Быстрый старт

```sh
# Запуск тестов и примера достижимости
cargo test --offline --all-targets
cargo run --offline --example reachability

# Компиляция основной БД только для чтения (PreLearning)
cargo run --release --bin loope-compile -- build \
  --output knowledge-256d.loope \
  --dim 256 \
  /path/to/dataset.jsqnl

# Динамическое добавление узла в оверлей (PostLearning / INJECT)
cargo run --release --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "Заметка" \
  --body "Знание, добавленное в оверлей без изменения основной базы." \
  --cross-link knowledge-256d:0

# Запрос по нескольким БД без полного перебора Top-K
cargo run --release --bin loope-compile -- query \
  --db en:knowledge-256d.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "volcano magma"

# Инспекция заголовка по требованию
cargo run --release --bin loope-compile -- info knowledge-256d.loope

# Запуск Web GUI (HTTP-сервер на стандартной библиотеке Rust)
cargo run --release --bin loope-gui -- --port 8787 \
  --db en:knowledge-256d.loope \
  --overlay overlay.loope
```

### Структура модулей

| Модуль | Назначение |
| --- | --- |
| [`src/core.rs`](src/core.rs) | `LoopE`, `LoopDecision` (`Continue` / `Emit` / `Finish` / `Return` / `Break`), `SequenceExit` |
| [`src/parameters.rs`](src/parameters.rs) | `EPar` (целое с шагом 0.001), `GPar` (`0..=10`), `LPar` (десятичное целое произвольной точности) |
| [`src/learning.rs`](src/learning.rs) | Трейты `PreLearning` и `PostLearning` |
| [`src/knowledge.rs`](src/knowledge.rs) | `KnowledgeRecord`, `LoopeDb`, `LoopeCodec`, `cosine_similarity`, `normalize_f32` |
| [`src/drip.rs`](src/drip.rs) | `AttentionDrip`, `DripStages`, `ReevaluationPolicy`, `emotion_alignment` |
| [`src/inference.rs`](src/inference.rs) | `DripVectorState` (фиксированный `anchor_vector` + обновляемый `current_vector`), `Inference` |
| [`src/compiler.rs`](src/compiler.rs) | Компилятор `LOOPEB03`, on-demand `BinaryGraphDb`, мультибазовый `MemoryBank`, `BinaryPreLearner`, `OverlayPostLearner` |
| [`src/graph_engine.rs`](src/graph_engine.rs) | Двухуровневая ICF-маршрутизация и движок вывода без Top-K (`GraphEngine`) |
| [`src/safety.rs`](src/safety.rs) | Встроенный отказобезопасный шлюз безопасности (fail-closed) |
| [`src/teacher.rs`](src/teacher.rs) | Поддержка итеративной калибровки компилятора (`CompilerProfile`) |
