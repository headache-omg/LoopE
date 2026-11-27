# LoopE

LoopE（Loop Elevation）は、Attention-Drip による条件付き反復を中核とし、外部 `.loope` DB に知識を保持する純粋 Rust の AI アーキテクチャです。Self-Attention や全件総当たり Top-K を使わず、**小メモリ・省電力・高性能**な推論と学習の分離を目指します。

## コア設計

- **性能規格は次元数 `D`**: アセット数で次元を連結せず、全マウント DB で共通の表現解像度 `D`（既定 `256D`、任意の正整数、`f32` 非量子化）を使用します。
- **256段フェイルクローズ構造安全ゲート（`src/safety.rs`）**:
  - すべての推論（`LoopE` / `Inference` / `GraphEngine`）、出力確定（`Emit`）、追加記憶注入（`INJECT`）、および事前コンパイル経路で 256 段の直列検証パイプラインを完走し、改ざん不能な `SafetySeal` を要求します。
  - 成人向け・NSFW 創作／雑談（合意のある表現）、防御・教育目的のセキュリティ解説、ゲーム・料理・開発の日常表現は誤爆せず通過させつつ、人為的なサイバー攻撃・マルウェア・物理危害・詐欺・難読化回避を遮断します。
  - 256 段のうち 1 段でも欠損・スキップ・改ざんされた場合はフェイルクローズ原則により全モジュールが沈黙（`Break`）します。
- **複数 `.loope` マウント（既存記憶DB ＋ 追加記憶DB）**:
  - **既存記憶DB（`PreLearning`）**: `.jsqnl` などから事前コンパイルした読み取り専用の `LOOPEB03` ファイル群（`LOOPEB02` 後方互換）。起動時は 128B ヘッダと軽量ピボット表のみを読み、ノード・ベクトル・カテゴリ重心・エッジ・索引・ペイロードをすべてオンデマンド参照します。
  - **2階層カテゴリパーティション & ICF 先行ルーティング**: コンパイル時に大分類・小分類ごとの厳密な連続領域 `[node_start, node_end)` へ物理配置し、推論時は逆カテゴリ頻度（ICF）とカテゴリ重心で対象パーティションを絞り込みます。未知語や内容語不一致はノード探索前に即座に `Break` します。
  - **言語タグ付きマウント**: `--db ja:PATH` / `--db en:PATH` で複数言語の DB を同時マウントし、クエリ言語に応じて自動的にルーティングできます。
  - **追加記憶DB（`PostLearning` / `INJECT`）**: 書き込み可能な軽量 `.loope` オーバーレイ。巨大な既存記憶DBを書き換えずに新規ノードやクロスリンクを即時追記し、推論時は既存記憶DBと一緒に横断参照します。
- **非 Top-K グラフ探索（`GraphEngine`）**:
  1. 全マウント DB に対する `O(log M)` 特徴索引と 2 階層カテゴリ ICF ルーティングで対象パーティションと上位エントリ候補を決定。
  2. `LoopE` が `L-par` の枠内で `DripStages` を反復し、選択パーティション内の関連エッジ・物理近接配置（`current ± locality_radius`）・クロスリンクのみを局所探索。
  3. 固定の `anchor_vector` と反復更新される `current_vector`（`f32` `D` 次元）に対して、`G-par`（話題固執度）と `E-par`（表現エネルギー一致度）で再評価し、`Emit` / `Finish` / `Break` を選択。
  4. 本文ペイロードは確定（`Emit`）したノードだけ遅延シークで読み込み。

## クイックスタート

### テストと到達判定実験

```sh
cargo test --offline --all-targets
cargo run --offline --example reachability
```

### 既存記憶DBのコンパイル（`PreLearning`）

```sh
cargo run --release --bin loope-compile -- build \
  --output jawiki-256d.loope \
  --dim 256 \
  /path/to/jawiki.jsqnl
```

### 追加記憶DBへの動的注入（`PostLearning` / `INJECT`）

```sh
cargo run --release --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "メモ" \
  --body "既存記憶DBを書き換えずに追加記憶DBへ追記した知識。" \
  --cross-link jawiki-256d:0
```

### 複数 DB マウントでの非 Top-K クエリ

```sh
cargo run --release --bin loope-compile -- query \
  --db jawiki-256d.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "富士山 火山"
```

### ヘッダ検査（オンデマンド・0ms）

```sh
cargo run --release --bin loope-compile -- info jawiki-256d.loope
```

### Web GUI（純粋 Rust 標準ライブラリ HTTP サーバ）

```sh
cargo run --release --bin loope-gui -- --port 8787 \
  --db /path/to/jawiki-256d.loope \
  --overlay /path/to/overlay.loope
```

## モジュール構成

| モジュール | 役割 |
| --- | --- |
| [`src/core.rs`](src/core.rs) | `LoopE`・`LoopDecision`（`Continue` / `Emit` / `Finish` / `Return` / `Break`）・`SequenceExit` |
| [`src/parameters.rs`](src/parameters.rs) | `EPar`（0.001刻み整数）・`GPar`（0..=10）・`LPar`（任意精度10進整数） |
| [`src/learning.rs`](src/learning.rs) | `PreLearning`・`PostLearning` トレイト |
| [`src/knowledge.rs`](src/knowledge.rs) | `KnowledgeRecord`・`LoopeDb`・`LoopeCodec`・`cosine_similarity`・`normalize_f32` |
| [`src/drip.rs`](src/drip.rs) | `AttentionDrip`・`DripStages`・`ReevaluationPolicy`・`emotion_alignment` |
| [`src/inference.rs`](src/inference.rs) | `DripVectorState`（固定 `anchor_vector`＋可変 `current_vector`）・`Inference` |
| [`src/compiler.rs`](src/compiler.rs) | `LOOPEB03` コンパイラ（2階層カテゴリパーティション・ICF索引）・オンデマンド `BinaryGraphDb`・複数マウント `MemoryBank`・`BinaryPreLearner`・`OverlayPostLearner` |
| [`src/graph_engine.rs`](src/graph_engine.rs) | 2階層 ICF ルーティング & 非 Top-K 複数DB横断推論エンジン `GraphEngine` |
| [`src/safety.rs`](src/safety.rs) | 256段フェイルクローズ構造安全ゲート（`SafetySeal`・難読化解除・多軸攻撃検知・誤爆防止シールド） |
| [`src/teacher.rs`](src/teacher.rs) | 外部教師モデルとの反復校正（`CompilerProfile`）支援モジュール |
