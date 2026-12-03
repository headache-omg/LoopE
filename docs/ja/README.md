# LoopE

[English](../../README.md) · 日本語 · [繁體中文](../zh-Hant/README.md) · [Français](../fr/README.md) · [Español](../es/README.md) · [Русский](../ru/README.md)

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

まず検索を試すなら `cargo run --bin loope-gui -- --port 8787` で起動し、`http://127.0.0.1:8787` を開く。DBを指定しなければデモ用の記憶が作られる。自分のデータでは `import` で対応形式をJSQNLに変換できる。`supervise` は教師モデルによるJSQNLの作成、`calibrate` はコンパイラのプロファイル調整を担う。通常の検索はマウントしたDBを使う。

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
| [`src/core.rs`](../../src/core.rs) | `LoopE`・`LoopDecision`（`Continue` / `Emit` / `Finish` / `Return` / `Break`）・`SequenceExit` |
| [`src/parameters.rs`](../../src/parameters.rs) | `EPar`（0.001 刻み整数）・`GPar`（0..=10）・`LPar`（任意精度 10 進整数） |
| [`src/learning.rs`](../../src/learning.rs) | `PreLearning`・`PostLearning` トレイト |
| [`src/knowledge.rs`](../../src/knowledge.rs) | `KnowledgeRecord`・`LoopeDb`・`LoopeCodec`・`cosine_similarity`・`normalize_f32` |
| [`src/drip.rs`](../../src/drip.rs) | `AttentionDrip`・`DripStages`・`ReevaluationPolicy`・`emotion_alignment` |
| [`src/inference.rs`](../../src/inference.rs) | `DripVectorState`（固定 `anchor_vector`＋可変 `current_vector`）・`Inference` |
| [`src/compiler.rs`](../../src/compiler.rs) | `LOOPEB03` コンパイラ・オンデマンド `BinaryGraphDb`・複数マウント `MemoryBank`・`BinaryPreLearner`・`OverlayPostLearner` |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | 2 階層 ICF ルーティング & 非 Top-K 複数 DB 横断推論エンジン `GraphEngine` |
| [`src/safety.rs`](../../src/safety.rs) | 組み込みフェイルクローズ安全ゲート |
| [`src/teacher.rs`](../../src/teacher.rs) | 外部教師モデルとの反復校正（`CompilerProfile`）支援モジュール |

## ライセンス

LoopEは[MITライセンス](../../LICENSE)で提供しています。
