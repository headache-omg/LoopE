# LoopE

[English](../../README.md) · 日本語 · [繁體中文](../zh-Hant/README.md) · [Français](../fr/README.md) · [Español](../es/README.md) · [Русский](../ru/README.md)

**LoopE（Loop Elevation）** は、Attention-Drip による条件付き反復を中核とし、外部 `.loope` DB に知識を保持する純粋 Rust の AI 推論・記憶アーキテクチャです。Self-Attention や全件総当たり Top-K を使わず、**省メモリ・省電力・高速** な推論と学習の分離を目指します。

### コア設計

- **性能規格は次元数 `D`**: アセット数で次元を連結せず、全マウント DB で共通の表現解像度 `D`（既定 `256D`、任意の正整数、`f32` 非量子化）を使用します。
- **複数 `.loope` マウント（既存記憶 DB ＋ 追加記憶 DB）**:
  - **既存記憶 DB（`PreLearning`）**: `.jsqnl` 等から事前コンパイルした読み取り専用の `LOOPEB04` / `LOOPEB03` ファイル群（`LOOPEB02` 後方互換）。`LOOPEB04` では 192B 自己記述ヘッダ・統合 6B 重み付きポスティング・隣接 `[Key|Value]` ベクトル・均衡カテゴリ上限（`<= 8,192`）・内蔵 DI セクションを備え、オンデマンド参照のまま高速化します。
  - **2 階層カテゴリパーティション & per-DB ICF ルーティング**: 複数 DB 同時マウント時も DB ごとに独立分母とカテゴリ枠を保証し、根拠不足時は非 Softmax ゲートで即座に `Break` します。
  - **言語タグ付きマウント**: `--db ja:PATH` / `--db en:PATH` で複数言語の DB を同時マウントし、クエリ言語に応じて自動ルーティングできます。
  - **追加記憶 DB（`PostLearning` / `INJECT`）**: 書き込み可能な軽量 `.loope` オーバーレイ。巨大な既存記憶 DB を書き換えずに新規ノードやクロスリンクを即時追記し、横断参照します。
- **3 段 Drip 推論パイプライン（`GraphEngine` / `DripSession`）**:
  1. **Attention-Drip v2**: Q/K/V 分離・構造化 4 ヘッド非 Softmax ゲート（主題／意図／DI 極性／`E-par`）・局所候補 `k <= 16` 相互照合・残差カバレッジ多段反復により、複数 DB を横断して必要な知識・手法ノードをミリ秒級で絞り込みます。
  2. **Bamboo-Drip**: 計算手法ノード（`@BAMBOO_V1`）に対してクエリ中の数値・単位をスロット束縛し、純 Rust 安全算術評価器で CPU 厳密計算と手順解説を生成します（必須スロット欠損時は推測せず `Break`）。`distill-bamboo` で GSM8K 等から自己検証付き自動蒸留も可能です。
  3. **Espresso-Drip**: 複数ノード確定時に絞った証拠を文単位で再ベクトル化し、残差カバレッジ・重複抑制・クエリ出現順整列・決定論的接続で 1 つの応答に凝縮します。
- **組み込み 256 段フェイルクローズ安全ゲート（全層インターロック）**: `Compile` / `Inject` / `Mount` / `Query` / `DripV2` / `Bamboo` / `Espresso` / `Emit` の全経路に 256 段直列検証と暗号連鎖証明（`DripGateProof`）＋起動時自己診断カナリアを組み込んでいます。

### クイックスタート

まず検索を試すなら `cargo run --bin loope-gui -- --port 8787` で起動し、`http://127.0.0.1:8787` を開く。DBを指定しなければデモ用の記憶が作られる。自分のデータでは `import` で対応形式をJSQNLに変換でき、`distill-bamboo` で GSM8K 等から計算手法 DB を自動蒸留できる。`build --format v4` で `LOOPEB04` を生成し、`query` / `chat` で対話できる。

```sh
# テストと到達判定実験
cargo test --offline --all-targets
cargo run --offline --example reachability

# 既存記憶 DB のコンパイル (PreLearning / LOOPEB04)
cargo run --release --bin loope-compile -- build \
  --format v4 \
  --output knowledge-v4.loope \
  --dim 256 \
  /path/to/dataset.jsqnl

# Bamboo-Drip 計算手法 DB の自動蒸留＆ビルド
cargo run --release --bin loope-compile -- distill-bamboo \
  --output bamboo.jsqnl \
  --gsm8k /path/to/gsm8k_train.jsonl
cargo run --release --bin loope-compile -- build \
  --format v4 --output bamboo-v4.loope --dim 256 bamboo.jsqnl

# 追加記憶 DB への動的注入 (PostLearning / INJECT)
cargo run --release --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "メモ" \
  --body "既存記憶DBを書き換えずに追記した知識。" \
  --cross-link knowledge-v4:0

# 複数 DB マウントでの非 Top-K クエリ / マルチターン対話 REPL
cargo run --release --bin loope-compile -- query \
  --db ja:knowledge-v4.loope \
  --db ja:bamboo-v4.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "富士山 火山"

cargo run --release --bin loope-compile -- chat \
  --db ja:knowledge-v4.loope \
  --db ja:bamboo-v4.loope

# ヘッダ検査（オンデマンド）
cargo run --release --bin loope-compile -- info knowledge-v4.loope

# Web GUI（純粋 Rust 標準ライブラリ HTTP サーバ）
cargo run --release --bin loope-gui -- --port 8787 \
  --db ja:knowledge-v4.loope \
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
| [`src/drip_v2.rs`](../../src/drip_v2.rs) | Attention-Drip v2（Q/K/V 分離・構造化 4 ヘッド非 Softmax ゲート・残差カバレッジ・局所 `k <= 16` 相互照合） |
| [`src/bamboo_drip.rs`](../../src/bamboo_drip.rs) | Bamboo-Drip（`@BAMBOO_V1` 手法 DB・純 Rust 安全算術評価器・単位スロット束縛・GSM8K 自動蒸留） |
| [`src/espresso_drip.rs`](../../src/espresso_drip.rs) | Espresso-Drip（絞った証拠の再ベクトル化・文単位残差抽出・クエリ順整列・決定論的統合） |
| [`src/format_v4.rs`](../../src/format_v4.rs) | `LOOPEB04` 192B 自己記述ヘッダ・統合 6B 重み付きポスティング・内蔵 DI・コンパクトペイロード |
| [`src/learn_opt.rs`](../../src/learn_opt.rs) | 学習最適化（見出し/本文分離・決定論的ステミング・DI 保護付きコンパイル時同義語展開） |
| [`src/lexicon.rs`](../../src/lexicon.rs) | 極性・同義語テーブル用の軽量バイナリ辞書ローダ |
| [`src/inference.rs`](../../src/inference.rs) | `DripVectorState`（固定 `anchor_vector`＋可変 `current_vector`）・`Inference` |
| [`src/compiler.rs`](../../src/compiler.rs) | `LOOPEB04` / `LOOPEB03` コンパイラ・オンデマンド `BinaryGraphDb`・原子的ロールバック＆256 段マウント監査付き `MemoryBank` |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | 複数 DB 横断 3 段 Drip 推論エンジン `GraphEngine` & マルチターン `DripSession` |
| [`src/polarity.rs`](../../src/polarity.rs) | DI 極性・否定観測モジュール（任意で `--features unidic` 対応：[`src/polarity_unidic.rs`](../../src/polarity_unidic.rs)） |
| [`src/safety.rs`](../../src/safety.rs) | 256 段フェイルクローズ安全ゲート・`DripGateProof` 連鎖証明・実行時自己診断カナリア |
| [`src/teacher.rs`](../../src/teacher.rs) | 外部教師モデルとの反復校正（`CompilerProfile`）支援モジュール |

### 再現ベンチマーク結果（`d7c5d7f`・256 段安全ゲート有効・全 56 テスト通過）

- `cargo run --release --locked --example graph_query_bench`（3,000 クエリ実測）: **p50 47.71 µs / p95 89.90 µs**、ピーク RSS **20,300 KiB**

## ライセンス

LoopEは[MITライセンス](../../LICENSE)で提供しています。
