# LoopE

[English](../../README.md) · 日本語 · [繁體中文](../zh-Hant/README.md) · [Français](../fr/README.md) · [Español](../es/README.md) · [Русский](../ru/README.md)

**LoopE（Loop Elevation）** は、Rust製のグラフメモリ推論エンジンです。CPUだけで動き、Softmaxや全件Top-K走査の代わりに条件付きの反復を使って、`.loope` ファイルに保存した記録から答えます。`LOOPEB04` のDBでは、質問を **3段のDripパイプライン** で処理します。`Attention-Drip v2` が根拠を探し、`Bamboo-Drip` が計算し、`Espresso-Drip` が文章をまとめます。根拠や必要な数値が足りなければ、推測せずに `Break` を返します。

## クイックスタート

Gitと、Cargoを含む最新の安定版Rustをインストールしてください。初回のビルドでは、依存クレートの取得にネットワーク接続が必要な場合があります。

```sh
git clone https://github.com/headache-omg/LoopE.git
cd LoopE
cargo run --release --locked --bin loope-gui -- --port 8787
```

1. 同じマシンで[ローカルデモ](http://127.0.0.1:8787)を開きます。サーバーは `127.0.0.1` だけで待ち受けます。
2. `LoopE とは何ですか？` と入力し、**Run Drip** を押します。
3. **Drip Step Trace** と **Visited Nodes (Lazy Seek)** で、答えに至る判断と参照した記録を確認します。

サーバーはCtrl+Cで止まります。8787番ポートが使用中なら、別の番号を指定してください。デモの記録はメモリ上の2件だけで、従来のAttention-Drip経路で動きます。3段パイプラインを試すには、[自分の記憶DBを作成](#自分の記憶dbを作って質問する)してください。

## アーキテクチャ

```mermaid
flowchart TD
    Source["JSQNLソース"] --> Build["build (PreLearning)"]
    Build --> Base["読み取り専用の既存記憶DB"]
    Notes["新しい記録とクロスリンク"] --> Inject["inject (PostLearning)"]
    Inject --> Overlay["書き込み可能な追加記憶DB"]
    Base --> Mount["MemoryBank: マウント監査"]
    Overlay --> Mount
    Query["CLI / chat / Web GUI"] --> Gate["256段のクエリ検査"]
    Gate -->|Block| Stop["Break"]
    Gate -->|Allow| Route["言語とカテゴリの振り分け"]
    Mount --> Route
    Route -->|根拠不足| Stop
    Route -->|LOOPEB04| V2["1. Attention-Drip v2"]
    Route -->|LOOPEB04なし| V1["Attention-Drip"]
    V2 --> Bamboo["2. Bamboo-Drip<br/>計算手法ノードのみ"]
    Bamboo -->|数値不足| Stop
    Bamboo --> Espresso["3. Espresso-Drip<br/>2ノード以上"]
    Espresso --> Emit["256段の出力検査"]
    V1 --> Emit
    Emit --> Result["回答とDripトレース"]
    Emit -->|Block| Stop
```

### コア設計

- **共通の次元数 `D`**：マウントしたすべてのDBが、同じ次元数の非量子化 `f32` ベクトルを使います。既定は256で、1〜65,536を指定できます。
- **既存記憶DBと追加記憶DB**：
  - **既存記憶DB（`PreLearning`）**：JSQNLからコンパイルした読み取り専用ファイルです。ノード、ベクトル、エッジ、本文は必要な分だけディスクから読みます。`LOOPEB04` は、192バイトの自己記述ヘッダ、6バイトの重み付きポスティング、隣り合う `[Key|Value]` ベクトルを備えます。`LOOPEB03` と `LOOPEB02` もマウントできます。
  - **追加記憶DB（`PostLearning` / `INJECT`）**：新しい記録と、既存の記録へのリンクを書き込む `.loope` ファイルです。既存記憶DBは変更しません。保存に失敗しても、メモリ上の状態は元のままです。
- **振り分け**：特徴索引と2階層のカテゴリで探索範囲を絞ります。複数の `LOOPEB04` をマウントすると、DBごとに候補の枠を確保します。
- **言語タグ**：`ja:`、`en:`、`any:` を付けてマウントします。言語は文字種だけで判定します。かなか漢字があれば `ja`、ASCII英字なら `en`、それ以外なら全DBを探します。日本語と英語以外のDBには `any:` を使ってください。
- **3段Dripパイプライン**（質問の対象になるDBに `LOOPEB04` が1つでもあれば動作）：
  1. **Attention-Drip v2**：Query・Key・Valueを分け、主題、意図、DI極性、`E-par` の4ヘッドで最大16件の局所候補を比べます。続いて、質問のうちまだ満たされていない部分をたどります。極性ヘッドには、`LOOPE_POLARITY` で指定する辞書が必要です。
  2. **Bamboo-Drip**：質問中の数値と単位を、保存済みの `@BAMBOO_V1` 計算手法に当てはめます。決定論的な `f64` 演算で計算し、手順も説明します。
  3. **Espresso-Drip**：2つ以上のノードから文を選び、重複を除いて質問の順に並べます。付け足すのは定型のつなぎ言葉だけです。
- **256段の安全ゲート**：有害な内容を決定論的なルールで検査します。対象は `Compile`、`Inject`、`Mount`、`Query`、`DripV2`、`Bamboo`、`Espresso`、`Emit` です。遮断された場合や検査が完走しなかった場合は、その処理を止めます。`DripGateProof` はマウント、質問、各Dripの検査をつなぎ、段の抜けを検出します。これは整合性の確認であり、暗号による保護ではありません。大きなDBのマウント監査では、最大24件の記録を抜き取って調べます。

### パラメータ

| パラメータ | CLIの既定値 | 意味 |
| --- | --- | --- |
| `--epar` | `3.5` | 好ましい感情表現の強さ。`0`〜`10`、`0.001` 刻み |
| `--gpar` | `8.0` | 元の話題にとどまる強さ。`0`〜`10` |
| `--lpar` | `6` | 反復の上限。桁数に制限のない10進整数 |
| `--hops` | `4` | `L-par` の範囲内でたどるノード数の上限 |
| `--threshold` | `0.25` | 類似度のしきい値。`0`〜`1` |

## ほかの手法との関係

| 手法 | 一般的な仕組み | LoopEとの違いと共通点 |
| --- | --- | --- |
| Transformer | 学習済みの重みを使い、Self-Attentionでトークン表現を混ぜ合わせる。 | LoopEは、Softmaxも学習済みのニューラル重みも使わず、保存したグラフ記録を反復してたどる。自由な文章は生成しないため、回答品質の比較には両者が対応できる課題が必要。 |
| 検索拡張生成（RAG） | 外部の根拠を検索し、生成モデルに渡す。 | LoopEも外部の根拠を検索するが、回答は保存済みの文章、計算テンプレート、定型のつなぎ言葉から組み立てる。 |
| グラフ探索・推論 | 探索アルゴリズムや推論規則で関係をたどる。 | LoopEは、質問の満たされていない部分を手がかりに、エッジ、近くの記録、クロスリンクを `L-par` の範囲内でたどる。 |

## ベンチマークを再現する

```sh
cargo test --locked --all-targets
cargo run --release --locked --example reachability
cargo run --release --locked --example graph_query_bench
```

- [到達判定](../../examples/reachability.rs)は、5つの小さな有向グラフを反復上限1と4で実行します。行き止まり、循環、上限を超えるゴールも含みます。
- [グラフクエリのベンチマーク](../../examples/graph_query_bench.rs)は、1レコードの `LOOPEB03` DBを2つマウントし、既知の質問2つと一致しない質問1つを検証します。50周のウォームアップ後、3つの質問を1,000周計測します。ビルド、マウント、HTTPの時間は含みません。

Linuxでは、次のコマンドでベンチマークプロセスの最大メモリを測れます。DBのコンパイルとマウントも含みます。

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

x86-64 Linux、リリースモード、rustc 1.99.1、リビジョン `0bb6e4b` での計測値です。

| 項目 | 結果 |
| --- | --- |
| 全テスト | **56 / 56 成功** |
| 到達判定 | 直接のゴールは1回で到達。3ホップ先のゴールは3回で到達し、上限4が必要。残り3例は `None`。 |
| グラフクエリ（3,000回計測） | **p50 48.73 µs**、**p95 71.95 µs** |
| プロセスの最大メモリ（RSS） | **18,092 KiB** |

この計測の対象は、ごく小さな `LOOPEB03` DBです。3段パイプライン、大規模なDB、回答品質を示すものではありません。

## 自分の記憶DBを作って質問する

JSQNLは、1行に1件のJSONレコードを書く形式です。`--` で始まる行はコメントです。次の例を `dataset.jsqnl` として保存してください。

```json
{"external_id":1,"kind":"Concept","category":"geology","title":"Volcano","prompt":"What is a volcano?","body":"A volcano is an opening in the crust where magma reaches the surface."}
{"external_id":2,"kind":"Concept","category":"biology","title":"Photosynthesis","prompt":"What is photosynthesis?","body":"Photosynthesis is how plants turn light into chemical energy."}
```

**1. 既存記憶DBを作る。** 既定の `LOOPEB03` では3段パイプラインが動かないため、`--format v4` を指定します。

```sh
cargo run --release --locked --bin loope-compile -- build \
  --format v4 --dim 256 --output knowledge-v4.loope dataset.jsqnl
```

**2. 計算用のDBを作る。** 日本語と英語の組み込み公式28件を書き出します。`--gsm8k /path/to/gsm8k_train.jsonl` を付けると、GSM8Kからも計算手法を抽出します。元の答えを再現できた手法だけが残ります。

```sh
cargo run --release --locked --bin loope-compile -- distill-bamboo --output bamboo.jsqnl
cargo run --release --locked --bin loope-compile -- build \
  --format v4 --dim 256 --output bamboo-v4.loope bamboo.jsqnl
```

**3. 追加記憶DBに記録を足す。** `--cross-link` には、マウント時のDB名とノードIDを指定します。

```sh
cargo run --release --locked --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "Note" \
  --body "Knowledge appended to the overlay DB without modifying base DBs." \
  --cross-link knowledge-v4:0
```

**4. 1回だけ質問する。** 回答、トレース、処理時間をJSONで出力します。

```sh
cargo run --release --locked --bin loope-compile -- query \
  --db en:knowledge-v4.loope \
  --db any:bamboo-v4.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "volcano magma"
```

**5. 対話する。** `半径5の円の面積は？` と聞き、続けて `それの半分は？` と試してください。半径がなければ `Break` を返します。直前の話題と計算を覚えており、`/reset` で消去、`/exit` で終了します。

```sh
cargo run --release --locked --bin loope-compile -- chat \
  --db en:knowledge-v4.loope \
  --db any:bamboo-v4.loope
```

**6. ファイル情報を見る、またはWeb GUIを開く。**

```sh
cargo run --release --locked --bin loope-compile -- info knowledge-v4.loope
cargo run --release --locked --bin loope-gui -- --port 8787 \
  --db en:knowledge-v4.loope \
  --overlay overlay.loope
```

そのほかのコマンド：

- `import` は、`simpleqa`、`gsm8k`、`mmmlu`、`bpo`、`deepsearchqa`、`aqua`、`frontierscience`、`wmt24pp`、`longwriter` のデータセットをJSQNLに変換します。
- `supervise` は記録にラベルを付け、`calibrate` はコンパイラのプロファイルを調整します。どちらもOpenAI互換のモデルサーバーが必要で、既定の接続先は `127.0.0.1:1234` です。

## モジュール構成

| モジュール | 役割 |
| --- | --- |
| [`src/core.rs`](../../src/core.rs) | `LoopE` の反復制御、`LoopDecision`（`Continue` / `Emit` / `Finish` / `Return` / `Break`）、`SequenceExit` |
| [`src/parameters.rs`](../../src/parameters.rs) | `EPar`、`GPar`、`LPar` |
| [`src/learning.rs`](../../src/learning.rs) | `PreLearning` と `PostLearning` トレイト |
| [`src/knowledge.rs`](../../src/knowledge.rs) | `KnowledgeRecord`、`LoopeDb`、`LoopeCodec`、ベクトル演算 |
| [`src/inference.rs`](../../src/inference.rs) | `Inference` と `DripVectorState`（固定のアンカーベクトルと、更新される現在ベクトル） |
| [`src/drip.rs`](../../src/drip.rs) | `AttentionDrip`、`DripStages`、`ReevaluationPolicy` |
| [`src/drip_v2.rs`](../../src/drip_v2.rs) | Attention-Drip v2：Q/K/V評価、4ヘッド、質問の未充足部分の管理 |
| [`src/bamboo_drip.rs`](../../src/bamboo_drip.rs) | Bamboo-Drip：数値の割り当て、算術評価器、組み込み公式、GSM8Kからの抽出 |
| [`src/espresso_drip.rs`](../../src/espresso_drip.rs) | Espresso-Drip：文の選択と決定論的な統合 |
| [`src/compiler.rs`](../../src/compiler.rs) | DBコンパイラ、オンデマンドの `BinaryGraphDb`、マウント監査と追加記憶を扱う `MemoryBank` |
| [`src/format_v4.rs`](../../src/format_v4.rs) | `LOOPEB04` の構造、重み付きポスティング、コンパクトなペイロード |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | `GraphEngine` と、複数ターンの `DripSession` |
| [`src/safety.rs`](../../src/safety.rs) | 256段の安全ゲート、`SafetySeal`、`DripGateProof`、自己診断 |
| [`src/learn_opt.rs`](../../src/learn_opt.rs) | 任意の索引設定：見出しと本文の分離、語幹処理、同義語展開 |
| [`src/lexicon.rs`](../../src/lexicon.rs) | 実験的な語彙地図ローダー（`LOOPE_LEXICON`） |
| [`src/polarity.rs`](../../src/polarity.rs) | 実験的なDI極性・否定の判定（`LOOPE_POLARITY`） |
| [`src/polarity_unidic.rs`](../../src/polarity_unidic.rs) | 極性判定用の日本語トークナイザー（`--features unidic`） |
| [`src/teacher.rs`](../../src/teacher.rs) | ローカルモデルによるラベル付けとコンパイラ校正 |

## ライセンス

LoopEは[MITライセンス](../../LICENSE)で提供しています。
