# LoopE

LoopE は、手元の知識 DB から質問に関係するノードを引き、根拠となった本文や計算手法を使って回答する Rust ライブラリです。回答には DB 名、ノード ID、採用理由が付きます。通常の検索・対話はローカルで動作します。

## 2 件の知識で試す

プロジェクト直下で実行します。入力例は `examples/facts.jsqnl` にあります。

```sh
cargo build --locked --release --bins
target/release/loope-compile build --format v4 --output facts.loope examples/facts.jsqnl
target/release/loope-compile query --db ja:facts=facts.loope '富士山の標高'
```

この例では `outcome.status` が `Output`、`outcome.assembled_text` が「富士山の標高は3776メートルです。」になります。`outcome.visited[0]` の `db_name` は `facts`、`external_id` は入力行の `101` です。

## 知識を追加する

```sh
target/release/loope-compile inject notes.loope --title '観測地点' --body '観測地点は富士山の山頂です。' --cross-link facts:0
target/release/loope-compile query --db ja:facts=facts.loope --overlay notes.loope '観測地点'
```

`facts:0` の数字は `visited[].node_id` です。外部 ID の `101` とは用途が異なります。この例の DB はいずれも 256 次元です。別の次元数で作った base を使う場合は、最初の `inject` に同じ `--dim` を指定します。

## 対話・画面・検証

```sh
target/release/loope-compile chat --db ja:facts=facts.loope --overlay notes.loope
target/release/loope-compile info facts.loope
target/release/loope-gui --port 8787 --db ja:facts=facts.loope
cargo test --locked --all-targets
```

GUI はブラウザーで `http://127.0.0.1:8787` を開いて使います。DB 指定を省くと、デモ知識をメモリに読み込みます。ファイル指定のない追加記憶は終了時に消えます。対話 CLI の `/reset` は会話状態を消去し、`/exit` は終了します。

DB 形式、推論の分岐、返却値、オプション機能、Impavid からの変更は[仕様書](SPEC.md)に記載しています。

### ブラウザーのチャット

`loope-gui` の起動後に [LoopE Chat](http://127.0.0.1:8787/chat) を開く。Studioと同じDBを使い、各メッセージはCLIの対話層を通る。画面右上で E/G/L-par を変更できる。Enterで送信、Shift+Enterで改行する。

挨拶や聞き返しなどには、組み込みの会話例 [chat-ja.jsonl](assets/chat-ja.jsonl) と [chat-en.jsonl](assets/chat-en.jsonl) を使う。発言の表記、文末、直前の発言から候補を絞り、呼び出し元のパラメーターで Drip が応答を選ぶ。対象外の発言はマウントしたDBで検索する。

履歴はサーバーの作業ディレクトリにある `loope-chats/` に1会話1ファイルのJSQNLで保存する。保存先を選ぶには `--chat-dir DIR` を指定する。ブラウザーを再読み込みしても履歴から再開でき、CLIの `--session-in` にも同じファイルを渡せる。

圧縮した Golden Ratio の語彙・コード DB を併用する場合は、`LOOPE_CHAT_GOLDEN` にアーカイブのパスを指定する。複数ある場合の区切りは Linux では `:`。例えば `LOOPE_CHAT_GOLDEN=wnja-ja-gr.loope:oewn-en-gr.loope target/release/loope-compile chat` で語義を質問できる。起動時に原子の表記索引を作成し、各ターンで該当するブロックを読み出す。

### 会話セッションを JSQNL DB に保存する

`loope-compile chat --db ja:facts=facts.loope --session-out session.jsqnl` で、起動から終了までの会話を1つのDBに保存する。`/exit` または標準入力の終端でファイルを確定する。新しいファイル名を指定する。

`turns` テーブルには入力順の `turn`、発言 `prompt`、回答本文 `response`、判定 `status` が入る。保留時の本文は空文字。`/reset` 後は `segment` が増え、同じDB内で会話の区切りが分かる。

```sh
jsqnl exec session.jsqnl 'SELECT turn, prompt, response FROM turns ORDER BY turn;'
```

保存した会話は `loope-compile chat --session-in session.jsqnl` で開く。最後の区間の入力と回答を読み込み、「何を作ったか覚えてる？」などの照会には、手掛かりの語句を含む最新の発言をそのまま返す。「前の回答は？」では直前の回答を返す。照合は文字列ベース。通常の知識検索も使う場合は元の `--db` を併用する。`--session-out next.jsqnl` を追加すると、新しいファイルに元の履歴と続きの両方を保存する。`/reset` 以降の照会は新しい区間が対象。

会話中と再開後の追質問には、対話層が直前の発言・回答と知識DBの見出しを照合する。例えば「友達とカレーを作ったよ。」に続く「次はどんな具材が合う？」は、「カレーの具材」という見出しがあれば、その本文を使って答える。対象を明示した質問はその指定を優先する。この補完は日本語の「話題の項目」形式の見出しに対応する。

「〜したよ」「〜したんだ」などの体験報告は、日本語の会話用ノード（`kind: "Dialogue"`）から、入力と特徴を共有する発言例を探す。候補の本文を通常の Drip で評価し、E-par は候補の表現強度、G-par は入力との話題の一致、L-par は反復枠に使う。返答元は `chat --raw` の `visited` で確認できる。適合する発言例が見つからなければ `Break` になる。

## Golden Ratio の原子 DB

`LOOPED05` は、語彙やコードの原子ごとに座標・DI 軸・本文を持つ形式です。以下の例では「必要」と「不必要」を同じ座標に置き、必要性の軸で候補を選びます。

```sh
target/release/loope-compile golden-build lex examples/golden-lex.jsonl words-d05.loope
target/release/loope-compile golden-pack words-d05.loope words-gr.loope dense
target/release/loope-compile golden-verify words-gr.loope
target/release/loope-compile golden-query words-gr.loope 100,80,40 --di 1000:+1
```

この例では `hits[0].payload.surface` が「必要」、`di_rejected` が 1 になります。符号を `-1` に変えると「不必要」が返ります。既存の圧縮 DB は最終行から利用できます。[Golden Ratio の仕様と互換性](SPEC.md#golden-ratio) · [WaveSort と Dynamic-Idea の原資料](docs/WaveSort-Dynamic-Idea-final.md)
