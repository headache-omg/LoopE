#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
assets=/home/yuki/workspace/loope/loope-assets
export LOOPE_CHAT_LEXICON="$assets/lexsort/conv/lex128/lexicon.bin"
export LOOPE_POLARITY="$assets/lexsort/di/export/di-space.tsv,$assets/lexsort/di/wn-space3f.tsv"
export LOOPE_POLARITY_NEGATION=on
golden="$assets/v5-golden-ratio"
export LOOPE_CHAT_GOLDEN="$golden/wnja-ja-gr.loope:$golden/oewn-en-gr.loope:$golden/code-flagship-gr.loope:$golden/code-polyglot21-gr.loope"

exec ./work/target/release/loope-gui --port 8787 --chat-dir "$PWD/loope-chats" \
  --db "ja:react=$assets/v4/react-ja-v4.loope" \
  --db "ja:refined=$assets/v4/ja-refined-v4.loope" \
  --db "ja:bamboo=$assets/v4/bamboo-v4.loope" \
  --db "ja:jawiki=$assets/.loope/jawiki-256d.loope" \
  --db "ja:mmmlu=$assets/v4/mmmlu-ja-v4.loope" \
  --db "ja:chitchat=$assets/.loope/chitchat-ja-256d.loope" \
  --db "en:enwiki=$assets/.loope/enwiki-v3-256d.loope" \
  --db "any:code=$assets/v4/code-wave3d-flagship-v4.loope"
