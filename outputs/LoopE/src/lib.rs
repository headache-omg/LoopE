//! LoopE (Loop Elevation) の反復・分岐・複数記憶DBグラフ推論ライブラリ。

pub mod bamboo_drip;
pub mod cancellation;
pub mod compiler;
pub mod conversation;
pub mod core;
pub mod drip;
pub mod drip_v2;
pub mod espresso_drip;
pub mod format_v4;
pub mod graph_engine;
pub mod inference;
pub mod knowledge;
pub mod learn_opt;
pub mod learning;
pub mod lexicon;
pub mod chat_lexicon;
pub mod parameters;
pub mod polarity;
mod question_focus;
#[cfg(feature = "unidic")]
pub mod polarity_unidic;
pub mod semantic_coord;
pub mod teacher;
pub mod golden_ratio;
pub mod golden_chat;
