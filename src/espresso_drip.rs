//! Espresso-Drip: Attention-Drip v2 で絞り込んだ 1〜k 件のノード本文を文／節単位に分解し、
//! 元のクエリ Q と既 Emit ノードの Value 重ね合わせから「第 2 段の濃縮量子ベクトル」を再生成して
//! 残差カバレッジ・重複抑制・クエリ出現順整列・決定論的接続を行う濃縮統合層。
//!
//! - 純 Rust・外部辞書ゼロ・非 Softmax・完全決定論・ハルシネーションゼロ（全節が検証済みノード由来）

use std::collections::BTreeSet;

use crate::compiler::{
    MountLang, compute_f32_vector, extract_text_features_opt, is_unigram_content_term_hash,
};
use crate::drip_v2::{IntentKind, QueryStructure};
use crate::knowledge::{cosine_similarity, normalize_f32};

/// Espresso-Drip へ渡す 1 つの根拠ソース（Macro-Drip または Bamboo-Drip の確定出力）。
#[derive(Debug, Clone)]
pub struct EspressoSource {
    pub source_index: usize,
    pub title: String,
    pub text: String,
    pub is_bamboo_calc: bool,
    pub is_dialogue: bool,
}

/// Espresso-Drip の濃縮結果。
#[derive(Debug, Clone)]
pub struct EspressoResult {
    pub text: String,
    pub selected_sentences: usize,
    pub total_sentences: usize,
    pub reordered_by_query: bool,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone)]
struct SentenceUnit {
    text: String,
    vec: Vec<f32>,
    matched_query_hashes: BTreeSet<u64>,
    query_match_score: f32,
}

/// テキストを自然な文単位へ決定論的に分割する（日英両対応・箇条書きや数式行を壊さない）。
pub fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return out;
    }

    for raw_line in trimmed.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        // 箇条書き・数式ブロック・短文は 1 単位として保持
        let is_bullet = line.starts_with("- ")
            || line.starts_with("* ")
            || line.starts_with("・")
            || line.starts_with("1.")
            || line.starts_with("2.")
            || line.starts_with("3.")
            || line.starts_with("Step ");
        if is_bullet || line.chars().count() <= 60 {
            out.push(line.to_string());
            continue;
        }

        let mut buf = String::new();
        let chars: Vec<char> = line.chars().collect();
        for (i, &c) in chars.iter().enumerate() {
            buf.push(c);
            let next = chars.get(i + 1).copied();
            let prev = if i > 0 { Some(chars[i - 1]) } else { None };
            let is_ja_end = matches!(c, '。' | '！' | '？');
            let is_en_end = matches!(c, '.' | '!' | '?')
                && next.is_none_or(|nc| nc.is_whitespace())
                && !prev.is_some_and(|pc| pc.is_ascii_digit())
                && !(c == '.' && next.is_some_and(|nc| nc.is_ascii_digit()));
            if (is_ja_end || is_en_end) && buf.trim().chars().count() >= 8 {
                out.push(buf.trim().to_string());
                buf.clear();
            }
        }
        if !buf.trim().is_empty() {
            out.push(buf.trim().to_string());
        }
    }

    if out.is_empty() {
        out.push(trimmed.to_string());
    }
    out
}

/// 候補テキスト・タイトルがクエリ内のどこ（先頭からの文字位置）に最も強く対応するかを推定する。
/// 複数トピック質問（「A と B について」）で、回答を質問の順番どおりに整列するために使う。
fn estimate_query_span_position(query: &str, title: &str, text: &str, use_stem: bool) -> usize {
    let q_lower = query.to_lowercase();
    let q_chars: Vec<char> = q_lower.chars().collect();
    if q_chars.is_empty() {
        return usize::MAX;
    }

    // 候補見出し＋本文先頭の特徴ハッシュ集合を作る
    let sample: String = format!("{title} {}", text.chars().take(240).collect::<String>());
    let src_hashes: BTreeSet<u64> = extract_text_features_opt(&sample, use_stem)
        .into_iter()
        .map(|(h, _)| h)
        .filter(|&h| is_unigram_content_term_hash(h))
        .collect();
    if src_hashes.is_empty() {
        return usize::MAX;
    }

    // クエリを空白・句読点でチャンク分割し、最初に内容語一致する文字オフセットを返す
    let mut best_pos = usize::MAX;
    let mut byte_cursor = 0_usize;
    for chunk in query.split(|c: char| {
        c.is_whitespace() || matches!(c, '。' | '、' | '?' | '？' | '!' | '！' | ',' | '.' | ';')
    }) {
        let trimmed = chunk.trim();
        if !trimmed.is_empty() {
            let chunk_hashes = extract_text_features_opt(trimmed, use_stem);
            let hits = chunk_hashes
                .iter()
                .filter(|&&(h, _)| is_unigram_content_term_hash(h) && src_hashes.contains(&h))
                .count();
            if hits > 0 {
                best_pos = byte_cursor;
                break;
            }
        }
        byte_cursor = byte_cursor.saturating_add(chunk.len() + 1);
    }
    best_pos
}

/// 256 段検証済み `DripGateProof` 付きの Espresso-Drip 濃縮統合。
/// 証明が無効・改ざんされている場合や、入力ソース・結合結果のいずれかが 256 段検証を通らない場合は
/// フェイルクローズで空結果を返す。
#[allow(clippy::too_many_arguments)]
pub fn synthesize_espresso_sealed(
    query: &str,
    query_anchor: &[f32],
    context_value: &[f32],
    sources: &[EspressoSource],
    lang: MountLang,
    intent: IntentKind,
    structure: QueryStructure,
    use_stem: bool,
    max_sentences_per_source: usize,
    proof: &crate::safety::DripGateProof,
) -> EspressoResult {
    use crate::safety::{SafetyScope, digest_text, evaluate_text};

    let empty = EspressoResult {
        text: String::new(),
        selected_sentences: 0,
        total_sentences: 0,
        reordered_by_query: false,
        elapsed_ms: 0.0,
    };
    if !proof.verify_for(SafetyScope::Espresso) {
        return empty;
    }
    for src in sources {
        let s_seal = evaluate_text(SafetyScope::Espresso, &src.text);
        if !s_seal.verify(SafetyScope::Espresso, digest_text(&src.text)) {
            return empty;
        }
    }
    let res = synthesize_espresso(
        query,
        query_anchor,
        context_value,
        sources,
        lang,
        intent,
        structure,
        use_stem,
        max_sentences_per_source,
    );
    if !res.text.is_empty() {
        let out_seal = evaluate_text(SafetyScope::Emit, &res.text);
        if !out_seal.verify(SafetyScope::Emit, digest_text(&res.text)) {
            return empty;
        }
    }
    res
}

/// Espresso-Drip 本体:
/// 1. 絞ったソース群を文単位へ分解して再ベクトル化
/// 2. 元のクエリベクトル Q とソース群の重ね合わせ Value ベクトルから「濃縮アンカーベクトル」を生成
/// 3. 残差カバレッジ＋重複抑制（Micro-Drip）で各ソースの核心文だけを高圧抽出
/// 4. クエリ出現順に整列し、意図・文構造に応じた決定論的接続で 1 つの回答にまとめる
#[allow(clippy::too_many_arguments)]
pub fn synthesize_espresso(
    query: &str,
    query_anchor: &[f32],
    context_value: &[f32],
    sources: &[EspressoSource],
    lang: MountLang,
    intent: IntentKind,
    structure: QueryStructure,
    use_stem: bool,
    max_sentences_per_source: usize,
) -> EspressoResult {
    let t0 = std::time::Instant::now();
    let dims = query_anchor.len().max(1);

    if !crate::safety::verify_pipeline_integrity() || sources.is_empty() {
        return EspressoResult {
            text: String::new(),
            selected_sentences: 0,
            total_sentences: 0,
            reordered_by_query: false,
            elapsed_ms: 0.0,
        };
    }

    // 単一ソースかつ十分短い・または Bamboo 計算解説の場合はそのまま保持（劣化ゼロ）
    if sources.len() == 1 && (sources[0].is_bamboo_calc || sources[0].text.chars().count() <= 320) {
        let s_cnt = split_sentences(&sources[0].text).len();
        return EspressoResult {
            text: sources[0].text.trim().to_string(),
            selected_sentences: s_cnt,
            total_sentences: s_cnt,
            reordered_by_query: false,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    // Step 1: 絞った情報とクエリから「第 2 段の濃縮量子ベクトル（重ね合わせアンカー）」を生成
    let mut espresso_anchor = vec![0.0_f32; dims];
    let has_ctx = context_value.len() == dims && context_value.iter().any(|&v| v != 0.0);
    for i in 0..dims {
        let qv = query_anchor[i];
        let cv = if has_ctx { context_value[i] } else { 0.0 };
        espresso_anchor[i] = qv * 0.65 + cv * 0.35;
    }
    normalize_f32(&mut espresso_anchor);

    let q_content_hashes: BTreeSet<u64> = extract_text_features_opt(query, use_stem)
        .into_iter()
        .map(|(h, _)| h)
        .filter(|&h| is_unigram_content_term_hash(h))
        .collect();

    // Step 2: 各ソースを文単位に分解し、局所空間で再ベクトル化
    let mut all_units: Vec<Vec<SentenceUnit>> = Vec::with_capacity(sources.len());
    let mut total_sentences = 0_usize;

    for src in sources {
        let sents = split_sentences(&src.text);
        total_sentences += sents.len();
        let mut units = Vec::with_capacity(sents.len());
        for (sent_idx, sent) in sents.into_iter().enumerate() {
            let feats = extract_text_features_opt(&sent, use_stem);
            let mut matched = BTreeSet::new();
            let mut weighted = Vec::with_capacity(feats.len());
            for (h, tf) in feats {
                let w = 1.0 + (tf as f64).ln();
                if q_content_hashes.contains(&h) {
                    matched.insert(h);
                }
                weighted.push((h, w));
            }
            weighted.sort_unstable_by_key(|&(h, _)| h);
            let vec = compute_f32_vector(&weighted, dims);
            let sim_anchor = cosine_similarity(&espresso_anchor, &vec).max(0.0);
            let sim_query = cosine_similarity(query_anchor, &vec).max(0.0);
            let cov = if q_content_hashes.is_empty() {
                0.0
            } else {
                matched.len() as f32 / q_content_hashes.len() as f32
            };
            // 先頭文（要約・結論）には穏やかな位置バイアスを与える
            let lead_bias = if sent_idx == 0 { 0.14 } else if sent_idx == 1 { 0.05 } else { 0.0 };
            let query_match_score = sim_anchor * 0.45 + sim_query * 0.30 + cov * 0.25 + lead_bias;
            units.push(SentenceUnit {
                text: sent,
                vec,
                matched_query_hashes: matched,
                query_match_score,
            });
        }
        all_units.push(units);
    }

    // Step 3: クエリ出現順にソースを並べ替え（質問順と回答順を一致させる）
    let mut order: Vec<(usize, usize)> = sources
        .iter()
        .enumerate()
        .map(|(i, s)| (i, estimate_query_span_position(query, &s.title, &s.text, use_stem)))
        .collect();
    order.sort_by_key(|&(i, pos)| (pos, i));
    let reordered_by_query = order.iter().enumerate().any(|(slot, &(orig, _))| slot != orig);

    // Step 4: 文レベルの Micro-Drip（残差カバレッジ＋重複抑制 novelty で核心文を濃縮抽出）
    let mut covered_hashes: BTreeSet<u64> = BTreeSet::new();
    let mut emitted_sent_vecs: Vec<Vec<f32>> = Vec::new();
    let mut condensed_blocks: Vec<String> = Vec::new();
    let mut selected_sentences = 0_usize;
    let cap_per_source = max_sentences_per_source.clamp(1, 6);

    for (src_idx, _) in order {
        let src = &sources[src_idx];
        // Bamboo 計算解説は手順が完全なのでそのまま保持しつつ、文ベクトルだけ重複監視へ登録
        if src.is_bamboo_calc {
            let block = src.text.trim().to_string();
            if !block.is_empty() {
                selected_sentences += all_units[src_idx].len();
                for u in &all_units[src_idx] {
                    covered_hashes.extend(u.matched_query_hashes.iter().copied());
                    emitted_sent_vecs.push(u.vec.clone());
                }
                condensed_blocks.push(block);
            }
            continue;
        }

        let units = &all_units[src_idx];
        if units.is_empty() {
            continue;
        }
        if units.len() <= cap_per_source && src.text.chars().count() <= 220 {
            // 既に十分凝縮されているノードは重複チェックのみ行って全文採用
            let mut kept = Vec::new();
            for u in units {
                let dup = emitted_sent_vecs
                    .iter()
                    .map(|v| cosine_similarity(v, &u.vec).max(0.0))
                    .fold(0.0_f32, f32::max);
                if dup < 0.85 || kept.is_empty() {
                    covered_hashes.extend(u.matched_query_hashes.iter().copied());
                    emitted_sent_vecs.push(u.vec.clone());
                    kept.push(u.text.clone());
                }
            }
            if !kept.is_empty() {
                selected_sentences += kept.len();
                condensed_blocks.push(join_sentences(&kept, lang));
            }
            continue;
        }

        // 長文ノードは Micro-Drip で最大 cap_per_source 文を反復抽出
        let mut chosen_indices: Vec<usize> = Vec::with_capacity(cap_per_source);
        let mut used: BTreeSet<usize> = BTreeSet::new();
        for step in 0..cap_per_source {
            let mut best: Option<(usize, f32)> = None;
            for (ui, u) in units.iter().enumerate() {
                if used.contains(&ui) {
                    continue;
                }
                // 長文ノードの 2 文目以降では短い引用断片（例: "(2013).Bivens, J."）を除外
                if step > 0 && u.text.chars().count() < 20 {
                    continue;
                }
                let max_dup = emitted_sent_vecs
                    .iter()
                    .map(|v| cosine_similarity(v, &u.vec).max(0.0))
                    .fold(0.0_f32, f32::max);
                if max_dup >= 0.82 && step > 0 {
                    continue;
                }
                let novelty = (1.0 - 0.65 * max_dup).clamp(0.15, 1.0);
                let new_q_hits = u
                    .matched_query_hashes
                    .iter()
                    .filter(|h| !covered_hashes.contains(h))
                    .count();
                let residual_bonus = if q_content_hashes.is_empty() {
                    0.0
                } else {
                    (new_q_hits as f32 / q_content_hashes.len() as f32) * 0.35
                };
                let score = (u.query_match_score + residual_bonus) * novelty;
                if best.is_none_or(|(_, bs)| score > bs) {
                    best = Some((ui, score));
                }
            }
            let Some((pick, score)) = best else {
                break;
            };
            // 2 文目以降は一定以上の寄与が無ければ打ち切る（非 Softmax 閾値停止）
            if step > 0 && score < 0.14 {
                break;
            }
            used.insert(pick);
            chosen_indices.push(pick);
            covered_hashes.extend(units[pick].matched_query_hashes.iter().copied());
            emitted_sent_vecs.push(units[pick].vec.clone());
        }
        // 原文内の自然な論理順へ戻して結合
        chosen_indices.sort_unstable();
        let kept: Vec<String> = chosen_indices
            .into_iter()
            .map(|i| units[i].text.clone())
            .collect();
        if !kept.is_empty() {
            selected_sentences += kept.len();
            condensed_blocks.push(join_sentences(&kept, lang));
        }
    }

    // Step 5: 意図・文構造に応じた決定論的接続で 1 つの自然な応答にまとめる
    let merged = bridge_blocks(&condensed_blocks, lang, intent, structure);

    EspressoResult {
        text: merged,
        selected_sentences,
        total_sentences,
        reordered_by_query,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

fn join_sentences(sents: &[String], lang: MountLang) -> String {
    if sents.is_empty() {
        return String::new();
    }
    let sep = match lang {
        MountLang::Ja => "",
        MountLang::En | MountLang::Any => " ",
    };
    let mut out = String::new();
    for (i, s) in sents.iter().enumerate() {
        if i > 0 {
            if s.starts_with("- ") || s.starts_with("* ") || s.starts_with("1.") || s.starts_with("2.") {
                out.push('\n');
            } else {
                out.push_str(sep);
            }
        }
        out.push_str(s.trim());
    }
    out
}

fn bridge_blocks(
    blocks: &[String],
    lang: MountLang,
    intent: IntentKind,
    structure: QueryStructure,
) -> String {
    if blocks.is_empty() {
        return String::new();
    }
    if blocks.len() == 1 {
        return blocks[0].clone();
    }
    let mut out = String::new();
    for (i, block) in blocks.iter().enumerate() {
        if i > 0 {
            let connector = match (lang, intent, structure) {
                (MountLang::Ja, IntentKind::Comparison, _) => "\n一方、",
                (MountLang::Ja, _, QueryStructure::CompoundQuery) => "\nまた、",
                (MountLang::Ja, _, _) => "\n",
                (_, IntentKind::Comparison, _) => "\nOn the other hand, ",
                (_, _, QueryStructure::CompoundQuery) => "\nAdditionally, ",
                _ => "\n",
            };
            // 接続詞が重複・不自然にならないよう先頭が既に接続語や記号なら改行のみ
            let skip_conn = block.starts_with("また")
                || block.starts_with("一方")
                || block.starts_with("Additionally")
                || block.starts_with("On the other hand")
                || block.starts_with('-')
                || block.starts_with('*')
                || block.starts_with('「');
            if skip_conn {
                out.push('\n');
            } else {
                out.push_str(connector);
            }
        }
        out.push_str(block.trim());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn espresso_reorders_by_query_order_and_deduplicates_sentences() {
        let query = "Who was the former Prime Minister of Iceland and how much did Weng earn for babysitting?";
        let q_feats: Vec<(u64, f64)> = extract_text_features_opt(query, true)
            .into_iter()
            .map(|(h, tf)| (h, 1.0 + (tf as f64).ln()))
            .collect();
        let q_vec = compute_f32_vector(&q_feats, 128);

        // あえて逆順（Weng が先、Iceland が後）で渡しても質問順（Iceland -> Weng）へ整列される
        let sources = vec![
            EspressoSource {
                source_index: 0,
                title: "Weng earns $12 an hour for babysitting".into(),
                text: "Weng earns $10 for 50 minutes of babysitting.".into(),
                is_bamboo_calc: false,
                is_dialogue: false,
            },
            EspressoSource {
                source_index: 1,
                title: "What is the name of the former Prime Minister of Iceland?".into(),
                text: "Jóhanna Sigurðardóttir was the former Prime Minister of Iceland.".into(),
                is_bamboo_calc: false,
                is_dialogue: false,
            },
        ];

        let res = synthesize_espresso(
            query,
            &q_vec,
            &[],
            &sources,
            MountLang::En,
            IntentKind::General,
            QueryStructure::CompoundQuery,
            true,
            2,
        );
        assert!(res.reordered_by_query);
        let pos_iceland = res.text.find("Jóhanna").unwrap();
        let pos_weng = res.text.find("Weng").unwrap();
        assert!(
            pos_iceland < pos_weng,
            "expected Iceland before Weng, got: {}",
            res.text
        );
        assert!(res.text.contains("Additionally,"));
    }

    #[test]
    fn espresso_condenses_verbose_ja_multi_node_evidence() {
        let query = "ピアジェの認知発達段階について教えて。あとモノプソニーについても知りたい";
        let q_feats: Vec<(u64, f64)> = extract_text_features_opt(query, true)
            .into_iter()
            .map(|(h, tf)| (h, 1.0 + (tf as f64).ln()))
            .collect();
        let q_vec = compute_f32_vector(&q_feats, 128);

        let sources = vec![
            EspressoSource {
                source_index: 0,
                title: "ピアジェの認知発達段階".into(),
                text: "ジャン・ピアジェは認知発達の4段階を提案しました。感覚運動期・前操作期・具体的操作期・形式的操作期があります。これは心理学で広く引用されています。なお彼の出身はスイスです。余談ですが多くの書籍があります。".into(),
                is_bamboo_calc: false,
                is_dialogue: false,
            },
            EspressoSource {
                source_index: 1,
                title: "モノプソニー".into(),
                text: "モノプソニーとは買い手が1人しかいない市場構造を指します。経済学では特に労働市場で議論されます。".into(),
                is_bamboo_calc: false,
                is_dialogue: false,
            },
        ];

        let res = synthesize_espresso(
            query,
            &q_vec,
            &[],
            &sources,
            MountLang::Ja,
            IntentKind::Definition,
            QueryStructure::CompoundQuery,
            true,
            2,
        );
        assert!(res.selected_sentences < res.total_sentences);
        assert!(res.text.contains("ピアジェ"));
        assert!(res.text.contains("モノプソニー"));
        assert!(res.text.contains("また、"));
    }
}
