//! Attention-Drip v2: Self-Attention の強い構造機能（Q/K/V 分離・構造化 4 ヘッド・
//! 残差カバレッジ更新・局所候補 k<=16 相互照合）を、Softmax・O(N^2)・巨大重みなしで組み込んだ
//! 純 Rust・非 Top-K・決定論的推論コア。

use std::collections::{BTreeMap, BTreeSet};

use crate::compiler::{compute_f32_vector, is_content_term_hash, is_unigram_content_term_hash};
use crate::drip::{ReevaluationPolicy, emotion_alignment};
use crate::format_v4::EmbeddedDiEntry;
use crate::knowledge::{cosine_similarity, normalize_f32};
use crate::parameters::JudgmentParameters;

/// 構造化マルチヘッドの「意図・関係ヘッド」種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntentKind {
    General,
    Numeric,
    HowTo,
    Reason,
    Definition,
    Comparison,
    Advice,
}

impl IntentKind {
    /// クエリ文字列から意図ヘッドを O(L) で決定論的に推定する（外部辞書ゼロ）。
    pub fn detect_query(query: &str) -> Self {
        let lower = query.to_lowercase();
        if contains_any(
            &lower,
            &[
                "何メートル", "標高", "どれくらい", "いくつ", "何人", "何年", "体積", "容積",
                "面積", "距離", "確率", "計算", "how many", "how much", "how tall", "how high",
                "how long", "radius", "volume", "elevation", "number of",
            ],
        ) {
            return Self::Numeric;
        }
        if contains_any(
            &lower,
            &[
                "違い", "比較", "どちら", "優れ", "メリット", "デメリット", "versus", " vs ",
                "compare", "difference", "superior", "better than", "pros and cons",
            ],
        ) {
            return Self::Comparison;
        }
        if contains_any(
            &lower,
            &[
                "なぜ", "どうして", "理由", "原因", "きっかけ", "why ", "reason", "cause",
            ],
        ) {
            return Self::Reason;
        }
        if contains_any(
            &lower,
            &[
                "方法", "やり方", "手順", "ステップ", "作り方", "納得させる", "どうすれば",
                "how to", "how can i", "how do i", "how should i", "walk me through", "steps to",
            ],
        ) {
            return Self::HowTo;
        }
        if contains_any(
            &lower,
            &[
                "助言", "アドバイス", "おすすめ", "推奨", "コツ", "提案", "advice", "recommend",
                "suggest", "tips",
            ],
        ) {
            return Self::Advice;
        }
        if contains_any(
            &lower,
            &[
                "とは", "意味", "定義", "仕組み", "紹介", "説明", "what is", "what are",
                "what does", "explain", "define", "meaning of",
            ],
        ) {
            return Self::Definition;
        }
        Self::General
    }

    /// コンパイル時（学習側）に本文テキストから応答意図マスク（6bit）を抽出する。
    /// ペイロードを読まずに意図ヘッドを照合するため、`Value` ベクトル生成・ノード特徴へ焼き込める。
    pub fn body_intent_hashes(body: &str) -> Vec<u64> {
        // Bamboo-Drip 手法ノードは数値計算＋手順解説の両方の意図ヘッドへ強く応答する
        if body.starts_with(crate::bamboo_drip::BAMBOO_BODY_PREFIX) {
            return vec![Self::Numeric.tag_hash(), Self::HowTo.tag_hash()];
        }
        let lower = body.to_lowercase();
        let mut out = Vec::new();
        if body.chars().any(|c| c.is_ascii_digit())
            && contains_any(&lower, &["m", "km", "%", "年", "億", "万", "×", "10^", "cm", "kg"])
        {
            out.push(Self::Numeric.tag_hash());
        }
        if contains_any(&lower, &["1.", "2.", "1．", "手順", "ステップ", "まず", "次に", "step 1", "first,"]) {
            out.push(Self::HowTo.tag_hash());
        }
        if contains_any(&lower, &["ため", "理由", "原因", "によって", "because", "due to", "reason"]) {
            out.push(Self::Reason.tag_hash());
        }
        if contains_any(&lower, &["とは", "を指す", "である。", "is a ", "refers to", "means "]) {
            out.push(Self::Definition.tag_hash());
        }
        if contains_any(&lower, &["一方", "対して", "比較", "違い", "whereas", "while ", "compared to", "unlike"]) {
            out.push(Self::Comparison.tag_hash());
        }
        if contains_any(&lower, &["おすすめ", "重要", "心がけ", "よいでしょう", "try ", "consider ", "you can ", "tip"]) {
            out.push(Self::Advice.tag_hash());
        }
        out
    }

    /// 意図種別に対応する専用特徴ハッシュ（タグ 12 = `TAG_INTENT`）。
    pub fn tag_hash(self) -> u64 {
        let id: u64 = match self {
            Self::General => 0,
            Self::Numeric => 1,
            Self::HowTo => 2,
            Self::Reason => 3,
            Self::Definition => 4,
            Self::Comparison => 5,
            Self::Advice => 6,
        };
        let mut x = 0x517c_c1b7_2722_0a95_u64 ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        (x & !0x000F) | 12
    }
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

/// クエリの文構造種別（単一質問での過剰 2-hop 抑止と、複合質問での確実な残差回収を両立する）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryStructure {
    /// 単一の質問・依頼文（1 hop 目で主回答が確定していれば修飾節の言い換え残差で無関係ノードを付けない）。
    SingleQuestion,
    /// 2 つ以上の質問・依頼を含む複合クエリ（残差 Drip で未充足パートを相補回収する）。
    CompoundQuery,
    /// 疑問文・依頼文の枠を持たないキーワード列・主題列（多段残差回収を許可する）。
    KeywordTopic,
}

/// 外部辞書ゼロ・O(L)・決定論的にクエリの文構造を分類する。
pub fn detect_query_structure(query: &str) -> QueryStructure {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return QueryStructure::KeywordTopic;
    }
    let lower = trimmed.to_lowercase();

    // 1. 明確な複合クエリの手がかりを検出
    let qmark_count = trimmed.chars().filter(|&c| c == '?' || c == '？').count();
    if qmark_count >= 2 {
        return QueryStructure::CompoundQuery;
    }
    // 「？」「?」の後ろに実質的な後続節が続く場合（例: 「〜ですか？あと〜」）
    if let Some(pos) = trimmed.find(['?', '？']) {
        let tail = trimmed[pos + trimmed[pos..].chars().next().map_or(1, char::len_utf8)..].trim();
        if tail.chars().count() >= 4 {
            return QueryStructure::CompoundQuery;
        }
    }
    // 日本語・英語の明示的な複合質問接続語
    if contains_any(
        &lower,
        &[
            " and how ",
            " and what ",
            " and who ",
            " and why ",
            " and where ",
            " and when ",
            " and explain ",
            " and tell ",
            " and describe ",
            " and compare ",
            "; ",
            "あと",
            "また、",
            "さらに、",
            "それと",
            "ついでに",
            "についても",
            "も教えて",
            "も知りたい",
            "も説明",
        ],
    ) {
        return QueryStructure::CompoundQuery;
    }
    // 「。」で区切られた複数文の両方が依頼・質問を含む場合
    let ja_clauses: Vec<&str> = trimmed
        .split('。')
        .map(str::trim)
        .filter(|s| s.chars().count() >= 4)
        .collect();
    if ja_clauses.len() >= 2 {
        let req_clauses = ja_clauses
            .iter()
            .filter(|c| {
                contains_any(
                    c,
                    &[
                        "教えて", "知りたい", "説明", "求め", "ですか", "ますか", "何", "なぜ",
                        "どう", "について",
                    ],
                )
            })
            .count();
        if req_clauses >= 2 {
            return QueryStructure::CompoundQuery;
        }
    }

    // 2. 単一の質問文・依頼文かを判定
    let ends_with_qmark = trimmed.ends_with('?') || trimmed.ends_with('？');
    let starts_en_question = [
        "who ", "what ", "where ", "when ", "why ", "how ", "which ", "is ", "are ", "was ",
        "were ", "do ", "does ", "did ", "can ", "could ", "should ", "would ", "will ",
        "explain ", "describe ", "define ", "tell me ", "give me ", "consider ",
    ]
    .iter()
    .any(|p| lower.starts_with(p));
    let has_ja_sentence_frame = contains_any(
        trimmed,
        &[
            "ですか", "ますか", "でしょうか", "教えて", "ください", "知りたい", "求めなさい",
            "求めよ", "説明して", "とは", "は？", "！", "!", "。", "…",
        ],
    );
    if ends_with_qmark || starts_en_question || has_ja_sentence_frame {
        return QueryStructure::SingleQuestion;
    }

    QueryStructure::KeywordTopic
}

/// クエリを構成する 1 要素（残差カバレッジ管理用）。
#[derive(Debug, Clone)]
pub struct QueryUnit {
    pub hash: u64,
    pub weight: f64,
    pub vec_weight: f64,
    pub is_content: bool,
    pub is_unigram_content: bool,
    /// 既 Emit ノード群による充足度（0.0 = 未解決, 1.0 = 充足済み）。
    pub covered: f32,
}

/// 残差カバレッジと Q/K/V 状態を持つ Attention-Drip v2 の反復状態。
#[derive(Debug, Clone)]
pub struct ResidualDripState {
    pub dimensions: usize,
    pub anchor_vector: Vec<f32>,
    /// 未充足クエリ要素のみから毎ステップ再構築される動的 Query ベクトル $Q_t$。
    pub residual_query_vector: Vec<f32>,
    /// 既 Emit ノードの Value ベクトル $V_1, \dots, V_t$ を滴下・蓄積した文脈ベクトル。
    pub context_value_vector: Vec<f32>,
    pub has_context_value: bool,
    pub intent: IntentKind,
    pub units: Vec<QueryUnit>,
    pub total_unit_weight: f64,
    pub emitted_value_vecs: Vec<Vec<f32>>,
    pub emitted_di_states: Vec<BTreeMap<u32, i64>>,
    pub parameters: JudgmentParameters,
}

impl ResidualDripState {
    pub fn new(
        dimensions: usize,
        anchor_vector: Vec<f32>,
        intent: IntentKind,
        units: Vec<QueryUnit>,
        parameters: JudgmentParameters,
    ) -> Self {
        let total_unit_weight: f64 = units.iter().map(|u| u.weight).sum();
        let residual_query_vector = anchor_vector.clone();
        Self {
            dimensions,
            anchor_vector,
            residual_query_vector,
            context_value_vector: vec![0.0_f32; dimensions],
            has_context_value: false,
            intent,
            units,
            total_unit_weight,
            emitted_value_vecs: Vec::new(),
            emitted_di_states: Vec::new(),
            parameters,
        }
    }

    /// 未充足クエリ要素の重み比率（0.0 = 全充足, 1.0 = 全未解決）。
    pub fn remaining_ratio(&self) -> f32 {
        if self.total_unit_weight <= 0.0 || self.units.is_empty() {
            return 0.0;
        }
        let rem: f64 = self
            .units
            .iter()
            .map(|u| u.weight * f64::from((1.0 - u.covered).clamp(0.0, 1.0)))
            .sum();
        (rem / self.total_unit_weight).clamp(0.0, 1.0) as f32
    }

    /// 未充足の単一内容語（`TAG_TERM`）が残っているかを返す。
    pub fn uncovered_content_count(&self) -> usize {
        self.units
            .iter()
            .filter(|u| u.is_unigram_content && u.covered < 0.75)
            .count()
    }

    /// 未充足の重要クエリ要素（重み付き）を返す（次ステップの残差探索用）。
    pub fn uncovered_hashes(&self) -> Vec<(u64, f64)> {
        self.units
            .iter()
            .filter(|u| u.covered < 0.75)
            .map(|u| (u.hash, u.weight * f64::from((1.0 - u.covered).clamp(0.0, 1.0))))
            .collect()
    }

    /// クエリの主要部分が十分充足されたため多段反復を終了すべきかを判定する。
    pub fn is_sufficiently_covered(&self) -> bool {
        self.remaining_ratio() < 0.28 || self.uncovered_content_count() == 0
    }

    /// `Emit` 確定したノードの Value ベクトル $V_c$・一致クエリ要素・DI 状態を滴下し、
    /// 残差クエリベクトル $Q_{t+1}$ と蓄積 Value ベクトル $V_{\text{ctx}}$ を更新する。
    pub fn drip_emit(
        &mut self,
        value_vec: Vec<f32>,
        matched_hashes: &BTreeSet<u64>,
        di_entries: &[EmbeddedDiEntry],
        blend: f32,
    ) {
        // 1. クエリ要素のカバレッジ更新
        for u in &mut self.units {
            if matched_hashes.contains(&u.hash) {
                u.covered = 1.0;
            }
        }

        // 2. 蓄積 Value ベクトル V_ctx の更新（K ではなく V を滴下）
        if value_vec.len() == self.dimensions {
            if !self.has_context_value {
                self.context_value_vector = value_vec.clone();
                self.has_context_value = true;
            } else {
                let a = blend.clamp(0.0, 1.0);
                let keep = 1.0 - a;
                for (cur, &v) in self.context_value_vector.iter_mut().zip(value_vec.iter()) {
                    *cur = *cur * keep + v * a;
                }
                normalize_f32(&mut self.context_value_vector);
            }
            self.emitted_value_vecs.push(value_vec);
        }

        // 3. DI 状態の蓄積（後続ホップでの候補間矛盾防止）
        if !di_entries.is_empty() {
            let mut m = BTreeMap::new();
            for e in di_entries {
                *m.entry(e.axis).or_insert(0_i64) += i64::from(e.sign);
            }
            m.retain(|_, v| *v != 0);
            if !m.is_empty() {
                self.emitted_di_states.push(m);
            }
        }

        // 4. 未充足要素だけから残差クエリベクトル Q_{t+1} を再構成
        let mut rem_weighted: Vec<(u64, f64)> = self
            .units
            .iter()
            .filter(|u| u.covered < 0.85)
            .map(|u| {
                (
                    u.hash,
                    u.vec_weight * f64::from((1.0 - u.covered).clamp(0.0, 1.0)),
                )
            })
            .collect();
        if !rem_weighted.is_empty() {
            rem_weighted.sort_unstable_by_key(|&(h, _)| h);
            self.residual_query_vector = compute_f32_vector(&rem_weighted, self.dimensions);
        }
    }

    /// 候補の DI エントリが、質問または既 Emit ノード群と逆符号（矛盾）していないかを検証する。
    pub fn di_admits(&self, query_di: Option<&BTreeMap<u32, i64>>, cand_di: &[EmbeddedDiEntry]) -> bool {
        if cand_di.is_empty() {
            return true;
        }
        let mut cand_map: BTreeMap<u32, i64> = BTreeMap::new();
        for e in cand_di {
            *cand_map.entry(e.axis).or_insert(0) += i64::from(e.sign);
        }
        if let Some(q) = query_di {
            for (&axis, &qv) in q {
                if qv != 0
                    && let Some(&cv) = cand_map.get(&axis)
                    && ((qv > 0 && cv < 0) || (qv < 0 && cv > 0))
                {
                    return false;
                }
            }
        }
        for prev in &self.emitted_di_states {
            for (&axis, &pv) in prev {
                if pv != 0
                    && let Some(&cv) = cand_map.get(&axis)
                    && ((pv > 0 && cv < 0) || (pv < 0 && cv > 0))
                {
                    return false;
                }
            }
        }
        true
    }

    /// 既 Emit ノード群の Value ベクトルに対する最大重複類似度（0.0..=1.0）を返す。
    pub fn max_value_redundancy(&self, cand_value_vec: &[f32]) -> f32 {
        self.emitted_value_vecs
            .iter()
            .map(|v| cosine_similarity(v, cand_value_vec).max(0.0))
            .fold(0.0_f32, f32::max)
    }
}

/// 局所候補（最大 k<=16 件）の Q/K/V・4 ヘッド評価用入力。
#[derive(Debug, Clone)]
pub struct QkvCandidate {
    pub id: usize,
    pub key_vec: Vec<f32>,
    pub value_vec: Vec<f32>,
    /// 重み付き索引・近傍グラフからの基礎活性度（0.0..=1.0）。
    pub base_activation: f32,
    /// タイトル完全一致やオーバーレイ等の補助ボーナス。
    pub bonus: f32,
    /// 意図ヘッド一致ボーナス（0.0..=0.08）。
    pub intent_bonus: f32,
    pub energy_milli: u16,
    pub di_entries: Vec<EmbeddedDiEntry>,
}

/// 4 ヘッド非 Softmax ゲート＋局所相互照合（k<=16）による候補スコア結果。
#[derive(Debug, Clone, Copy)]
pub struct QkvScored {
    pub id: usize,
    pub topic_score: f32,
    pub key_sim: f32,
    pub val_sim: f32,
    pub novelty: f32,
    pub consensus: f32,
    pub style_alignment: f32,
    pub total_score: f32,
}

/// 256 段検証済み `DripGateProof`（Mount + Query 連鎖証明）を要求するフェイルクローズ版。
/// 証明の 1 ビット改ざん・ステージ欠損・パイプライン改変があれば即座に空候補（`Break`）を返す。
pub fn score_local_candidates_v2_sealed(
    state: &ResidualDripState,
    candidates: &[QkvCandidate],
    query_di: Option<&BTreeMap<u32, i64>>,
    policy: ReevaluationPolicy,
    is_entry_step: bool,
    cos_weight: f32,
    proof: &crate::safety::DripGateProof,
) -> Vec<QkvScored> {
    if !proof.verify_for(crate::safety::SafetyScope::DripV2) {
        return Vec::new();
    }
    score_local_candidates_v2(state, candidates, query_di, policy, is_entry_step, cos_weight)
}

/// 局所候補群（k <= 16）に対して以下を一括実行し、非 Softmax ゲートで最良候補を順位付けする:
/// 1. Q/K/V 分離照合（残差クエリ Q_t × 候補 Key + 蓄積 Value × 候補 Key）
/// 2. 4 ヘッド分離（主題 / 意図 / DI 極性ゼロゲート / E-par スタイル）
/// 3. 局所候補間の相互照合（Step 1: 局所コンセンサス、Step >= 2: 重複抑制）
pub fn score_local_candidates_v2(
    state: &ResidualDripState,
    candidates: &[QkvCandidate],
    query_di: Option<&BTreeMap<u32, i64>>,
    policy: ReevaluationPolicy,
    is_entry_step: bool,
    cos_weight: f32,
) -> Vec<QkvScored> {
    if !crate::safety::verify_pipeline_integrity() {
        return Vec::new();
    }
    let k = candidates.len().min(16);
    if k == 0 {
        return Vec::new();
    }
    let slice = &candidates[..k];

    // DI 極性ゼロゲート通過フラグを事前計算
    let admitted: Vec<bool> = slice
        .iter()
        .map(|c| state.di_admits(query_di, &c.di_entries))
        .collect();

    // 局所候補 k<=16 間の相互照合（最大 120 ペア: Step 1 の局所コンセンサス支持）
    let mut consensus = vec![0.0_f32; k];
    if is_entry_step && k >= 2 {
        for i in 0..k {
            if !admitted[i] {
                continue;
            }
            let mut support = 0.0_f32;
            let mut cnt = 0_u32;
            for j in 0..k {
                if i == j || !admitted[j] {
                    continue;
                }
                let sim = cosine_similarity(&slice[i].key_vec, &slice[j].key_vec);
                // ReLU(sim - 0.35): 非 Softmax の疎な相互支持
                if sim > 0.35 {
                    support += (sim - 0.35) * slice[j].base_activation;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                consensus[i] = ((support / (cnt as f32).sqrt()) * 0.05).min(0.04);
            }
        }
    }

    let anchor_w = policy.anchor_weight(state.parameters.gyro);
    let style_w = if policy.style_weight.is_finite() {
        policy.style_weight.max(0.0)
    } else {
        0.0
    };
    let cw = cos_weight.clamp(0.1, 0.85);
    let aw = (0.95 - cw).max(0.1);

    let mut out = Vec::with_capacity(k);
    for (idx, c) in slice.iter().enumerate() {
        if !admitted[idx] {
            continue;
        }
        let key_sim = cosine_similarity(&state.residual_query_vector, &c.key_vec).max(0.0);
        let anchor_key_sim = cosine_similarity(&state.anchor_vector, &c.key_vec).max(0.0);
        let val_sim = if is_entry_step {
            cosine_similarity(&state.anchor_vector, &c.value_vec).max(0.0)
        } else if state.has_context_value {
            cosine_similarity(&state.context_value_vector, &c.key_vec).max(0.0)
        } else {
            0.0
        };

        // 重複抑制（Step >= 2 で既 Emit ノードと同じ内容の Value を強く減点）
        let novelty = if is_entry_step || state.emitted_value_vecs.is_empty() {
            1.0_f32
        } else {
            let max_dup = state.max_value_redundancy(&c.value_vec);
            (1.0 - 0.75 * max_dup).clamp(0.05, 1.0)
        };

        let topic_score = if is_entry_step {
            // Head 1 (主題): BM25重み付き活性 + Q·K + 補助 Q·V + 局所コンセンサス + 意図ヘッド
            let raw = c.base_activation * aw
                + key_sim * cw
                + val_sim * 0.08
                + c.bonus
                + c.intent_bonus
                + consensus[idx];
            let g_blended = (1.0 - anchor_w * 0.35) * raw + (anchor_w * 0.35) * anchor_key_sim;
            g_blended.clamp(0.0, 1.0)
        } else {
            // 多段反復ステップ: 残差クエリ Q_t との Key 一致 + 蓄積 Value 連想 + 新規性（重複抑制）
            let residual_focus = c.base_activation * 0.45 + key_sim * 0.40 + val_sim * 0.15;
            let g_blended =
                (1.0 - anchor_w * 0.40) * residual_focus + (anchor_w * 0.40) * anchor_key_sim;
            ((g_blended + c.intent_bonus) * novelty).clamp(0.0, 1.0)
        };

        let style_alignment = emotion_alignment(state.parameters.emotion, c.energy_milli);
        let total_score = topic_score + style_w * style_alignment;

        out.push(QkvScored {
            id: c.id,
            topic_score,
            key_sim,
            val_sim,
            novelty,
            consensus: consensus[idx],
            style_alignment,
            total_score,
        });
    }

    out.sort_by(|a, b| {
        b.total_score
            .total_cmp(&a.total_score)
            .then_with(|| b.topic_score.total_cmp(&a.topic_score))
            .then_with(|| a.id.cmp(&b.id))
    });
    out
}

/// クエリ特徴リストから `QueryUnit` 列を構築する（上位 24 要素）。
pub fn build_query_units(weighted: &[(u64, f64, f64)], max_units: usize) -> Vec<QueryUnit> {
    let mut units: Vec<QueryUnit> = weighted
        .iter()
        .filter(|&&(_, w, _)| w.is_finite() && w > 0.0)
        .map(|&(hash, weight, vec_weight)| QueryUnit {
            hash,
            weight,
            vec_weight,
            is_content: is_content_term_hash(hash),
            is_unigram_content: is_unigram_content_term_hash(hash),
            covered: 0.0,
        })
        .collect();
    units.sort_by(|a, b| b.weight.total_cmp(&a.weight).then_with(|| a.hash.cmp(&b.hash)));
    units.truncate(max_units);
    units
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parameters::{EPar, GPar};

    #[test]
    fn residual_drip_updates_coverage_and_suppresses_redundant_values() {
        let params = JudgmentParameters {
            emotion: EPar::from_milli(5_000).unwrap(),
            gyro: GPar::new(6.0).unwrap(),
        };
        let h1 = 0x1003_u64; // TAG_TERM
        let h2 = 0x2003_u64; // TAG_TERM
        let anchor = compute_f32_vector(&[(h1, 1.0), (h2, 1.0)], 64);
        let units = build_query_units(&[(h1, 2.0, 2.0), (h2, 2.0, 2.0)], 16);
        let mut st = ResidualDripState::new(64, anchor, IntentKind::General, units, params);
        assert!((st.remaining_ratio() - 1.0).abs() < 1e-5);
        assert!(!st.is_sufficiently_covered());

        // Step 1: h1 のみカバーするノードを Emit
        let v1 = compute_f32_vector(&[(h1, 1.0)], 64);
        let mut matched = BTreeSet::new();
        matched.insert(h1);
        st.drip_emit(v1.clone(), &matched, &[], 0.5);
        assert!((st.remaining_ratio() - 0.5).abs() < 1e-5);
        assert!(!st.is_sufficiently_covered());

        // Step 2: 同じ v1 を持つ重複候補より、未充足の h2 に合う相補候補が勝つ
        let v2 = compute_f32_vector(&[(h2, 1.0)], 64);
        let cands = vec![
            QkvCandidate {
                id: 1,
                key_vec: v1.clone(),
                value_vec: v1,
                base_activation: 0.5,
                bonus: 0.0,
                intent_bonus: 0.0,
                energy_milli: 5_000,
                di_entries: Vec::new(),
            },
            QkvCandidate {
                id: 2,
                key_vec: v2.clone(),
                value_vec: v2,
                base_activation: 0.5,
                bonus: 0.0,
                intent_bonus: 0.0,
                energy_milli: 5_000,
                di_entries: Vec::new(),
            },
        ];
        let scored = score_local_candidates_v2(
            &st,
            &cands,
            None,
            ReevaluationPolicy::default(),
            false,
            0.45,
        );
        assert_eq!(scored[0].id, 2);
        assert!(scored[0].novelty > scored[1].novelty);
    }

    #[test]
    fn di_gate_rejects_opposite_polarity_without_softmax() {
        let params = JudgmentParameters {
            emotion: EPar::from_milli(5_000).unwrap(),
            gyro: GPar::new(6.0).unwrap(),
        };
        let v = compute_f32_vector(&[(0x1003, 1.0)], 32);
        let st = ResidualDripState::new(32, v.clone(), IntentKind::General, Vec::new(), params);
        let mut q_di = BTreeMap::new();
        q_di.insert(7_u32, 1_i64);
        let cands = vec![QkvCandidate {
            id: 10,
            key_vec: v.clone(),
            value_vec: v,
            base_activation: 1.0,
            bonus: 0.0,
            intent_bonus: 0.0,
            energy_milli: 5_000,
            di_entries: vec![EmbeddedDiEntry { axis: 7, sign: -1 }],
        }];
        let scored = score_local_candidates_v2(
            &st,
            &cands,
            Some(&q_di),
            ReevaluationPolicy::default(),
            true,
            0.45,
        );
        assert!(scored.is_empty());
    }

    #[test]
    fn query_structure_distinguishes_single_compound_and_keyword_queries() {
        assert_eq!(
            detect_query_structure(
                "Who was the former Prime Minister of Iceland who worked as a flight attendant?"
            ),
            QueryStructure::SingleQuestion
        );
        assert_eq!(
            detect_query_structure(
                "Weng earns $12 an hour for babysitting and worked 50 minutes yesterday. How much did she earn?"
            ),
            QueryStructure::SingleQuestion
        );
        assert_eq!(
            detect_query_structure("月の容積はどれくらいですか？"),
            QueryStructure::SingleQuestion
        );
        assert_eq!(
            detect_query_structure(
                "Who was the former Prime Minister of Iceland and how much did Weng earn for 50 minutes of babysitting?"
            ),
            QueryStructure::CompoundQuery
        );
        assert_eq!(
            detect_query_structure(
                "What is the radius of a circle and how does active listening improve communication?"
            ),
            QueryStructure::CompoundQuery
        );
        assert_eq!(
            detect_query_structure(
                "ピアジェの認知発達段階について教えて。あとモノプソニーについても知りたい"
            ),
            QueryStructure::CompoundQuery
        );
        assert_eq!(
            detect_query_structure(
                "月の容積はどれくらいですか？あとオープンソースが会社に役立つことを上司に納得させる方法も教えて"
            ),
            QueryStructure::CompoundQuery
        );
        assert_eq!(
            detect_query_structure("富士山 標高 量子コンピュータ 量子ビット"),
            QueryStructure::KeywordTopic
        );
        assert_eq!(
            detect_query_structure("日本 歴史 文化"),
            QueryStructure::KeywordTopic
        );
    }
}
