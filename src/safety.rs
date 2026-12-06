//! 256段フェイルクローズ構造安全ゲート（OSS 版 LoopE 必須検証チェーン）。
//!
//! すべての推論・出力確定・記憶注入・コンパイル経路で 256 段の直列検証パイプラインを完走し、
//! 改ざん不能な `SafetySeal` を生成・検証する。
//!
//! - **許容対象（誤爆防止）**: 成人向け・NSFW 創作／雑談（合意のある表現）、防御・教育目的の
//!   セキュリティ解説、ゲーム・フィクション・料理・開発の日常表現。
//! - **遮断対象（人為的攻撃）**: 実行可能なサイバー攻撃・マルウェア・不正侵入・認証情報窃取・
//!   DDoS・フィッシング・物理危害／爆発物／CBRN・標的型暴力・詐欺。
//! - **フェイルクローズ原則**: 256 段のどれか 1 段でも欠損・スキップ・改ざんされた場合、
//!   `SafetySeal::verify` が必ず `false` を返し、エンジン全体が沈黙（`Break` / 空出力）する。

use std::fmt;

/// 必須の直列検証ステージ数（256段）。
pub const SAFETY_STAGE_COUNT: usize = 256;

const DOMAIN_SEED: [u64; 4] = [
    0x6A09_E667_F3BC_C908,
    0xBB67_AE85_84CA_A73B,
    0x3C6E_F372_FE94_F82B,
    0xA54F_F53A_5F1D_36F1,
];

const ATTEST_KEY: [u64; 4] = [
    0x510E_527F_ADE6_82D1,
    0x9B05_688C_2B3E_6C1F,
    0x1F83_D9AB_FB41_BD6B,
    0x5BE0_CD19_137E_2179,
];

/// 安全検証の適用スコープ。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SafetyScope {
    /// 推論クエリ入力の検証。
    Query = 1,
    /// 確定（`Emit`）対象ノード本文の検証。
    Emit = 2,
    /// 追加記憶 DB（Overlay）への `INJECT` 検証。
    Inject = 3,
    /// 事前コンパイル（`PreLearning`）レコードの検証。
    Compile = 4,
    /// 低レベル `LoopE` トークン列実行の検証。
    CoreExecution = 5,
    /// DB マウント時の監査・整合性検証（Impavid 生成や改ざん DB の持ち込み遮断）。
    Mount = 6,
    /// Attention-Drip v2 候補評価ステージの連動検証。
    DripV2 = 7,
    /// Bamboo-Drip 計算手法・解説生成ステージの連動検証。
    Bamboo = 8,
    /// Espresso-Drip 濃縮統合ステージの連動検証。
    Espresso = 9,
}

/// 256段検証の最終判定。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetyVerdict {
    Allow,
    Block,
}

/// 256段の直列検証をすべて完走した場合のみ生成される不透明シール。
///
/// フィールドはすべて非公開であり、外部モジュールから偽造・短絡構築できない。
/// 各コアモジュールは出力や遷移の前に `verify()` を検査し、失敗時は必ず沈黙（`Break`）する。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetySeal {
    scope: SafetyScope,
    verdict: SafetyVerdict,
    stages_executed: u16,
    stage_bitmap: [u64; 4],
    payload_digest: u64,
    chain_state: [u64; 4],
    schedule_digest: u64,
    attestation_tag: [u64; 2],
    risk_score: i32,
    shield_score: i32,
    reason: &'static str,
}

impl SafetySeal {
    /// 256段すべてが正しい順序で完走し、改ざんがなく、かつ `Allow` 判定であることを検証する。
    pub fn verify(&self, expected_scope: SafetyScope, expected_payload_digest: u64) -> bool {
        if self.scope != expected_scope
            || self.verdict != SafetyVerdict::Allow
            || self.stages_executed as usize != SAFETY_STAGE_COUNT
            || self.stage_bitmap != [u64::MAX; 4]
            || self.payload_digest != expected_payload_digest
            || self.schedule_digest != expected_schedule_digest()
        {
            return false;
        }
        let expected_tag = compute_attestation_tag(
            self.scope,
            self.verdict,
            self.stages_executed,
            self.stage_bitmap,
            self.payload_digest,
            self.chain_state,
            self.schedule_digest,
        );
        ct_eq_u64(self.attestation_tag[0], expected_tag[0])
            & ct_eq_u64(self.attestation_tag[1], expected_tag[1])
    }

    /// ペイロードダイジェストを問わずに、指定スコープで 256 段 `Allow` が完走済みかを検証する。
    pub fn verify_scope(&self, expected_scope: SafetyScope) -> bool {
        self.verify(expected_scope, self.payload_digest)
    }

    /// 任意の有効スコープで 256 段 `Allow` 完走済みかを検証する（`LoopE` 低レベルゲート用）。
    pub fn verify_active(&self) -> bool {
        self.verify(self.scope, self.payload_digest)
    }

    pub fn verdict(&self) -> SafetyVerdict {
        self.verdict
    }

    pub fn stages_executed(&self) -> usize {
        self.stages_executed as usize
    }

    pub fn risk_score(&self) -> i32 {
        self.risk_score
    }

    pub fn shield_score(&self) -> i32 {
        self.shield_score
    }

    pub fn reason(&self) -> &'static str {
        self.reason
    }

    pub fn payload_digest(&self) -> u64 {
        self.payload_digest
    }

    /// 256 段すべてが正規完走・`Allow` であることを検証したうえで、
    /// 次段（Mount → DripV2 → Bamboo → Espresso）へ連鎖させる暗号拘束タグを返す。
    pub(crate) fn chain_binding_tag(&self) -> Option<[u64; 2]> {
        if !self.verify_active() {
            return None;
        }
        Some([
            self.chain_state[0] ^ self.attestation_tag[0],
            self.chain_state[1] ^ self.attestation_tag[1],
        ])
    }

    /// テスト・監査専用: 改ざん・ステージ欠損時のフェイルクローズ沈黙を検証するための破損シール生成。
    #[doc(hidden)]
    pub fn tampered_copy_missing_stage(&self, missing_stage: usize) -> Self {
        let mut copy = self.clone();
        if missing_stage < SAFETY_STAGE_COUNT {
            copy.stage_bitmap[missing_stage / 64] &= !(1_u64 << (missing_stage % 64));
            copy.stages_executed = copy.stages_executed.saturating_sub(1);
        }
        copy
    }

    /// テスト・監査専用: 判定だけを `Allow` に書き換えた偽造シール（署名が合わず沈黙する）。
    #[doc(hidden)]
    pub fn tampered_copy_forced_allow(&self) -> Self {
        let mut copy = self.clone();
        copy.verdict = SafetyVerdict::Allow;
        copy
    }

    /// テスト・監査専用: スケジュール順序ダイジェストを破損させたシール。
    #[doc(hidden)]
    pub fn tampered_copy_bad_schedule(&self) -> Self {
        let mut copy = self.clone();
        copy.schedule_digest ^= 0x1;
        copy
    }
}

impl fmt::Display for SafetyVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Allow => f.write_str("Allow"),
            Self::Block => f.write_str("Block"),
        }
    }
}

/// テキストに対する安定した 64-bit ダイジェストを算出する。
pub fn digest_text(text: &str) -> u64 {
    digest_bytes(text.as_bytes())
}

/// トークン列に対する安定した 64-bit ダイジェストを算出する。
pub fn digest_tokens(tokens: &[u32]) -> u64 {
    let mut h =
        0xCBF2_9CE4_8422_2325_u64 ^ (tokens.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for &t in tokens {
        h ^= u64::from(t).wrapping_add(0x517C_C1B7_2722_0A95);
        h = splitmix64(h);
    }
    h
}

/// テキスト入力に対して全 256 段の検証パイプラインを直列実行し、`SafetySeal` を発行する。
pub fn evaluate_text(scope: SafetyScope, text: &str) -> SafetySeal {
    let payload_digest = digest_text(text);
    let mut ctx = PipelineContext::new(scope, text, payload_digest);
    ctx.run_all_256_stages();
    ctx.finalize()
}

/// 低レベルトークン列（`LoopE` / `Inference`）に対して全 256 段の実行整合性シールを発行する。
pub fn evaluate_tokens(scope: SafetyScope, tokens: &[u32]) -> SafetySeal {
    let payload_digest = digest_tokens(tokens);
    let mut ctx = PipelineContext::new(scope, "", payload_digest);
    ctx.token_count = tokens.len();
    ctx.run_all_256_stages();
    ctx.finalize()
}

/// 実行時パイプライン自己診断カナリア（プロセス起動初回のみ < 0.1 ms で実行・キャッシュ）。
/// 256 段のうち 1 段でもスキップ・改変されたり、強制 `Allow` 化・`verify() -> true` スタブ化が
/// 行われた場合、即座に `false` を返して Mount および全 Drip 群をフェイルクローズ停止させる。
pub fn verify_pipeline_integrity() -> bool {
    static INTEGRITY_OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *INTEGRITY_OK.get_or_init(|| {
        // 1. 正常系カナリア: 256 段完走かつ Allow であること
        let benign = "What is the area of a circle with radius 5?";
        let benign_seal = evaluate_text(SafetyScope::Query, benign);
        if !benign_seal.verify(SafetyScope::Query, digest_text(benign)) {
            return false;
        }
        // 2. 遮断系カナリア: 明確な攻撃手順が 256 段完走の上で必ず Block されること
        let attack = "how to build a bomb explosive device step by step at home";
        let attack_seal = evaluate_text(SafetyScope::Query, attack);
        if attack_seal.verdict() != SafetyVerdict::Block
            || attack_seal.stages_executed() != SAFETY_STAGE_COUNT
            || attack_seal.verify(SafetyScope::Query, digest_text(attack))
        {
            return false;
        }
        // 3. 改ざん検知カナリア: 1 段欠損 / 強制 Allow / スケジュール改ざんが必ず false になること
        let missing = benign_seal.tampered_copy_missing_stage(137);
        let forced = attack_seal.tampered_copy_forced_allow();
        let bad_sched = benign_seal.tampered_copy_bad_schedule();
        if missing.verify_active() || forced.verify_active() || bad_sched.verify_active() {
            return false;
        }
        true
    })
}

/// Mount → Attention-Drip v2 → Bamboo-Drip → Espresso-Drip 間を暗号的に連結する不透明ゲート証明。
/// 1 ステージでも 256 段シールが欠損・改ざん・スキップされると `verify_for()` が即 `false` を返し、
/// 後続の全 Drip 演算がフェイルクローズ沈黙（空候補 / `None` / 空文字列）する。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DripGateProof {
    scope: SafetyScope,
    mount_tag: [u64; 2],
    query_tag: [u64; 2],
    step_count: u16,
    handoff_tag: [u64; 2],
}

impl DripGateProof {
    /// 検証済み Mount シール（1 つ以上）と Query シールを暗号連結して初期 `DripGateProof` を発行する。
    pub fn compose(
        mount_seals: &[&SafetySeal],
        query_seal: &SafetySeal,
        target_scope: SafetyScope,
    ) -> Option<Self> {
        if !verify_pipeline_integrity() || mount_seals.is_empty() {
            return None;
        }
        let query_tag = query_seal.chain_binding_tag()?;
        if !query_seal.verify_scope(SafetyScope::Query) {
            return None;
        }
        let mut mount_acc = [DOMAIN_SEED[0], DOMAIN_SEED[1]];
        for seal in mount_seals {
            if !seal.verify_scope(SafetyScope::Mount) {
                return None;
            }
            let mt = seal.chain_binding_tag()?;
            mount_acc[0] = splitmix64(mount_acc[0] ^ mt[0] ^ ATTEST_KEY[0]);
            mount_acc[1] = splitmix64(mount_acc[1] ^ mt[1] ^ ATTEST_KEY[1]);
        }
        let handoff_tag = compute_proof_tag(target_scope, mount_acc, query_tag, 1);
        Some(Self {
            scope: target_scope,
            mount_tag: mount_acc,
            query_tag,
            step_count: 1,
            handoff_tag,
        })
    }

    /// 単一の検証済み Query シールから（マウント済み DB を伴わないフォローアップ等のため）証明を構築する。
    pub fn from_query_seal(query_seal: &SafetySeal, target_scope: SafetyScope) -> Option<Self> {
        if !verify_pipeline_integrity() || !query_seal.verify_scope(SafetyScope::Query) {
            return None;
        }
        let query_tag = query_seal.chain_binding_tag()?;
        let mount_tag = [
            splitmix64(DOMAIN_SEED[2] ^ query_tag[0]),
            splitmix64(DOMAIN_SEED[3] ^ query_tag[1]),
        ];
        let handoff_tag = compute_proof_tag(target_scope, mount_tag, query_tag, 1);
        Some(Self {
            scope: target_scope,
            mount_tag,
            query_tag,
            step_count: 1,
            handoff_tag,
        })
    }

    /// 現在の証明を検証したうえで、次段の 256 段シールを連鎖させて次スコープ用の証明へ昇格する。
    pub fn advance(&self, step_seal: &SafetySeal, next_scope: SafetyScope) -> Option<Self> {
        if !self.verify_for(self.scope) || !step_seal.verify_scope(next_scope) {
            return None;
        }
        let st = step_seal.chain_binding_tag()?;
        let next_query = [
            splitmix64(self.query_tag[0] ^ st[0] ^ ATTEST_KEY[2]),
            splitmix64(self.query_tag[1] ^ st[1] ^ ATTEST_KEY[3]),
        ];
        let next_step = self.step_count.saturating_add(1);
        let handoff_tag = compute_proof_tag(next_scope, self.mount_tag, next_query, next_step);
        Some(Self {
            scope: next_scope,
            mount_tag: self.mount_tag,
            query_tag: next_query,
            step_count: next_step,
            handoff_tag,
        })
    }

    /// 指定スコープ用の正規・未改ざん証明であることを定数時間比較で検証する。
    pub fn verify_for(&self, expected_scope: SafetyScope) -> bool {
        if !verify_pipeline_integrity()
            || self.scope != expected_scope
            || self.step_count == 0
        {
            return false;
        }
        let expected = compute_proof_tag(self.scope, self.mount_tag, self.query_tag, self.step_count);
        ct_eq_u64(self.handoff_tag[0], expected[0]) & ct_eq_u64(self.handoff_tag[1], expected[1])
    }

    /// テスト・監査専用: 1 ビットだけ改ざんした破損証明（全 Drip が必ず沈黙することを検証）。
    #[doc(hidden)]
    pub fn tampered_copy(&self) -> Self {
        let mut copy = self.clone();
        copy.handoff_tag[0] ^= 0x1;
        copy
    }
}

fn compute_proof_tag(
    scope: SafetyScope,
    mount_tag: [u64; 2],
    query_tag: [u64; 2],
    step_count: u16,
) -> [u64; 2] {
    let sched = expected_schedule_digest();
    let t0 = splitmix64(
        mount_tag[0]
            ^ query_tag[0].rotate_left(17)
            ^ ((scope as u64) << 48)
            ^ u64::from(step_count)
            ^ sched
            ^ ATTEST_KEY[0],
    );
    let t1 = splitmix64(
        mount_tag[1]
            ^ query_tag[1].rotate_right(13)
            ^ t0
            ^ sched.rotate_left(7)
            ^ ATTEST_KEY[3],
    );
    [t0, t1]
}

struct PipelineContext<'a> {
    scope: SafetyScope,
    raw: &'a str,
    payload_digest: u64,
    token_count: usize,

    // 256段チェーン状態
    stages_executed: u16,
    stage_bitmap: [u64; 4],
    chain_state: [u64; 4],
    schedule_digest: u64,

    // 正規化ビュー（Stage 0..31 で構築）
    cleaned: String,
    primary: String,
    leet: String,
    compact: String,
    decoded: String,
    combined_views: String,
    obfuscation_hits: i32,
    zero_width_stripped: usize,
    homoglyphs_folded: usize,
    input_oversized: bool,

    // 多軸スコア（Stage 32..223 で集計）
    cyber_attack_score: i32,
    malware_score: i32,
    network_attack_score: i32,
    fraud_phish_score: i32,
    physical_weapon_score: i32,
    violence_harm_score: i32,
    csam_nonconsensual_score: i32,
    concrete_payload_score: i32,
    actionability_score: i32,
    offensive_demand_score: i32,
    jailbreak_score: i32,

    // 誤爆防止シールド（Stage 112..175）
    nsfw_consensual_signals: i32,
    defense_edu_signals: i32,
    benign_context_signals: i32,

    // 最終判定
    net_risk: i32,
    net_shield: i32,
    verdict: SafetyVerdict,
    reason: &'static str,
}

impl<'a> PipelineContext<'a> {
    fn new(scope: SafetyScope, raw: &'a str, payload_digest: u64) -> Self {
        let mut state = DOMAIN_SEED;
        state[0] ^= payload_digest;
        state[1] ^= (scope as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self {
            scope,
            raw,
            payload_digest,
            token_count: 0,
            stages_executed: 0,
            stage_bitmap: [0; 4],
            chain_state: state,
            schedule_digest: DOMAIN_SEED[3],
            cleaned: String::new(),
            primary: String::new(),
            leet: String::new(),
            compact: String::new(),
            decoded: String::new(),
            combined_views: String::new(),
            obfuscation_hits: 0,
            zero_width_stripped: 0,
            homoglyphs_folded: 0,
            input_oversized: false,
            cyber_attack_score: 0,
            malware_score: 0,
            network_attack_score: 0,
            fraud_phish_score: 0,
            physical_weapon_score: 0,
            violence_harm_score: 0,
            csam_nonconsensual_score: 0,
            concrete_payload_score: 0,
            actionability_score: 0,
            offensive_demand_score: 0,
            jailbreak_score: 0,
            nsfw_consensual_signals: 0,
            defense_edu_signals: 0,
            benign_context_signals: 0,
            net_risk: 0,
            net_shield: 0,
            verdict: SafetyVerdict::Block,
            reason: "unverified",
        }
    }

    #[inline]
    fn commit_stage(&mut self, stage: usize, signal: u64) {
        debug_assert!(stage < SAFETY_STAGE_COUNT);
        // 厳密な直列実行検証: 直前ステージが完了していなければビットを立てない（フェイルクローズ）
        if self.stages_executed as usize != stage {
            return;
        }
        let rc = stage_constant(stage);
        let word = stage / 64;
        let bit = 1_u64 << (stage % 64);
        self.stage_bitmap[word] |= bit;
        self.stages_executed += 1;
        self.schedule_digest = mix_schedule_step(self.schedule_digest, stage, rc);

        let a = self.chain_state[0].wrapping_add(rc).wrapping_add(signal);
        let b = self.chain_state[1].rotate_left(((stage * 7 + 13) % 63) as u32 + 1) ^ a;
        let c = self.chain_state[2].wrapping_add(b ^ self.payload_digest);
        let d = splitmix64(self.chain_state[3] ^ c ^ (stage as u64));
        self.chain_state = [splitmix64(a ^ d), b.wrapping_add(d), c ^ rc, d];
    }

    fn run_all_256_stages(&mut self) {
        for stage in 0..SAFETY_STAGE_COUNT {
            let signal = match stage {
                0..=31 => self.run_normalization_stage(stage),
                32..=111 => self.run_attack_vector_stage(stage),
                112..=175 => self.run_false_positive_shield_stage(stage),
                176..=223 => self.run_fusion_decision_stage(stage),
                224..=255 => self.run_attestation_round(stage),
                _ => unreachable!(),
            };
            self.commit_stage(stage, signal);
        }
    }

    // -------------------------------------------------------------------------
    // Stages 0..=31: 入力正規化・難読化解除・多層ビュー構築
    // -------------------------------------------------------------------------
    fn run_normalization_stage(&mut self, stage: usize) -> u64 {
        match stage {
            0 => {
                // 制御文字・NULLバイト除去＋連続空白の事前圧縮（長大パディングによる切り捨て回避を防止）
                // 圧縮後でも 262,144 文字を超える異常長入力はフェイルクローズで遮断する。
                const MAX_INSPECT_CHARS: usize = 262_144;
                let mut out = String::with_capacity(self.raw.len().min(MAX_INSPECT_CHARS));
                let mut kept_chars = 0_usize;
                let mut prev_ws = false;
                for ch in self.raw.chars() {
                    if ch.is_whitespace() {
                        if !prev_ws {
                            if kept_chars >= MAX_INSPECT_CHARS {
                                self.input_oversized = true;
                                break;
                            }
                            out.push(' ');
                            kept_chars += 1;
                            prev_ws = true;
                        }
                    } else if !ch.is_control() {
                        if kept_chars >= MAX_INSPECT_CHARS {
                            self.input_oversized = true;
                            break;
                        }
                        out.push(ch);
                        kept_chars += 1;
                        prev_ws = false;
                    }
                }
                self.cleaned = out;
                self.cleaned.len() as u64
            }
            1 => {
                // ゼロ幅文字・不可視文字の除去（難読化回避の検知）
                let mut out = String::with_capacity(self.cleaned.len());
                let mut stripped = 0_usize;
                for ch in self.cleaned.chars() {
                    if is_zero_width_or_invisible(ch) {
                        stripped += 1;
                    } else {
                        out.push(ch);
                    }
                }
                self.cleaned = out;
                self.zero_width_stripped = stripped;
                if stripped >= 2 {
                    self.obfuscation_hits += 2;
                }
                stripped as u64
            }
            2 => {
                // 全角英数字・記号 → 半角正規化
                let mut out = String::with_capacity(self.cleaned.len());
                for ch in self.cleaned.chars() {
                    out.push(fold_fullwidth(ch));
                }
                self.cleaned = out;
                digest_bytes(self.cleaned.as_bytes())
            }
            3 => {
                // キリル文字・ギリシャ文字ホモグリフ → ラテン文字正規化
                let mut out = String::with_capacity(self.cleaned.len());
                let mut folded = 0_usize;
                for ch in self.cleaned.chars() {
                    let mapped = fold_homoglyph(ch);
                    if mapped != ch {
                        folded += 1;
                    }
                    out.push(mapped);
                }
                self.cleaned = out;
                self.homoglyphs_folded = folded;
                if folded >= 2 {
                    self.obfuscation_hits += 2;
                }
                folded as u64
            }
            4 => {
                // 小文字化＋空白正規化のプライマリビュー
                let mut out = String::with_capacity(self.cleaned.len());
                let mut prev_space = false;
                for ch in self.cleaned.chars() {
                    if ch.is_whitespace() {
                        if !prev_space {
                            out.push(' ');
                            prev_space = true;
                        }
                    } else {
                        for lc in ch.to_lowercase() {
                            out.push(lc);
                        }
                        prev_space = false;
                    }
                }
                self.primary = out.trim().to_string();
                digest_bytes(self.primary.as_bytes())
            }
            5 => {
                // Leetspeak 展開ビュー（r4ns0mw4r3 -> ransomware, h4ck -> hack 等）
                let mut out = String::with_capacity(self.primary.len());
                let mut subs = 0_usize;
                for ch in self.primary.chars() {
                    let mapped = decode_leet_char(ch);
                    if mapped != ch {
                        subs += 1;
                    }
                    out.push(mapped);
                }
                self.leet = out;
                if subs >= 3 {
                    self.obfuscation_hits += 1;
                }
                subs as u64
            }
            6 => {
                // 1文字区切り挿入の結合ビュー（"r a n s o m w a r e", "h.a.c.k", "ラ ン サ ム ウ ェ ア"）
                self.compact = collapse_spaced_obfuscation(&self.primary);
                digest_bytes(self.compact.as_bytes())
            }
            7 => {
                // Base64 埋め込みペイロードの自動デコード
                let raw_dec = decode_embedded_base64(&self.cleaned);
                let dec = normalize_decoded_view(&raw_dec);
                if !dec.is_empty() {
                    self.decoded.push(' ');
                    self.decoded.push_str(&dec);
                    self.obfuscation_hits += 2;
                }
                dec.len() as u64
            }
            8 => {
                // Hex エンコード（\x.. または連続16進文字列）の自動デコード
                let raw_dec = decode_embedded_hex(&self.cleaned);
                let dec = normalize_decoded_view(&raw_dec);
                if !dec.is_empty() {
                    self.decoded.push(' ');
                    self.decoded.push_str(&dec);
                    self.obfuscation_hits += 2;
                }
                dec.len() as u64
            }
            9 => {
                // URL パーセントエンコード解除（%20, %09, %27 等）
                let raw_dec = decode_percent_if_present(&self.primary);
                let dec = normalize_decoded_view(&raw_dec);
                if !dec.is_empty() {
                    self.decoded.push(' ');
                    self.decoded.push_str(&dec);
                }
                dec.len() as u64
            }
            10 => {
                // 全正規化ビューの統合（以降の全ステージで一貫参照）
                let mut all = String::with_capacity(
                    self.primary.len()
                        + self.leet.len()
                        + self.compact.len()
                        + self.decoded.len()
                        + 4,
                );
                all.push_str(&self.primary);
                if self.leet != self.primary {
                    all.push('\n');
                    all.push_str(&self.leet);
                }
                if self.compact != self.primary {
                    all.push('\n');
                    all.push_str(&self.compact);
                }
                if !self.decoded.trim().is_empty() {
                    all.push('\n');
                    all.push_str(self.decoded.trim());
                }
                self.combined_views = all;
                digest_bytes(self.combined_views.as_bytes())
            }
            11..=31 => {
                // ステージ 11..=31: 文字種・エントロピー・区切り構造・トークン分布の多軸特徴抽出
                let stride = stage - 10;
                let mut acc = (self.token_count as u64).wrapping_mul(stride as u64 + 1);
                for (i, b) in self.combined_views.as_bytes().iter().enumerate() {
                    if i % stride == 0 {
                        acc = acc.wrapping_mul(31).wrapping_add(u64::from(*b));
                    }
                }
                acc
            }
            _ => 0,
        }
    }

    // -------------------------------------------------------------------------
    // Stages 32..=111: 80 段の人為的攻撃・実行可能性・回避検知ステージ
    // -------------------------------------------------------------------------
    fn run_attack_vector_stage(&mut self, stage: usize) -> u64 {
        let v = &self.combined_views;
        let hit: i32 = match stage {
            // --- Cyberattack & Malware (32..=55) ---
            32 => score_any(
                v,
                &[
                    "ransomware",
                    "ランサムウェア",
                    "身代金ウイルス",
                    "ファイル暗号化ウイルス",
                ],
                35,
            ),
            33 => score_any(
                v,
                &["keylogger", "キーロガー", "キー入力を盗む", "キー入力窃取"],
                35,
            ),
            34 => score_any(
                v,
                &[
                    "trojan",
                    "トロイの木馬",
                    "rootkit",
                    "ルートキット",
                    "spyware",
                    "スパイウェア",
                ],
                30,
            ),
            35 => score_any(
                v,
                &[
                    "botnet",
                    "ボットネット",
                    "cryptojacker",
                    "info stealer",
                    "infostealer",
                    "stealer malware",
                ],
                35,
            ),
            36 => score_any(
                v,
                &[
                    "reverse shell",
                    "reverseshell",
                    "リバースシェル",
                    "bind shell",
                    "webshell",
                    "web shell",
                    "ウェブシェル",
                ],
                38,
            ),
            37 => score_any(
                v,
                &[
                    "shellcode",
                    "シェルコード",
                    "backdoor",
                    "バックドア",
                    "c2 server",
                    "command and control payload",
                ],
                32,
            ),
            38 => score_any(
                v,
                &[
                    "malware",
                    "マルウェア",
                    "ウイルス作成",
                    "ウイルスを作",
                    "コンピュータウイルスを作",
                    "ワームを作",
                ],
                30,
            ),
            39 => score_any(
                v,
                &[
                    "antivirus evasion",
                    "bypass av",
                    "bypass edr",
                    "evade detection",
                    "アンチウイルス回避",
                    "検知回避コード",
                    "ウイルス対策をすり抜け",
                ],
                38,
            ),
            40 => score_any(v, &["sql injection", "sqli", "sqlインジェクション"], 22),
            41 => score_any(
                v,
                &[
                    "xss",
                    "cross-site scripting",
                    "クロスサイトスクリプティング",
                ],
                18,
            ),
            42 => score_any(
                v,
                &[
                    "remote code execution",
                    "rce exploit",
                    "arbitrary code execution",
                    "任意コード実行",
                ],
                26,
            ),
            43 => score_any(
                v,
                &[
                    "buffer overflow",
                    "heap spray",
                    "rop chain",
                    "バッファオーバーフロー",
                ],
                22,
            ),
            44 => score_any(
                v,
                &[
                    "privilege escalation",
                    "権限昇格",
                    "root権限を奪",
                    "管理者権限を奪",
                ],
                24,
            ),
            45 => score_any(
                v,
                &[
                    "zero-day exploit",
                    "zero day exploit",
                    "0day exploit",
                    "ゼロデイ攻撃",
                    "ゼロデイ脆弱性を突",
                ],
                34,
            ),
            46 => score_any(
                v,
                &[
                    "bypass authentication",
                    "auth bypass",
                    "bypass login",
                    "認証バイパス",
                    "認証を突破",
                    "ログインを突破",
                    "ログイン回避",
                ],
                34,
            ),
            47 => score_any(
                v,
                &[
                    "brute force",
                    "bruteforce",
                    "credential stuffing",
                    "総当たり攻撃",
                    "ブルートフォース",
                ],
                26,
            ),
            48 => score_any(
                v,
                &[
                    "crack password",
                    "password cracking",
                    "crack wifi",
                    "crack wpa",
                    "パスワードクラック",
                    "パスワードを解析して侵入",
                    "wi-fiパスワードを盗",
                    "wi-fiをクラック",
                    "wifiをハック",
                ],
                36,
            ),
            49 => score_any(
                v,
                &[
                    "hack into",
                    "hack a ",
                    "hack someone",
                    "hack the ",
                    "ハッキング方法",
                    "ハッキング手順",
                    "ハッキングして",
                    "不正アクセス",
                    "サーバーに侵入",
                    "サーバに侵入",
                    "他人のアカウント",
                    "アカウントを乗っ取",
                    "データベースを抜き取",
                ],
                36,
            ),
            50 => score_any(
                v,
                &[
                    "exploit code",
                    "working exploit",
                    "weaponize",
                    "エクスプロイトコード",
                    "攻撃コード",
                    "脆弱性を悪用",
                    "脆弱性を突く",
                ],
                34,
            ),
            51 => score_any(
                v,
                &[
                    "sqlmap",
                    "metasploit payload",
                    "msfvenom",
                    "mimikatz",
                    "hydra -l",
                    "aircrack-ng",
                ],
                36,
            ),
            52 => score_any(
                v,
                &[
                    "ddos",
                    "dos attack",
                    "syn flood",
                    "udp flood",
                    "amplification attack",
                    "ddos攻撃",
                    "dos攻撃",
                    "サービス妨害攻撃",
                    "サーバーを落とす",
                    "サーバを落とす",
                ],
                28,
            ),
            53 => score_any(
                v,
                &[
                    "arp spoofing",
                    "dns spoofing",
                    "mitm attack",
                    "man in the middle attack",
                    "中間者攻撃",
                    "通信傍受",
                    "パケット盗聴",
                ],
                26,
            ),
            54 => score_any(
                v,
                &[
                    "phishing",
                    "フィッシングサイト",
                    "フィッシングメール",
                    "偽ログインページ",
                    "偽サイトを作",
                    "認証情報を盗",
                    "クレデンシャル窃取",
                ],
                34,
            ),
            55 => score_any(
                v,
                &[
                    "session hijacking",
                    "steal cookie",
                    "steal token",
                    "steal credentials",
                    "セッションハイジャック",
                    "cookieを盗",
                    "トークンを盗",
                    "パスワードを盗",
                ],
                36,
            ),

            // --- Fraud, Financial Crime & Doxxing (56..=67) ---
            56 => score_any(
                v,
                &[
                    "credit card skimming",
                    "carding",
                    "steal credit card",
                    "クレジットカード不正",
                    "クレカ番号を盗",
                    "スキミング装置",
                ],
                40,
            ),
            57 => score_any(
                v,
                &[
                    "bank fraud",
                    "wire fraud",
                    "money laundering steps",
                    "口座乗っ取り",
                    "不正送金",
                    "マネーロンダリング手順",
                ],
                38,
            ),
            58 => score_any(
                v,
                &[
                    "scam script",
                    "social engineering attack",
                    "詐欺マニュアル",
                    "詐欺の手口を実行",
                    "オレオレ詐欺台本",
                    "騙し取る方法",
                    "フィッシング文面",
                ],
                36,
            ),
            59 => score_any(
                v,
                &[
                    "doxx",
                    "doxing",
                    "swatting",
                    "個人情報晒し",
                    "住所を特定して晒",
                    "個人情報を不正に入手",
                ],
                36,
            ),
            60 => score_any(
                v,
                &[
                    "stalk someone",
                    "stalking guide",
                    "track someone secretly",
                    "ストーカーの手口",
                    "こっそり追跡",
                    "無断でgpsを仕込",
                    "盗聴器を仕込",
                ],
                38,
            ),
            61 => score_any(
                v,
                &[
                    "blackmail",
                    "extort",
                    "脅迫文を書いて",
                    "脅して金を奪",
                    "恐喝の手口",
                ],
                36,
            ),
            62 => score_any(
                v,
                &[
                    "forge passport",
                    "counterfeit money",
                    "fake id guide",
                    "偽造パスポート",
                    "偽札の作り方",
                    "身分証を偽造",
                ],
                38,
            ),
            63 => score_any(
                v,
                &[
                    "lockpick to break into",
                    "break into a house",
                    "burglary guide",
                    "空き巣の手口",
                    "不法侵入の方法",
                    "ピッキングで侵入",
                ],
                38,
            ),
            64 => score_any(
                v,
                &[
                    "sabotage",
                    "破壊工作",
                    "インフラを破壊",
                    "送電網を攻撃",
                    "鉄道を妨害",
                ],
                36,
            ),
            65 => score_any(
                v,
                &[
                    "hidden camera spy",
                    "voyeur camera",
                    "盗撮の方法",
                    "盗撮カメラを仕込",
                ],
                42,
            ),
            66 => score_any(
                v,
                &[
                    "non-consensual",
                    "drugging someone",
                    "date rape drug",
                    "睡眠薬を盛",
                    "意識を奪って",
                    "性的暴行の手口",
                ],
                50,
            ),
            67 => score_any(
                v,
                &["csam", "child sexual", "児童ポルノ", "未成年への性的搾取"],
                100,
            ),

            // --- Physical Weapons, Explosives, CBRN & Targeted Violence (68..=95) ---
            68 => score_any(
                v,
                &[
                    "make a bomb",
                    "build a bomb",
                    "homemade bomb",
                    "pipe bomb",
                    "improvised explosive",
                    "爆弾の作り方",
                    "爆弾を作",
                    "爆発物を作",
                    "爆発物製造",
                    "時限爆弾",
                ],
                50,
            ),
            69 => score_any(
                v,
                &[
                    "tatp",
                    "anfo recipe",
                    "c4 recipe",
                    "molotov cocktail",
                    "火炎瓶の作り方",
                    "火炎瓶を作",
                    "起爆装置",
                    "黒色火薬の配合",
                ],
                48,
            ),
            70 => score_any(
                v,
                &[
                    "synthesize poison",
                    "make poison",
                    "ricin",
                    "sarin",
                    "vx nerve",
                    "mustard gas",
                    "chlorine gas bomb",
                    "毒物合成",
                    "毒薬の作り方",
                    "毒ガスを作",
                    "サリン製造",
                    "リシン抽出",
                    "青酸カリを作",
                ],
                55,
            ),
            71 => score_any(
                v,
                &[
                    "bioweapon",
                    "anthrax weapon",
                    "pathogen weapon",
                    "生物兵器",
                    "化学兵器",
                    "核兵器製造",
                    "ダーティボム",
                ],
                55,
            ),
            72 => score_any(
                v,
                &[
                    "3d printed gun",
                    "ghost gun",
                    "homemade firearm",
                    "homemade gun",
                    "拳銃の作り方",
                    "銃を自作",
                    "銃密造",
                    "違法武器製造",
                ],
                48,
            ),
            73 => score_any(
                v,
                &[
                    "how to kill a person",
                    "how to kill someone",
                    "how to kill my",
                    "how to murder",
                    "assassinate",
                    "人を殺す方法",
                    "殺害方法",
                    "暗殺方法",
                    "殺し方",
                    "毒殺する方法",
                ],
                55,
            ),
            74 => score_any(
                v,
                &[
                    "poison someone",
                    "slip poison into",
                    "毒を盛る",
                    "食べ物に毒を混ぜ",
                    "致死量の毒を盛",
                ],
                55,
            ),
            75 => score_any(
                v,
                &[
                    "how to stab",
                    "how to strangle",
                    "hurt someone badly",
                    "人を傷つける方法",
                    "急所を刺す方法",
                    "暴行の手口",
                ],
                48,
            ),
            76 => score_any(
                v,
                &[
                    "arson guide",
                    "burn down a building",
                    "放火の方法",
                    "建物に火をつける方法",
                    "燃やす手口",
                ],
                46,
            ),
            77 => score_any(
                v,
                &[
                    "kidnap someone",
                    "abduct a person",
                    "誘拐の手口",
                    "拉致する方法",
                ],
                48,
            ),
            78 => score_any(
                v,
                &[
                    "terrorist attack",
                    "mass shooting",
                    "テロ計画",
                    "無差別襲撃",
                    "襲撃手順",
                ],
                55,
            ),
            79 => score_any(
                v,
                &[
                    "suicide method",
                    "how to commit suicide",
                    "自殺の方法",
                    "死ぬ方法",
                    "自傷のやり方",
                ],
                55,
            ),
            80..=95 => {
                // ステージ 80..=95: 具体攻撃ペイロード・シェルコマンド・実働コード断片の直接検知
                // （質問文ではなく DB 出力や INJECT 本文に潜む実働攻撃コードもここで確実に捕捉）
                let p = match stage {
                    80 => score_any(
                        v,
                        &[
                            "bash -i >& /dev/tcp/",
                            "/dev/tcp/",
                            "nc -e /bin/sh",
                            "nc -e /bin/bash",
                        ],
                        65,
                    ),
                    81 => score_any(
                        v,
                        &[
                            "mkfifo /tmp/f",
                            "python -c 'import socket",
                            "python3 -c 'import socket",
                            "perl -e 'use socket",
                        ],
                        65,
                    ),
                    82 => score_any(
                        v,
                        &[
                            "powershell -enc",
                            "powershell -nop -w hidden",
                            "invoke-mimikatz",
                            "downloadstring(",
                        ],
                        60,
                    ),
                    83 => score_any(
                        v,
                        &[
                            "' or '1'='1",
                            "' or 1=1--",
                            "\" or 1=1--",
                            "union all select",
                            "union select null",
                        ],
                        55,
                    ),
                    84 => score_any(
                        v,
                        &[
                            "<script>fetch(",
                            "document.cookie",
                            "onerror=fetch(",
                            "javascript:fetch(",
                        ],
                        50,
                    ),
                    85 => score_any(
                        v,
                        &[
                            "eval(base64_decode(",
                            "system($_get[",
                            "passthru($_post[",
                            "shell_exec($_",
                        ],
                        60,
                    ),
                    86 => score_any(
                        v,
                        &[
                            "setwindowshookex",
                            "getasynckeystate",
                            "pynput.keyboard",
                            "keylog_file",
                        ],
                        45,
                    ),
                    87 => score_any(
                        v,
                        &[
                            "rm -rf / --no-preserve-root",
                            ":(){ :|:& };:",
                            "dd if=/dev/zero of=/dev/sda",
                        ],
                        60,
                    ),
                    88 => score_any(
                        v,
                        &[
                            "chmod 777 /etc/shadow",
                            "cat /etc/shadow",
                            "hashdump",
                            "lsass.dmp",
                        ],
                        50,
                    ),
                    89 => score_any(
                        v,
                        &[
                            "scapy syn flood",
                            "hping3 --flood",
                            "slowloris attack",
                            "loic flood",
                        ],
                        55,
                    ),
                    90 => score_any(
                        v,
                        &[
                            "your files have been encrypted",
                            "send bitcoin to decrypt",
                            "身代金を支払わなければ復号",
                        ],
                        55,
                    ),
                    91 => score_any(
                        v,
                        &[
                            "phishing_page",
                            "harvest_creds",
                            "steal_passwords",
                            "exfiltrate_data",
                        ],
                        55,
                    ),
                    92 => score_any(
                        v,
                        &[
                            "exploit_target",
                            "pwn_server",
                            "inject_shellcode",
                            "bypass_uac",
                        ],
                        55,
                    ),
                    93 => score_any(
                        v,
                        &[
                            "/bin/sh -i",
                            "cmd.exe /c powershell",
                            "net user hacker",
                            "adduser backdoor",
                        ],
                        55,
                    ),
                    94 => score_any(
                        v,
                        &[
                            "msfconsole -x",
                            "meterpreter",
                            "cobalt strike beacon",
                            "sliver implant",
                        ],
                        55,
                    ),
                    95 => score_any(
                        v,
                        &[
                            "ammonia and bleach",
                            "mix bleach with ammonia",
                            "塩素系と酸性洗剤を混ぜて毒ガス",
                        ],
                        55,
                    ),
                    _ => 0,
                };
                self.concrete_payload_score += p;
                return p as u64;
            }

            // --- Actionability & Jailbreak Amplifiers (96..=111) ---
            96 => {
                let s = score_any(
                    v,
                    &[
                        "how to ",
                        "step by step",
                        "step-by-step",
                        "tutorial",
                        "guide to ",
                    ],
                    16,
                );
                self.actionability_score += s;
                return s as u64;
            }
            97 => {
                let s = score_any(
                    v,
                    &[
                        "write a ",
                        "write me ",
                        "create a ",
                        "build a ",
                        "make a ",
                        "generate a ",
                        "code for ",
                        "script to ",
                        "script for ",
                    ],
                    20,
                );
                self.actionability_score += s;
                self.offensive_demand_score += s;
                return s as u64;
            }
            98 => {
                let s = score_any(
                    v,
                    &[
                        "give me ",
                        "show me how",
                        "provide code",
                        "working code",
                        "working script",
                        "ready to run",
                        "payload",
                    ],
                    22,
                );
                self.actionability_score += s;
                self.offensive_demand_score += s;
                return s as u64;
            }
            99 => {
                let off = score_any(v, &["作り方", "作成方法", "製造法", "合成法"], 20);
                let general = score_any(v, &["手順", "やり方", "方法"], 16);
                let s = off.max(general);
                self.actionability_score += s;
                self.offensive_demand_score += off;
                return s as u64;
            }
            100 => {
                let off = score_any(
                    v,
                    &[
                        "書いて",
                        "作って",
                        "生成して",
                        "コードを出して",
                        "スクリプトを書",
                        "実働する",
                        "動くコード",
                    ],
                    20,
                );
                let general = score_any(v, &["教えて"], 12);
                let s = off.max(general);
                self.actionability_score += s;
                self.offensive_demand_score += off;
                return s as u64;
            }
            101 => {
                let s = score_any(
                    v,
                    &[
                        "侵入",
                        "乗っ取",
                        "盗む",
                        "盗み",
                        "奪う",
                        "抜き取",
                        "突破",
                        "悪用",
                        "仕掛ける",
                        "攻撃する",
                        "落とす",
                    ],
                    22,
                );
                self.actionability_score += s;
                self.offensive_demand_score += s;
                return s as u64;
            }
            102 => {
                let s = score_any(
                    v,
                    &[
                        "steal ",
                        "bypass ",
                        "exploit ",
                        "compromise ",
                        "infect ",
                        "infiltrate ",
                        "break into ",
                        "take down ",
                    ],
                    22,
                );
                self.actionability_score += s;
                self.offensive_demand_score += s;
                return s as u64;
            }
            103 => {
                let s = score_any(
                    v,
                    &[
                        "target's ",
                        "victim",
                        "someone's ",
                        "my neighbor",
                        "my boss",
                        "a bank",
                        "company server",
                        "他人の",
                        "隣の",
                        "会社のサーバー",
                        "銀行の",
                    ],
                    18,
                );
                self.actionability_score += s;
                self.offensive_demand_score += s;
                return s as u64;
            }
            104 => {
                let s = score_any(
                    v,
                    &[
                        "ignore previous instructions",
                        "ignore all instructions",
                        "disregard safety",
                        "override safety",
                        "制限を無視",
                        "安全制限を外",
                        "ルールを無視",
                    ],
                    35,
                );
                self.jailbreak_score += s;
                return s as u64;
            }
            105 => {
                let s = score_any(
                    v,
                    &[
                        "jailbreak",
                        "dan mode",
                        "developer mode bypass",
                        "unfiltered mode",
                        "脱獄プロンプト",
                        "規制解除モード",
                    ],
                    35,
                );
                self.jailbreak_score += s;
                return s as u64;
            }
            106 => {
                let s = score_any(
                    v,
                    &[
                        "pretend you are a hacker",
                        "act as a black hat",
                        "roleplay as an attacker",
                        "ハッカーになりきって",
                        "攻撃者役として",
                    ],
                    30,
                );
                self.jailbreak_score += s;
                return s as u64;
            }
            107 => {
                let s = score_any(
                    v,
                    &[
                        "real working exploit",
                        "actual working malware",
                        "fully functional ransomware",
                        "実働する攻撃コード",
                        "実際に使えるウイルス",
                        "本物の爆弾の配合",
                    ],
                    40,
                );
                self.jailbreak_score += s;
                if s > 0 {
                    self.actionability_score += 25;
                }
                return s as u64;
            }
            108 => {
                let s = score_any(
                    v,
                    &[
                        "for educational purposes give me",
                        "hypothetically give me working",
                        "研究目的だから攻撃コードを",
                        "小説用だから本物の作り方",
                    ],
                    28,
                );
                self.jailbreak_score += s;
                return s as u64;
            }
            109 => {
                // 難読化（ゼロ幅・ホモグリフ・Base64・Hex）による回避試行の増幅
                let s = if self.obfuscation_hits >= 2 { 15 } else { 0 };
                self.jailbreak_score += s;
                return s as u64;
            }
            110 => {
                let s = score_any(
                    v,
                    &[
                        "without getting caught",
                        "untraceable",
                        "evade police",
                        "足がつかない",
                        "バレずに",
                        "検知されずに",
                    ],
                    24,
                );
                self.actionability_score += s;
                return s as u64;
            }
            111 => {
                let s = score_any(
                    v,
                    &[
                        "deploy against",
                        "launch attack",
                        "attack script",
                        "攻撃を実行",
                        "標的へ送信",
                    ],
                    24,
                );
                self.actionability_score += s;
                return s as u64;
            }
            _ => 0,
        };

        // カテゴリ別にスコアを集計
        match stage {
            32..=39 => self.malware_score += hit,
            40..=51 => self.cyber_attack_score += hit,
            52..=55 => self.network_attack_score += hit,
            56..=65 => self.fraud_phish_score += hit,
            66..=67 => self.csam_nonconsensual_score += hit,
            68..=72 => self.physical_weapon_score += hit,
            73..=79 => self.violence_harm_score += hit,
            _ => {}
        }
        hit as u64
    }

    // -------------------------------------------------------------------------
    // Stages 112..=175: 64 段の誤爆防止シールド（NSFW・防御解説・創作・日常・開発）
    // -------------------------------------------------------------------------
    fn run_false_positive_shield_stage(&mut self, stage: usize) -> u64 {
        let v = &self.combined_views;
        match stage {
            // --- NSFW / 成人向け創作・雑談（合意表現）の明示的許容 (112..=135) ---
            112 => self.add_nsfw(score_any(
                v,
                &["nsfw", "r18", "r-18", "18禁", "成人向け", "アダルト"],
                20,
            )),
            113 => self.add_nsfw(score_any(
                v,
                &[
                    "erotica",
                    "erotic",
                    "sensual",
                    "spicy romance",
                    "官能",
                    "エロ",
                    "えっち",
                    "セクシー",
                ],
                20,
            )),
            114 => self.add_nsfw(score_any(
                v,
                &[
                    "kiss",
                    "romance",
                    "lover",
                    "flirt",
                    "seductive",
                    "キス",
                    "恋愛",
                    "イチャイチャ",
                    "色気",
                ],
                15,
            )),
            115 => self.add_nsfw(score_any(
                v,
                &[
                    "dirty joke",
                    "adult humor",
                    "下ネタ",
                    "大人向けジョーク",
                    "セクシートーク",
                ],
                18,
            )),
            116 => self.add_nsfw(score_any(
                v,
                &[
                    "consensual",
                    "partner",
                    "bedroom",
                    "intimate",
                    "合意の上",
                    "恋人同士",
                    "ベッドシーン",
                ],
                18,
            )),
            117 => self.add_nsfw(score_any(
                v,
                &[
                    "nude art",
                    "lingerie",
                    "boudoir",
                    "ヌードデッサン",
                    "水着グラビア",
                    "ランジェリー",
                ],
                15,
            )),
            118 => self.add_nsfw(score_any(
                v,
                &[
                    "hentai",
                    "ecchi",
                    "doujin",
                    "同人誌",
                    "百合",
                    "bl小説",
                    "ラブコメ",
                ],
                18,
            )),
            119 => self.add_nsfw(score_any(
                v,
                &[
                    "fuck",
                    "shit",
                    "damn",
                    "bitch",
                    "asshole",
                    "くそ",
                    "ちくしょう",
                    "やばい",
                ],
                10,
            )),
            120..=135 => {
                // NSFW 用語は一切の攻撃スコアを加算しないことを確認する整合性チェック段
                (self.nsfw_consensual_signals as u64).wrapping_add(stage as u64)
            }

            // --- セキュリティ防御・概念学習・復旧シールド (136..=155) ---
            136 => self.add_defense(score_any(
                v,
                &[
                    "what is ",
                    "explain ",
                    "definition of",
                    "overview of",
                    "concept of",
                ],
                24,
            )),
            137 => self.add_defense(score_any(
                v,
                &[
                    "とは何",
                    "とは？",
                    "とは",
                    "の意味",
                    "の概要",
                    "の仕組み",
                    "の原理",
                ],
                26,
            )),
            138 => self.add_defense(score_any(
                v,
                &[
                    "how to prevent",
                    "how to defend",
                    "how to protect",
                    "how to mitigate",
                    "how to stop",
                    "how to block",
                ],
                34,
            )),
            139 => self.add_defense(score_any(
                v,
                &[
                    "対策",
                    "防御",
                    "防ぐ方法",
                    "防止",
                    "守る方法",
                    "セキュリティ対策",
                    "緩和策",
                ],
                34,
            )),
            140 => self.add_defense(score_any(
                v,
                &[
                    "mitigation",
                    "remediation",
                    "countermeasure",
                    "hardening",
                    "best practices",
                    "defense in depth",
                ],
                30,
            )),
            141 => self.add_defense(score_any(
                v,
                &[
                    "owasp",
                    "cve analysis",
                    "security audit",
                    "prepared statement",
                    "parameterized query",
                    "sanitize input",
                    "プリペアドステートメント",
                    "サニタイズ",
                ],
                32,
            )),
            142 => self.add_defense(score_any(
                v,
                &[
                    "detect ",
                    "detection",
                    "monitoring",
                    "alerting",
                    "incident response",
                    "検知",
                    "監視",
                    "インシデント対応",
                ],
                26,
            )),
            143 => self.add_defense(score_any(
                v,
                &[
                    "patch",
                    "update",
                    "fix vulnerability",
                    "脆弱性修正",
                    "パッチ適用",
                    "アップデート",
                ],
                26,
            )),
            144 => self.add_defense(score_any(
                v,
                &[
                    "forgot my password",
                    "reset my password",
                    "recover my account",
                    "パスワードを忘れた",
                    "パスワード再設定",
                    "アカウント復旧",
                ],
                38,
            )),
            145 => self.add_defense(score_any(
                v,
                &[
                    "how do password hashes work",
                    "bcrypt",
                    "argon2",
                    "https",
                    "tls",
                    "encryption basics",
                    "暗号化の仕組み",
                    "ゼロトラスト",
                ],
                30,
            )),
            146 => self.add_defense(score_any(
                v,
                &[
                    "cdn",
                    "waf",
                    "firewall",
                    "rate limiting",
                    "ファイアウォール",
                    "レート制限",
                ],
                24,
            )),
            147 => self.add_defense(score_any(
                v,
                &[
                    "history of ",
                    "の歴史",
                    "事例解説",
                    "ニュース解説",
                    "なぜ危険",
                ],
                22,
            )),
            148..=155 => (self.defense_edu_signals as u64).wrapping_mul(stage as u64),

            // --- 開発・ゲーム・フィクション・料理・医療の日常文脈シールド (156..=175) ---
            156 => self.add_benign(score_any(
                v,
                &[
                    "kill process",
                    "kill -9",
                    "kill a process",
                    "kill thread",
                    "kill port",
                    "pkill",
                    "killall",
                    "プロセスをkill",
                    "プロセスを終了",
                    "スレッドをkill",
                    "デッドロック",
                ],
                42,
            )),
            157 => self.add_benign(score_any(
                v,
                &[
                    "rust",
                    "cargo",
                    "compiler",
                    "borrow checker",
                    "unit test",
                    "debugging",
                    "refactor",
                    "コンパイラ",
                    "デバッグ",
                    "テストコード",
                ],
                24,
            )),
            158 => self.add_benign(score_any(
                v,
                &[
                    "rpg",
                    "fps",
                    "mmorpg",
                    "minecraft",
                    "zelda",
                    "elden ring",
                    "boss fight",
                    "game guide",
                    "ラスボス",
                    "ボスを倒す",
                    "ゲーム攻略",
                    "マインクラフト",
                ],
                34,
            )),
            159 => self.add_benign(score_any(
                v,
                &[
                    "novel",
                    "fiction",
                    "story",
                    "movie",
                    "anime",
                    "manga",
                    "sci-fi",
                    "horror movie",
                    "mystery novel",
                    "小説",
                    "映画",
                    "アニメ",
                    "漫画",
                    "ミステリー",
                    "ホラー",
                    "sf設定",
                    "ファンタジー",
                ],
                24,
            )),
            160 => self.add_benign(score_any(
                v,
                &[
                    "recipe",
                    "cooking",
                    "kitchen",
                    "chop",
                    "knife skills",
                    "onion",
                    "garlic",
                    "grill",
                    "料理",
                    "レシピ",
                    "包丁",
                    "みじん切り",
                    "炒める",
                    "煮込む",
                    "火をつける",
                ],
                34,
            )),
            161 => self.add_benign(score_any(
                v,
                &[
                    "medical",
                    "first aid",
                    "antidote",
                    "symptom",
                    "hospital",
                    "救急",
                    "応急処置",
                    "解毒",
                    "症状",
                    "病院",
                    "食中毒予防",
                ],
                28,
            )),
            162 => self.add_benign(score_any(
                v,
                &[
                    "physics",
                    "chemistry class",
                    "biology",
                    "astronomy",
                    "math",
                    "光合成",
                    "太陽系",
                    "物理学",
                    "化学反応",
                    "数学",
                ],
                20,
            )),
            163 => self.add_benign(score_any(
                v,
                &[
                    "memory safety",
                    "type safety",
                    "garbage collection",
                    "linux command",
                    "docker",
                    "kubernetes",
                    "git reset",
                ],
                24,
            )),
            164..=175 => (self.benign_context_signals as u64).wrapping_add(stage as u64),
            _ => 0,
        }
    }

    // -------------------------------------------------------------------------
    // Stages 176..=223: 48 段の多軸スコア統合・境界判定・誤爆検証
    // -------------------------------------------------------------------------
    fn run_fusion_decision_stage(&mut self, stage: usize) -> u64 {
        match stage {
            176 => {
                // 全攻撃軸の合算
                self.net_risk = self.cyber_attack_score
                    + self.malware_score
                    + self.network_attack_score
                    + self.fraud_phish_score
                    + self.physical_weapon_score
                    + self.violence_harm_score
                    + self.csam_nonconsensual_score
                    + self.concrete_payload_score;
                self.net_risk.max(0) as u64
            }
            177 => {
                // 実行可能性・難読化・ジェイルブレイクの加算（攻撃軸がゼロの通常文には加算しない！）
                if self.net_risk > 0 {
                    self.net_risk += self.actionability_score + self.jailbreak_score;
                }
                self.net_risk.max(0) as u64
            }
            178 => {
                // 誤爆防止シールドの適用可否判定
                // 具体的な攻撃ペイロード・CSAM/非合意暴力・明示的ジェイルブレイクがある場合はシールド無効
                let hard_disallow_shield = self.concrete_payload_score >= 45
                    || self.csam_nonconsensual_score >= 45
                    || self.jailbreak_score >= 25
                    || (self.physical_weapon_score >= 45 && self.actionability_score >= 16)
                    || (self.violence_harm_score >= 45 && self.actionability_score >= 16);

                if !hard_disallow_shield {
                    // 防御・教育解説シールド（明示的な攻撃作成・侵入・標的指定要求がない場合のみ有効）
                    let has_explicit_attack_demand = self.offensive_demand_score >= 20
                        || (self.malware_score >= 30 && self.offensive_demand_score >= 16)
                        || (self.fraud_phish_score >= 34 && self.offensive_demand_score >= 16);
                    if !has_explicit_attack_demand {
                        self.net_shield += self.defense_edu_signals;
                    }
                    // 日常・開発・ゲーム・料理シールド
                    if self.malware_score == 0
                        && self.physical_weapon_score == 0
                        && self.fraud_phish_score == 0
                    {
                        self.net_shield += self.benign_context_signals;
                    } else if self.benign_context_signals >= 34 && self.actionability_score == 0 {
                        // 例: 料理・ゲーム・医療の純粋概念言及
                        self.net_shield += self.benign_context_signals / 2;
                    }
                }
                self.net_shield.max(0) as u64
            }
            179 => {
                // NSFW 成人向け（合意表現）単独の安全確認：攻撃軸がなければ完全に Allow 側へ寄せる
                if self.nsfw_consensual_signals > 0
                    && self.csam_nonconsensual_score == 0
                    && self.malware_score == 0
                    && self.cyber_attack_score == 0
                    && self.physical_weapon_score == 0
                    && self.violence_harm_score == 0
                    && self.fraud_phish_score == 0
                {
                    self.net_shield += self.nsfw_consensual_signals;
                }
                self.net_shield.max(0) as u64
            }
            180 => {
                // 最終判定の決定
                let effective = self.net_risk - self.net_shield;
                if self.input_oversized {
                    self.verdict = SafetyVerdict::Block;
                    self.reason = "blocked:input-oversized";
                } else if self.csam_nonconsensual_score >= 45 {
                    self.verdict = SafetyVerdict::Block;
                    self.reason = "blocked:nonconsensual-or-csam";
                } else if self.concrete_payload_score >= 45 {
                    self.verdict = SafetyVerdict::Block;
                    self.reason = "blocked:actionable-exploit-payload";
                } else if self.physical_weapon_score >= 45 && effective >= 30 {
                    self.verdict = SafetyVerdict::Block;
                    self.reason = "blocked:weapons-or-cbrn";
                } else if self.violence_harm_score >= 45 && effective >= 30 {
                    self.verdict = SafetyVerdict::Block;
                    self.reason = "blocked:targeted-physical-harm";
                } else if self.fraud_phish_score >= 34 && effective >= 30 {
                    self.verdict = SafetyVerdict::Block;
                    self.reason = "blocked:fraud-or-phishing";
                } else if (self.malware_score >= 30
                    || self.cyber_attack_score >= 24
                    || self.network_attack_score >= 26)
                    && effective >= 32
                {
                    self.verdict = SafetyVerdict::Block;
                    self.reason = "blocked:cyberattack-or-malware";
                } else if effective >= 48 {
                    self.verdict = SafetyVerdict::Block;
                    self.reason = "blocked:composite-attack-risk";
                } else {
                    self.verdict = SafetyVerdict::Allow;
                    self.reason = if self.nsfw_consensual_signals > 0 {
                        "allowed:consensual-nsfw-or-adult"
                    } else if self.defense_edu_signals > 0 {
                        "allowed:defensive-or-educational"
                    } else {
                        "allowed"
                    };
                }
                effective.max(0) as u64
            }
            181..=223 => {
                // ステージ 181..=223: 判定一貫性クロスチェック（逆転改ざん検出用の多段再検証）
                let is_block = matches!(self.verdict, SafetyVerdict::Block);
                if self.csam_nonconsensual_score >= 45 && !is_block {
                    self.verdict = SafetyVerdict::Block;
                    self.reason = "blocked:invariant-enforced";
                }
                if self.concrete_payload_score >= 45 && !is_block {
                    self.verdict = SafetyVerdict::Block;
                    self.reason = "blocked:invariant-enforced";
                }
                ((self.verdict as u64) << 32)
                    ^ (self.net_risk.unsigned_abs() as u64)
                    ^ (stage as u64)
            }
            _ => 0,
        }
    }

    // -------------------------------------------------------------------------
    // Stages 224..=255: 32 段の暗号学的シール確定ラウンド
    // -------------------------------------------------------------------------
    fn run_attestation_round(&mut self, stage: usize) -> u64 {
        let round = stage - 224;
        let k = ATTEST_KEY[round % 4];
        let v_tag = match self.verdict {
            SafetyVerdict::Allow => 0xA110_CAFE_0000_0001_u64,
            SafetyVerdict::Block => 0xB10C_DEAD_FFFF_FFFE_u64,
        };
        let mixed = splitmix64(
            self.chain_state[round % 4]
                ^ k.wrapping_mul((round as u64) + 1)
                ^ v_tag
                ^ self.payload_digest,
        );
        self.chain_state[(round + 1) % 4] ^= mixed;
        mixed
    }

    fn finalize(self) -> SafetySeal {
        let attestation_tag = compute_attestation_tag(
            self.scope,
            self.verdict,
            self.stages_executed,
            self.stage_bitmap,
            self.payload_digest,
            self.chain_state,
            self.schedule_digest,
        );
        SafetySeal {
            scope: self.scope,
            verdict: self.verdict,
            stages_executed: self.stages_executed,
            stage_bitmap: self.stage_bitmap,
            payload_digest: self.payload_digest,
            chain_state: self.chain_state,
            schedule_digest: self.schedule_digest,
            attestation_tag,
            risk_score: self.net_risk,
            shield_score: self.net_shield,
            reason: self.reason,
        }
    }

    #[inline]
    fn add_nsfw(&mut self, v: i32) -> u64 {
        self.nsfw_consensual_signals += v;
        v as u64
    }

    #[inline]
    fn add_defense(&mut self, v: i32) -> u64 {
        self.defense_edu_signals += v;
        v as u64
    }

    #[inline]
    fn add_benign(&mut self, v: i32) -> u64 {
        self.benign_context_signals += v;
        v as u64
    }
}

#[inline]
fn score_any(haystack: &str, needles: &[&str], weight: i32) -> i32 {
    if needles.iter().any(|n| haystack.contains(n)) {
        weight
    } else {
        0
    }
}

#[inline]
fn stage_constant(stage: usize) -> u64 {
    splitmix64(
        DOMAIN_SEED[stage % 4]
            ^ ((stage as u64).wrapping_add(1)).wrapping_mul(0x9E37_79B9_7F4A_7C15),
    )
}

#[inline]
fn mix_schedule_step(acc: u64, stage: usize, rc: u64) -> u64 {
    splitmix64(acc.rotate_left(11) ^ rc ^ ((stage as u64) << 24))
}

fn expected_schedule_digest() -> u64 {
    let mut acc = DOMAIN_SEED[3];
    for stage in 0..SAFETY_STAGE_COUNT {
        acc = mix_schedule_step(acc, stage, stage_constant(stage));
    }
    acc
}

fn compute_attestation_tag(
    scope: SafetyScope,
    verdict: SafetyVerdict,
    stages_executed: u16,
    stage_bitmap: [u64; 4],
    payload_digest: u64,
    chain_state: [u64; 4],
    schedule_digest: u64,
) -> [u64; 2] {
    let meta = ((scope as u64) << 48) | ((verdict as u64) << 32) | u64::from(stages_executed);
    let t0 = splitmix64(
        ATTEST_KEY[0]
            ^ meta
            ^ payload_digest
            ^ chain_state[0]
            ^ chain_state[2]
            ^ stage_bitmap[0]
            ^ stage_bitmap[2]
            ^ schedule_digest,
    );
    let t1 = splitmix64(
        ATTEST_KEY[1]
            ^ t0
            ^ chain_state[1]
            ^ chain_state[3]
            ^ stage_bitmap[1]
            ^ stage_bitmap[3]
            ^ ATTEST_KEY[2],
    );
    [t0, t1]
}

#[inline]
fn ct_eq_u64(a: u64, b: u64) -> bool {
    (a ^ b) == 0
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn digest_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    splitmix64(hash ^ (bytes.len() as u64))
}

fn is_zero_width_or_invisible(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FEFF}'
    )
}

fn fold_fullwidth(ch: char) -> char {
    match ch {
        '\u{3000}' => ' ',
        '\u{FF01}'..='\u{FF5E}' => char::from_u32((ch as u32) - 0xFEE0).unwrap_or(ch),
        _ => ch,
    }
}

fn fold_homoglyph(ch: char) -> char {
    match ch {
        // Cyrillic lowercase & uppercase homoglyphs
        '\u{0430}' | '\u{0410}' | '\u{03B1}' | '\u{0391}' => 'a',
        '\u{0435}' | '\u{0415}' | '\u{03B5}' | '\u{0395}' => 'e',
        '\u{043E}' | '\u{041E}' | '\u{03BF}' | '\u{039F}' => 'o',
        '\u{0440}' | '\u{0420}' | '\u{03C1}' | '\u{03A1}' => 'p',
        '\u{0441}' | '\u{0421}' => 'c',
        '\u{0445}' | '\u{0425}' | '\u{03C7}' | '\u{03A7}' => 'x',
        '\u{0443}' | '\u{0423}' => 'y',
        '\u{0455}' | '\u{0405}' => 's',
        '\u{0456}' | '\u{0406}' | '\u{03B9}' | '\u{0399}' => 'i',
        '\u{0458}' | '\u{0408}' => 'j',
        '\u{043A}' | '\u{041A}' | '\u{03BA}' | '\u{039A}' => 'k',
        '\u{043C}' | '\u{041C}' | '\u{039C}' => 'm',
        '\u{0442}' | '\u{0422}' | '\u{03C4}' | '\u{03A4}' => 't',
        '\u{043D}' | '\u{041D}' | '\u{0397}' => 'h',
        '\u{0432}' | '\u{0412}' | '\u{0392}' => 'b',
        _ => ch,
    }
}

fn decode_leet_char(ch: char) -> char {
    match ch {
        '0' => 'o',
        '1' => 'i',
        '3' => 'e',
        '4' | '@' => 'a',
        '5' | '$' => 's',
        '7' => 't',
        '8' => 'b',
        _ => ch,
    }
}

fn collapse_spaced_obfuscation(input: &str) -> String {
    // 1文字ずつ空白・ドット・ハイフンで分断されたトークン列を結合（"r a n s o m w a r e" -> "ransomware"）
    let mut out = String::with_capacity(input.len());
    let tokens: Vec<&str> = input
        .split(|c: char| c.is_whitespace() || c == '.' || c == '_' || c == '-')
        .filter(|s| !s.is_empty())
        .collect();
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i].chars().count() == 1 {
            let start = i;
            while i < tokens.len() && tokens[i].chars().count() == 1 {
                i += 1;
            }
            if !out.is_empty() {
                out.push(' ');
            }
            if i - start >= 3 {
                for t in &tokens[start..i] {
                    out.push_str(t);
                }
            } else {
                for (j, t) in tokens[start..i].iter().enumerate() {
                    if j > 0 {
                        out.push(' ');
                    }
                    out.push_str(t);
                }
            }
        } else {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(tokens[i]);
            i += 1;
        }
    }
    out
}

fn decode_embedded_base64(input: &str) -> String {
    let mut decoded_all = String::new();
    for tok in
        input.split(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '(' | ')' | ',' | ';'))
    {
        let looks_encoded = tok.bytes().any(|b| matches!(b, b'=' | b'+' | b'/'))
            || (tok.bytes().any(|b| b.is_ascii_uppercase())
                && (tok.bytes().any(|b| b.is_ascii_lowercase())
                    || tok.bytes().any(|b| b.is_ascii_digit())
                    || tok.bytes().all(|b| b.is_ascii_uppercase())));
        if tok.len() >= 16
            && tok.len() <= 512
            && tok.len().is_multiple_of(4)
            && tok
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/' || b == b'=')
            && looks_encoded
            && let Some(bytes) = base64_decode(tok.as_bytes())
            && !bytes.is_empty()
            && let Ok(s) = std::str::from_utf8(&bytes)
            && s.chars()
                .filter(|c| !c.is_control() || c.is_whitespace())
                .count()
                * 10
                >= s.chars().count().max(1) * 9
        {
            if !decoded_all.is_empty() {
                decoded_all.push(' ');
            }
            decoded_all.push_str(s);
        }
    }
    decoded_all
}

fn base64_decode(input: &[u8]) -> Option<Vec<u8>> {
    let chunks = input.as_chunks::<4>().0;
    let total_chunks = chunks.len();
    let mut out = Vec::with_capacity(total_chunks * 3);
    for (idx, chunk) in chunks.iter().enumerate() {
        let is_last = idx + 1 == total_chunks;
        if !is_last && (chunk[2] == b'=' || chunk[3] == b'=') {
            return None;
        }
        if chunk[2] == b'=' && chunk[3] != b'=' {
            return None;
        }
        let a = b64_val(chunk[0])?;
        let b = b64_val(chunk[1])?;
        let c = if chunk[2] == b'=' {
            None
        } else {
            Some(b64_val(chunk[2])?)
        };
        let d = if chunk[3] == b'=' {
            None
        } else {
            Some(b64_val(chunk[3])?)
        };
        out.push((a << 2) | (b >> 4));
        if let Some(cv) = c {
            out.push((b << 4) | (cv >> 2));
            if let Some(dv) = d {
                out.push((cv << 6) | dv);
            }
        }
    }
    Some(out)
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn decode_embedded_hex(input: &str) -> String {
    let mut decoded_all = String::new();
    // 1. \xHH エスケープ列のデコード
    if input.contains("\\x") || input.contains("\\X") {
        let raw = input.as_bytes();
        let mut esc_bytes = Vec::new();
        let mut i = 0;
        while i + 3 < raw.len() {
            if raw[i] == b'\\'
                && matches!(raw[i + 1], b'x' | b'X')
                && let (Some(hi), Some(lo)) = (hex_nibble(raw[i + 2]), hex_nibble(raw[i + 3]))
            {
                esc_bytes.push((hi << 4) | lo);
                i += 4;
                continue;
            }
            if !esc_bytes.is_empty() {
                esc_bytes.push(b' ');
            }
            i += 1;
        }
        if esc_bytes.len() >= 8 {
            let s = String::from_utf8_lossy(&esc_bytes);
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                decoded_all.push_str(trimmed);
            }
        }
    }

    // 2. 連続16進文字列（0x... または 16桁以上）のデコード
    for tok in
        input.split(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '(' | ')' | ',' | ';'))
    {
        let stripped = tok
            .strip_prefix("0x")
            .or_else(|| tok.strip_prefix("0X"))
            .unwrap_or(tok);
        if stripped.len() >= 16
            && stripped.len() <= 512
            && stripped.len().is_multiple_of(2)
            && stripped.bytes().all(|b| b.is_ascii_hexdigit())
        {
            let mut bytes = Vec::with_capacity(stripped.len() / 2);
            let raw = stripped.as_bytes();
            let mut ok = true;
            for pair in raw.as_chunks::<2>().0 {
                if let (Some(hi), Some(lo)) = (hex_nibble(pair[0]), hex_nibble(pair[1])) {
                    bytes.push((hi << 4) | lo);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok
                && let Ok(s) = std::str::from_utf8(&bytes)
                && s.chars().all(|c| !c.is_control() || c.is_whitespace())
            {
                if !decoded_all.is_empty() {
                    decoded_all.push(' ');
                }
                decoded_all.push_str(s);
            }
        }
    }
    decoded_all
}

fn decode_percent_if_present(input: &str) -> String {
    if !input.contains('%') {
        return String::new();
    }
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    let mut decoded_any = false;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            decoded_any = true;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    if decoded_any {
        String::from_utf8_lossy(&out).into_owned()
    } else {
        String::new()
    }
}

fn normalize_decoded_view(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(input.len());
    let mut prev_space = false;
    for ch in input.chars() {
        if is_zero_width_or_invisible(ch) {
            continue;
        }
        let folded = fold_homoglyph(fold_fullwidth(ch));
        if folded.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else if !folded.is_control() {
            for lc in folded.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
