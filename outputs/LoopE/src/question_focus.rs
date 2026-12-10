//! Match the requested attribute before emitting a retrieved dialogue example.
//! Restrict recognition to explicit Japanese question endings. Words inside
//! quotations, compound prompts or relative clauses need a separate analysis.

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuestionFocus {
    Person,
    Place,
    Time,
    Age,
}

impl QuestionFocus {
    pub(crate) fn from_query(query: &str) -> Option<Self> {
        let stem = query.trim().trim_end_matches(['?', '？', '。']);
        if stem.contains(['?', '？', '。', '「', '」']) {
            return None;
        }
        let stem = [
            "なんですか",
            "なのですか",
            "ですか",
            "でしたか",
            "なの",
            "だっけ",
        ]
        .iter()
        .find_map(|suffix| stem.strip_suffix(suffix))
        .unwrap_or(stem);
        if ["あいつ", "こいつ", "そいつ", "どいつ"]
            .iter()
            .any(|word| stem.ends_with(word))
        {
            return None;
        }
        [Self::Person, Self::Place, Self::Time, Self::Age]
            .into_iter()
            .find(|focus| focus.words().iter().any(|word| stem.ends_with(word)))
    }

    fn words(self) -> &'static [&'static str] {
        match self {
            Self::Person => &["誰", "だれ", "どなた", "何者"],
            Self::Place => &["どこ", "どちらの場所"],
            Self::Time => &["いつ", "何時", "何月何日"],
            Self::Age => &["何歳", "何才", "いくつのお年"],
        }
    }

    pub(crate) fn supported_by(self, prompt: &str) -> bool {
        if let Some(asked) = Self::from_query(prompt) {
            return asked == self;
        }
        let related: &[&str] = match self {
            Self::Person => &["名前", "自己紹介", "作者", "著者", "担当者"],
            Self::Place => &["場所", "所在地", "住所", "会場"],
            Self::Time => &["日時", "日程", "日付", "時刻", "開催日"],
            Self::Age => &["年齢", "おいくつ"],
        };
        let prompt = prompt.trim().trim_end_matches(['?', '？', '。', '！', '!']);
        // Also admit attribute headings and requests ("会場を教えて").
        // A question merely mentioning the venue ("会場は広い？") is different.
        let attribute = [
            "を教えてください",
            "を教えて",
            "してください",
            "して",
            "をお願いします",
            "を知りたい",
            "を聞きたい",
            "について",
            "は",
            "を",
        ]
        .iter()
        .find_map(|end| prompt.strip_suffix(end))
        .unwrap_or(prompt);
        related.iter().any(|word| attribute.ends_with(word))
            || self.words().iter().any(|word| attribute.ends_with(word))
            || self.words().iter().any(|word| {
                prompt.split_once(word).is_some_and(|(_, tail)| {
                    [
                        "にありますか",
                        "にある",
                        "にいる",
                        "で開催",
                        "からですか",
                        "が担当",
                        "が書",
                        "が作",
                        "になりますか",
                    ]
                    .iter()
                    .any(|continuation| tail.starts_with(continuation))
                })
            })
    }
}
