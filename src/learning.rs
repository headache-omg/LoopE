//! 情報の記録・分類・関連付け・修正を行う事前・事後学習の入口。
//! 入力形式、保存方法、更新規則は各実装で定義する。

pub trait PreLearning<Store: ?Sized> {
    type Input;
    type Error;

    fn pre_learn(&mut self, store: &mut Store, input: Self::Input) -> Result<(), Self::Error>;
}

pub trait PostLearning<Store: ?Sized> {
    type Input;
    type Error;

    fn post_learn(&mut self, store: &mut Store, input: Self::Input) -> Result<(), Self::Error>;
}
