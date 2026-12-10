//! 推論規模と判断・出力の設定。

use std::fmt;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParameterError {
    Emotion,
    Gyro,
    List,
}

impl fmt::Display for ParameterError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Emotion => "E-par requires 0.000..=10.000 in steps of 0.001",
            Self::Gyro => "G-par requires a finite value in 0..=10",
            Self::List => "L-par requires a decimal execution count",
        })
    }
}

impl std::error::Error for ParameterError {}

/// 感情表現の強度。値は 0.001 単位で保持する。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EPar(u16);

impl EPar {
    pub fn from_milli(value: u16) -> Result<Self, ParameterError> {
        if value <= 10_000 {
            return Ok(Self(value));
        }
        Err(ParameterError::Emotion)
    }

    pub fn milli(self) -> u16 {
        self.0
    }
}

/// 話題への固執度。刻み幅は指定しない。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GPar(f64);

impl GPar {
    pub fn new(value: f64) -> Result<Self, ParameterError> {
        if (0.0..=10.0).contains(&value) {
            return Ok(Self(value));
        }
        Err(ParameterError::Gyro)
    }

    pub fn value(self) -> f64 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JudgmentParameters {
    pub emotion: EPar,
    pub gyro: GPar,
}

/// Drip 実行件数。下位桁から順に保持し、整数型の幅で上限を設けない。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LPar(Vec<u8>);

impl FromStr for LPar {
    type Err = ParameterError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(ParameterError::List);
        }
        let digits = value.trim_start_matches('0').bytes().rev();
        Ok(Self(digits.map(|byte| byte - b'0').collect()))
    }
}

impl fmt::Display for LPar {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return formatter.write_str("0");
        }
        for digit in self.0.iter().rev() {
            write!(formatter, "{digit}")?;
        }
        Ok(())
    }
}

impl LPar {
    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    /// 実際に使える件数を計算する。上限に達した時点で残りの桁の走査を終える。
    pub(crate) fn bounded_count(&self, limit: usize) -> usize {
        let mut count = 0usize;
        for &digit in self.0.iter().rev() {
            count = count.saturating_mul(10).saturating_add(usize::from(digit));
            if count >= limit {
                return limit;
            }
        }
        count
    }

    pub(crate) fn executions(&self) -> impl Iterator<Item = ()> {
        let mut remaining = self.0.clone();
        std::iter::from_fn(move || {
            if remaining.is_empty() {
                return None;
            }
            for digit in &mut remaining {
                if *digit != 0 {
                    *digit -= 1;
                    break;
                }
                *digit = 9;
            }
            if remaining.last() == Some(&0) {
                remaining.pop();
            }
            Some(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::LPar;

    #[test]
    fn bounded_count_handles_zero_leading_zeros_and_machine_overflow() {
        for (text, cap, expected) in [
            ("000", 4, 0),
            ("0006", 8, 6),
            ("123", 12, 12),
            ("999", 0, 0),
            (
                "1234567890123456789012345678901234567890",
                usize::MAX,
                usize::MAX,
            ),
        ] {
            assert_eq!(text.parse::<LPar>().unwrap().bounded_count(cap), expected);
        }
    }
}
