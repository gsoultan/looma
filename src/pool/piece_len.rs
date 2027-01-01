// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

/// How many items a thread takes at a time.
///
/// `pub` because a hidden method of a public trait returns it; it cannot be
/// named outside the crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(unreachable_pub)]
pub struct PieceLen {
    /// At least 1. Wins over `max`.
    pub(crate) min: usize,
    /// At least 1.
    pub(crate) max: usize,
}

impl PieceLen {
    /// Whatever suits the number of threads.
    pub(crate) const ANY: Self = Self {
        min: 1,
        max: usize::MAX,
    };

    /// The length within these bounds that is closest to `len`.
    #[inline]
    pub(crate) fn clamp(self, len: usize) -> usize {
        len.min(self.max).max(self.min)
    }

    /// The bounds in units of `size` of these items.
    pub(crate) fn div_ceil(self, size: usize) -> Self {
        Self {
            min: self.min.div_ceil(size),
            max: self.max.div_ceil(size),
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::PieceLen;

    #[test]
    fn clamps_and_lets_the_minimum_win() {
        assert_eq!(PieceLen::ANY.clamp(7), 7);
        let bounds = PieceLen { min: 4, max: 8 };
        assert_eq!([1, 6, 9].map(|len| bounds.clamp(len)), [4, 6, 8]);
        assert_eq!(PieceLen { min: 9, max: 2 }.clamp(5), 9);
        assert_eq!(bounds.div_ceil(3), PieceLen { min: 2, max: 3 });
    }
}
