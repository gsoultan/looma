// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use core::ops::Deref;

/// Aligns and pads `T` to 128 bytes.
///
/// 128 rather than 64 because modern x86 cores prefetch cache lines in
/// adjacent pairs and Apple silicon uses 128-byte lines, so 64-byte padding
/// still lets two hot values interfere.
#[derive(Debug, Default)]
#[repr(align(128))]
pub(crate) struct CachePadded<T>(T);

impl<T> CachePadded<T> {
    pub(crate) const fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::CachePadded;

    #[test]
    fn is_padded_to_128_bytes() {
        assert_eq!(align_of::<CachePadded<u8>>(), 128);
        assert_eq!(size_of::<CachePadded<u64>>(), 128);
    }
}
