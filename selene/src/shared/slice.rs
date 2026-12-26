/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Rank slices of windows.
//!
//! A window holds whole page records, then optionally the row record. Within a page record
//! the ranks follow each other, each rank's planes padded to a block (the record layout of
//! [`crate::geometry::Layout`]), so one rank's slice of one page is contiguous, and the
//! slices of one rank in a window are `pages` strided pieces plus one row piece. When the
//! ranks of an instance are separate processes, each reads and writes only its own slices of
//! the manager's windows; the records at rest are the ordinary composite records.
//!
//! [`SliceLayout`] is the one place that arithmetic lives, for the manager and the instance.

use super::identity::Geometry;
use crate::{Error, Result, geometry::padded_bytes, record::checksum};

/// Where one rank's bytes lie in a page record and in the row record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankSlice {
    pub page_offset: u64,
    pub page_len: u64,
    pub row_offset: u64,
    pub row_len: u64,
}

/// Transfer checksums of one rank's slices of a window: one xxh3 per page and one for the
/// row when the window has it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SliceSums {
    pub pages: Vec<u64>,
    pub row: Option<u64>,
}

/// The slices of every rank of a geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceLayout {
    ranks: Vec<RankSlice>,
    page_record: u64,
    row_record: u64,
}

impl SliceLayout {
    pub fn new(geometry: &Geometry) -> Result<Self> {
        if geometry.ranks.is_empty() {
            return Err(Error::new("a geometry has at least one rank"));
        }
        let (mut page, mut row) = (0u64, 0u64);
        let mut ranks = Vec::with_capacity(geometry.ranks.len());
        for rank in &geometry.ranks {
            let page_len = rank.plane_bytes.iter().try_fold(0u64, |acc, &b| {
                let p = padded_bytes(b).ok_or_else(|| Error::new("plane padded byte overflow"))?;
                acc.checked_add(p)
                    .ok_or_else(|| Error::new("page padded byte overflow"))
            })?;
            let row_len = padded_bytes(rank.row_bytes)
                .ok_or_else(|| Error::new("row padded byte overflow"))?;
            if page_len == 0 || row_len == 0 {
                return Err(Error::new("a rank has an empty plane or row"));
            }
            ranks.push(RankSlice {
                page_offset: page,
                page_len,
                row_offset: row,
                row_len,
            });
            page = page
                .checked_add(page_len)
                .ok_or_else(|| Error::new("page record size overflow"))?;
            row = row
                .checked_add(row_len)
                .ok_or_else(|| Error::new("row record size overflow"))?;
        }
        if page != geometry.page_record_bytes || row != geometry.row_record_bytes {
            return Err(Error::new(
                "the geometry's record sizes disagree with its ranks",
            ));
        }
        Ok(Self {
            ranks,
            page_record: page,
            row_record: row,
        })
    }

    /// The same record transferred by one process as one rank.
    pub fn whole(&self) -> Self {
        Self {
            ranks: vec![RankSlice {
                page_offset: 0,
                page_len: self.page_record,
                row_offset: 0,
                row_len: self.row_record,
            }],
            page_record: self.page_record,
            row_record: self.row_record,
        }
    }

    /// Ranks of the instance.
    pub fn world(&self) -> usize {
        self.ranks.len()
    }

    pub fn rank(&self, rank: usize) -> &RankSlice {
        &self.ranks[rank]
    }

    pub fn page_record_bytes(&self) -> u64 {
        self.page_record
    }

    pub fn row_record_bytes(&self) -> u64 {
        self.row_record
    }

    /// Checked bytes of a whole window of `pages` page records and the row if `row`.
    pub fn checked_window_bytes(&self, pages: u32, row: bool) -> Option<u64> {
        u64::from(pages)
            .checked_mul(self.page_record)?
            .checked_add(if row { self.row_record } else { 0 })
    }

    /// Bytes of a whole window of `pages` page records and the row if `row`.
    pub fn window_bytes(&self, pages: u32, row: bool) -> u64 {
        self.checked_window_bytes(pages, row)
            .expect("window byte length overflow")
    }

    /// Checked bytes of one rank's slices of such a window, packed back to back.
    pub fn checked_slice_bytes(&self, rank: usize, pages: u32, row: bool) -> Option<u64> {
        let r = self.ranks.get(rank)?;
        u64::from(pages)
            .checked_mul(r.page_len)?
            .checked_add(if row { r.row_len } else { 0 })
    }

    /// Bytes of one rank's slices of such a window, packed back to back (its pages in order,
    /// then its row): the length of that rank's data-channel shape.
    pub fn slice_bytes(&self, rank: usize, pages: u32, row: bool) -> u64 {
        self.checked_slice_bytes(rank, pages, row)
            .expect("slice byte length overflow")
    }

    /// Checked offset inside the window of rank `rank`'s slice of page `page`.
    pub fn checked_page_at(&self, rank: usize, page: u32) -> Option<u64> {
        let r = self.ranks.get(rank)?;
        u64::from(page)
            .checked_mul(self.page_record)?
            .checked_add(r.page_offset)
    }

    /// Offset inside the window of rank `rank`'s slice of page `page`.
    pub fn page_at(&self, rank: usize, page: u32) -> u64 {
        self.checked_page_at(rank, page)
            .expect("page slice offset overflow")
    }

    /// Checked offset inside a window of `pages` pages of rank `rank`'s slice of the row.
    pub fn checked_row_at(&self, rank: usize, pages: u32) -> Option<u64> {
        let r = self.ranks.get(rank)?;
        u64::from(pages)
            .checked_mul(self.page_record)?
            .checked_add(r.row_offset)
    }

    /// Offset inside a window of `pages` pages of rank `rank`'s slice of the row.
    pub fn row_at(&self, rank: usize, pages: u32) -> u64 {
        self.checked_row_at(rank, pages)
            .expect("row slice offset overflow")
    }

    fn check(&self, rank: usize, window: usize, pages: u32, row: bool) -> Result<()> {
        if rank >= self.ranks.len() {
            return Err(Error::new("no such rank"));
        }
        let expected = self
            .checked_window_bytes(pages, row)
            .ok_or_else(|| Error::new("a window's length overflows"))?;
        let expected_usize = usize::try_from(expected)
            .ok()
            .filter(|&len| len <= isize::MAX as usize)
            .ok_or_else(|| Error::new("a window's length exceeds address space"))?;
        if window != expected_usize {
            return Err(Error::new("a window's length does not fit its pages"));
        }
        Ok(())
    }

    /// Copy rank `rank`'s slices out of `window` into `out`, packed: pages in order, then
    /// the row.
    pub fn gather(
        &self,
        rank: usize,
        window: &[u8],
        pages: u32,
        row: bool,
        out: &mut [u8],
    ) -> Result<()> {
        self.check(rank, window.len(), pages, row)?;
        let expected_slice = self
            .checked_slice_bytes(rank, pages, row)
            .and_then(|len| usize::try_from(len).ok())
            .ok_or_else(|| Error::new("a packed slice's length overflows"))?;
        if out.len() != expected_slice {
            return Err(Error::new("a packed slice's length does not fit its pages"));
        }
        let r = &self.ranks[rank];
        let mut at = 0usize;
        for page in 0..pages {
            let from = self.page_at(rank, page) as usize;
            out[at..at + r.page_len as usize]
                .copy_from_slice(&window[from..from + r.page_len as usize]);
            at += r.page_len as usize;
        }
        if row {
            let from = self.row_at(rank, pages) as usize;
            out[at..].copy_from_slice(&window[from..from + r.row_len as usize]);
        }
        Ok(())
    }

    /// The inverse of [`gather`](Self::gather): write packed bytes into rank `rank`'s slices.
    pub fn scatter(
        &self,
        rank: usize,
        window: &mut [u8],
        pages: u32,
        row: bool,
        packed: &[u8],
    ) -> Result<()> {
        self.check(rank, window.len(), pages, row)?;
        let expected_slice = self
            .checked_slice_bytes(rank, pages, row)
            .and_then(|len| usize::try_from(len).ok())
            .ok_or_else(|| Error::new("a packed slice's length overflows"))?;
        if packed.len() != expected_slice {
            return Err(Error::new("a packed slice's length does not fit its pages"));
        }
        let r = &self.ranks[rank];
        let mut at = 0usize;
        for page in 0..pages {
            let to = self.page_at(rank, page) as usize;
            window[to..to + r.page_len as usize]
                .copy_from_slice(&packed[at..at + r.page_len as usize]);
            at += r.page_len as usize;
        }
        if row {
            let to = self.row_at(rank, pages) as usize;
            window[to..to + r.row_len as usize].copy_from_slice(&packed[at..]);
        }
        Ok(())
    }

    /// Write packed bytes into rank `rank`'s slices of a shared window buffer
    /// without forming a mutable reference over other ranks' slices.
    ///
    /// # Safety
    /// `window` must point to `window_len` writable bytes valid for this call,
    /// and no other thread may read or write rank `rank`'s slices concurrently.
    pub unsafe fn scatter_disjoint(
        &self,
        rank: usize,
        window: *mut u8,
        window_len: usize,
        pages: u32,
        row: bool,
        packed: &[u8],
    ) -> Result<()> {
        self.check(rank, window_len, pages, row)?;
        if window_len > 0 && window.is_null() {
            return Err(Error::new("scatter destination window pointer is null"));
        }
        let expected_slice = self
            .checked_slice_bytes(rank, pages, row)
            .and_then(|len| usize::try_from(len).ok())
            .ok_or_else(|| Error::new("a packed slice's length overflows"))?;
        if packed.len() != expected_slice {
            return Err(Error::new("a packed slice's length does not fit its pages"));
        }
        let r = &self.ranks[rank];
        let page_len = usize::try_from(r.page_len)
            .map_err(|_| Error::new("a page slice's length exceeds address space"))?;
        let row_len = usize::try_from(r.row_len)
            .map_err(|_| Error::new("a row slice's length exceeds address space"))?;
        let mut at = 0usize;
        for page in 0..pages {
            let to = self
                .checked_page_at(rank, page)
                .and_then(|off| usize::try_from(off).ok())
                .filter(|&off| {
                    off.checked_add(page_len)
                        .is_some_and(|end| end <= window_len)
                })
                .ok_or_else(|| Error::new("a page slice offset exceeds window bounds"))?;
            // SAFETY: `check` and the bounds check above verified `[to..to + page_len]`
            // lies inside `window_len <= isize::MAX`, `window` is non-null when `window_len > 0`,
            // and rank `rank`'s slices are disjoint from every other rank's slices.
            unsafe {
                std::ptr::copy_nonoverlapping(packed.as_ptr().add(at), window.add(to), page_len);
            }
            at += page_len;
        }
        if row {
            let to = self
                .checked_row_at(rank, pages)
                .and_then(|off| usize::try_from(off).ok())
                .filter(|&off| {
                    off.checked_add(row_len)
                        .is_some_and(|end| end <= window_len)
                })
                .ok_or_else(|| Error::new("a row slice offset exceeds window bounds"))?;
            // SAFETY: as above.
            unsafe {
                std::ptr::copy_nonoverlapping(packed.as_ptr().add(at), window.add(to), row_len);
            }
        }
        Ok(())
    }

    /// Transfer checksums of rank `rank`'s slice of one page of `window`.
    pub fn page_sum(&self, rank: usize, window: &[u8], page: u32) -> u64 {
        let from = self.page_at(rank, page) as usize;
        checksum(&window[from..from + self.ranks[rank].page_len as usize])
    }

    /// Transfer checksum of rank `rank`'s slice of the row of a window of `pages` pages.
    pub fn row_sum(&self, rank: usize, window: &[u8], pages: u32) -> u64 {
        let from = self.row_at(rank, pages) as usize;
        checksum(&window[from..from + self.ranks[rank].row_len as usize])
    }

    /// All of rank `rank`'s transfer checksums for `window`.
    pub fn slice_sums(
        &self,
        rank: usize,
        window: &[u8],
        pages: u32,
        row: bool,
    ) -> Result<SliceSums> {
        self.check(rank, window.len(), pages, row)?;
        Ok(SliceSums {
            pages: (0..pages).map(|p| self.page_sum(rank, window, p)).collect(),
            row: row.then(|| self.row_sum(rank, window, pages)),
        })
    }

    /// Checksums of a channel window holding one rank's packed records.
    pub fn packed_sums(
        &self,
        rank: usize,
        window: &[u8],
        pages: u32,
        row: bool,
    ) -> Result<SliceSums> {
        let mine = self.rank(rank);
        if window.len() as u64 != self.slice_bytes(rank, pages, row) {
            return Err(Error::new("a window's length does not fit its slices"));
        }
        let stride = mine.page_len as usize;
        Ok(SliceSums {
            pages: (0..pages as usize)
                .map(|p| checksum(&window[p * stride..(p + 1) * stride]))
                .collect(),
            row: row.then(|| checksum(&window[pages as usize * stride..])),
        })
    }

    /// The stored checksums of `window`: one xxh3 per whole page record, and one over the
    /// whole row record.
    pub fn whole_sums(&self, window: &[u8], pages: u32, row: bool) -> Result<SliceSums> {
        if window.len() as u64 != self.window_bytes(pages, row) {
            return Err(Error::new("a window's length does not fit its pages"));
        }
        let page = self.page_record as usize;
        Ok(SliceSums {
            pages: (0..pages as usize)
                .map(|p| checksum(&window[p * page..(p + 1) * page]))
                .collect(),
            row: row.then(|| checksum(&window[pages as usize * page..])),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::identity::RankPlanes;

    fn geometry(world: usize) -> Geometry {
        let rank = RankPlanes {
            plane_bytes: vec![4096, 5000],
            row_bytes: 4096,
        };
        Geometry {
            page_tokens: 64,
            ranks: vec![rank; world],
            page_record_bytes: world as u64 * 12288,
            row_record_bytes: world as u64 * 4096,
        }
    }

    fn window(layout: &SliceLayout, pages: u32, row: bool) -> Vec<u8> {
        // Every byte says which rank, page and offset it belongs to.
        let mut bytes = vec![0u8; layout.window_bytes(pages, row) as usize];
        for rank in 0..layout.world() {
            for page in 0..pages {
                let at = layout.page_at(rank, page) as usize;
                for i in 0..layout.rank(rank).page_len as usize {
                    bytes[at + i] = (rank * 31 + page as usize * 7 + i) as u8;
                }
            }
            if row {
                let at = layout.row_at(rank, pages) as usize;
                for i in 0..layout.rank(rank).row_len as usize {
                    bytes[at + i] = (rank * 13 + 200 + i) as u8;
                }
            }
        }
        bytes
    }

    #[test]
    fn slices_tile_the_record_and_pad_to_blocks() {
        for world in 1..=8 {
            let layout = SliceLayout::new(&geometry(world)).unwrap();
            assert_eq!(layout.world(), world);
            let mut next = 0;
            for rank in 0..world {
                let r = layout.rank(rank);
                assert_eq!(r.page_offset, next);
                assert_eq!(r.page_len, 12288);
                assert_eq!(r.row_len, 4096);
                next += r.page_len;
            }
            assert_eq!(next, layout.page_record_bytes());
            assert_eq!(layout.slice_bytes(0, 3, true), 3 * 12288 + 4096);
            assert_eq!(layout.slice_bytes(0, 0, true), 4096);
        }
    }

    #[test]
    fn mismatched_sizes_are_refused() {
        let mut g = geometry(2);
        g.page_record_bytes += 4096;
        assert!(SliceLayout::new(&g).is_err());
        let mut g = geometry(2);
        g.ranks.clear();
        assert!(SliceLayout::new(&g).is_err());
    }

    #[test]
    fn gather_and_scatter_round_trip_every_rank_without_touching_the_others() {
        for world in [1usize, 2, 3, 4, 8] {
            for (pages, row) in [(0u32, true), (1, false), (3, true), (5, false)] {
                let layout = SliceLayout::new(&geometry(world)).unwrap();
                let source = window(&layout, pages, row);
                let mut rebuilt = vec![0xEEu8; source.len()];
                for rank in 0..world {
                    let mut packed = vec![0u8; layout.slice_bytes(rank, pages, row) as usize];
                    layout
                        .gather(rank, &source, pages, row, &mut packed)
                        .unwrap();
                    // Scatter into a window where every other rank's bytes are a sentinel.
                    let mut one = vec![0xEEu8; source.len()];
                    layout.scatter(rank, &mut one, pages, row, &packed).unwrap();
                    for other in 0..world {
                        for page in 0..pages {
                            let at = layout.page_at(other, page) as usize;
                            let len = layout.rank(other).page_len as usize;
                            let expect = if other == rank { &source } else { &one };
                            if other == rank {
                                assert_eq!(&one[at..at + len], &expect[at..at + len]);
                            } else {
                                assert!(one[at..at + len].iter().all(|b| *b == 0xEE));
                            }
                        }
                    }
                    layout
                        .scatter(rank, &mut rebuilt, pages, row, &packed)
                        .unwrap();
                }
                assert_eq!(rebuilt, source, "world {world} pages {pages} row {row}");
            }
        }
    }

    #[test]
    fn slice_and_whole_sums_cover_what_they_name() {
        let layout = SliceLayout::new(&geometry(3)).unwrap();
        let mut bytes = window(&layout, 2, true);
        let whole = layout.whole_sums(&bytes, 2, true).unwrap();
        let slices: Vec<_> = (0..3)
            .map(|r| layout.slice_sums(r, &bytes, 2, true).unwrap())
            .collect();
        // One flipped byte in rank 1's slice of page 1 changes that slice's sum, the
        // page's whole sum, and nothing else.
        bytes[layout.page_at(1, 1) as usize + 5] ^= 1;
        let whole2 = layout.whole_sums(&bytes, 2, true).unwrap();
        assert_eq!(whole.pages[0], whole2.pages[0]);
        assert_ne!(whole.pages[1], whole2.pages[1]);
        assert_eq!(whole.row, whole2.row);
        for (r, before) in slices.iter().enumerate() {
            let now = layout.slice_sums(r, &bytes, 2, true).unwrap();
            if r == 1 {
                assert_eq!(before.pages[0], now.pages[0]);
                assert_ne!(before.pages[1], now.pages[1]);
            } else {
                assert_eq!(*before, now);
            }
        }
        assert!(layout.slice_sums(3, &bytes, 2, true).is_err());
        assert!(layout.slice_sums(0, &bytes, 1, true).is_err());
    }

    #[test]
    fn scatter_disjoint_matches_gather_across_ranks() {
        let layout = SliceLayout::new(&geometry(3)).unwrap();
        let expected = window(&layout, 2, true);
        let mut out = vec![0u8; expected.len()];
        let base = out.as_mut_ptr();
        let len = out.len();
        for rank in 0..3 {
            let mut packed = vec![0u8; layout.slice_bytes(rank, 2, true) as usize];
            layout.gather(rank, &expected, 2, true, &mut packed).unwrap();
            // SAFETY: `out` is valid for `len` bytes and each rank's slices are disjoint.
            unsafe {
                layout
                    .scatter_disjoint(rank, base, len, 2, true, &packed)
                    .unwrap();
            }
        }
        assert_eq!(out, expected);
    }

    #[test]
    fn checked_arithmetic_and_scatter_disjoint_reject_overflow_and_null() {
        let huge = Geometry {
            page_tokens: 64,
            ranks: vec![
                RankPlanes {
                    plane_bytes: vec![1u64 << 32],
                    row_bytes: 4096,
                },
                RankPlanes {
                    plane_bytes: vec![1u64 << 32],
                    row_bytes: 4096,
                },
            ],
            page_record_bytes: 1u64 << 33,
            row_record_bytes: 8192,
        };
        let huge_layout = SliceLayout::new(&huge).unwrap();
        // 2^31 * 2^33 == 2^64 overflows u64 (would wrap to 0 without checked arithmetic).
        assert_eq!(huge_layout.checked_window_bytes(1u32 << 31, false), None);
        assert_eq!(
            huge_layout.checked_window_bytes((1u32 << 31) - 1, true),
            Some(u64::MAX - (1u64 << 33) + 1 + 8192)
        );
        assert_eq!(
            huge_layout.checked_slice_bytes(0, 1u32 << 31, false),
            Some(1u64 << 63)
        );
        assert_eq!(huge_layout.checked_page_at(0, 1u32 << 31), None);
        assert_eq!(huge_layout.checked_row_at(0, 1u32 << 31), None);

        // Even with window_len = 0 matching the wrapped u64 result, scatter_disjoint must
        // fail closed on overflow before touching any pointer.
        let mut scratch = [0xAAu8; 16];
        let err = unsafe {
            huge_layout.scatter_disjoint(0, scratch.as_mut_ptr(), 0, 1u32 << 31, false, &[])
        }
        .unwrap_err();
        assert!(err.to_string().contains("overflow"));
        assert_eq!(scratch, [0xAAu8; 16]);

        let layout = SliceLayout::new(&geometry(2)).unwrap();
        let len = layout.window_bytes(1, false) as usize;
        let packed = vec![0x5Au8; layout.slice_bytes(0, 1, false) as usize];
        let null_err =
            unsafe { layout.scatter_disjoint(0, std::ptr::null_mut(), len, 1, false, &packed) }
                .unwrap_err();
        assert!(null_err.to_string().contains("null"));
    }
}
