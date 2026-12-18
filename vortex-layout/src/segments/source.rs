// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use futures::FutureExt;
use futures::future::BoxFuture;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;

use crate::segments::SegmentId;

/// Static future resolving to a segment byte buffer.
pub type SegmentFuture = BoxFuture<'static, VortexResult<BufferHandle>>;

/// Whole-segment vs. sub-segment read and outer-cache policy for a [`SegmentSource`].
///
/// Sources returning [`Self::FullOnly`] require whole-segment reads (for example, to authenticate
/// an entire encrypted segment before returning any slice). [`crate::segments::SegmentCacheSourceAdapter`]
/// also bypasses generic outer caching for [`Self::FullOnly`] sources so unauthenticated cache hits
/// cannot mask source authorization checks or store decrypted bytes in an outer ciphertext cache.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum RangeReadCapability {
    /// Use the normal range planner and allow outer [`crate::segments::SegmentCacheSourceAdapter`]
    /// caching.
    Plain,
    /// Skip sub-segment range planning, fetch the entire segment once, and bypass generic outer
    /// [`crate::segments::SegmentCacheSourceAdapter`] caching.
    FullOnly,
}

/// A trait for providing segment data to a [`crate::LayoutReader`].
pub trait SegmentSource: 'static + Send + Sync {
    /// Request a segment, returning a future that will eventually resolve to the segment data.
    fn request(&self, id: SegmentId) -> SegmentFuture;

    /// Return the range planning policy for this segment in this view.
    fn range_read_capability(&self, _id: SegmentId) -> RangeReadCapability {
        RangeReadCapability::Plain
    }

    /// Request a byte range within a segment.
    ///
    /// The default implementation reads the full segment and slices it. Random-access sources
    /// should override this method to avoid the full-segment I/O. The returned range has no
    /// alignment guarantee beyond byte alignment.
    fn request_range(&self, id: SegmentId, range: Range<usize>) -> SegmentFuture {
        slice_segment_future(self.request(id), id, range)
    }
}

pub(super) fn slice_segment_future(
    future: SegmentFuture,
    id: SegmentId,
    range: Range<usize>,
) -> SegmentFuture {
    async move {
        let buffer = future.await?;
        if range.start > range.end || range.end > buffer.len() {
            vortex_bail!(
                "Segment {} range {}..{} out of bounds for buffer of length {}",
                id,
                range.start,
                range.end,
                buffer.len()
            );
        }
        let buffer = buffer.ensure_aligned(Alignment::none())?;
        Ok(buffer.slice(range))
    }
    .boxed()
}

#[cfg(test)]
mod tests {
    use futures::future;
    use vortex_buffer::ByteBuffer;
    use vortex_error::vortex_err;

    use super::*;

    struct AlignedSegmentSource {
        buffer: ByteBuffer,
    }

    impl SegmentSource for AlignedSegmentSource {
        fn request(&self, _id: SegmentId) -> SegmentFuture {
            future::ready(Ok(BufferHandle::new_host(self.buffer.clone()))).boxed()
        }
    }

    #[tokio::test]
    async fn default_range_request_is_unaligned_zero_copy() -> VortexResult<()> {
        let buffer = ByteBuffer::copy_from_aligned([0, 1, 2, 3, 4, 5, 6, 7], Alignment::new(8));
        let expected_ptr = buffer.as_ptr().wrapping_add(4);
        let source = AlignedSegmentSource { buffer };

        let result = source.request_range(SegmentId::from(0), 4..8).await?;
        let result = result
            .as_host_opt()
            .ok_or_else(|| vortex_err!("expected host buffer"))?;

        assert_eq!(result.as_ref(), &[4, 5, 6, 7]);
        assert_eq!(result.alignment(), Alignment::none());
        assert_eq!(result.as_ptr(), expected_ptr);
        Ok(())
    }
}
