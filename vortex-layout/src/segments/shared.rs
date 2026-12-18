// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use futures::FutureExt;
use futures::TryFutureExt;
use futures::future::BoxFuture;
use futures::future::WeakShared;
use vortex_array::buffer::BufferHandle;
use vortex_error::SharedVortexResult;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_utils::aliases::dash_map::DashMap;
use vortex_utils::aliases::dash_map::Entry;

use crate::segments::RangeReadCapability;
use crate::segments::SegmentFuture;
use crate::segments::SegmentId;
use crate::segments::SegmentSource;
use crate::segments::source::slice_segment_future;

/// A [`SegmentSource`] that allows multiple requesters to await the same underlying segment
/// request.
pub struct SharedSegmentSource<S> {
    inner: S,
    in_flight: DashMap<SegmentId, WeakShared<SharedSegmentFuture>>,
}

type SharedSegmentFuture = BoxFuture<'static, SharedVortexResult<BufferHandle>>;

impl<S: SegmentSource> SharedSegmentSource<S> {
    /// Create a new `SharedSegmentSource` wrapping the provided inner source.
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            in_flight: DashMap::default(),
        }
    }
}

impl<S: SegmentSource> SegmentSource for SharedSegmentSource<S> {
    fn range_read_capability(&self, id: SegmentId) -> RangeReadCapability {
        self.inner.range_read_capability(id)
    }

    fn request_range(&self, id: SegmentId, range: std::ops::Range<usize>) -> SegmentFuture {
        if self.range_read_capability(id) == RangeReadCapability::FullOnly {
            return slice_segment_future(self.request(id), id, range);
        }
        self.inner.request_range(id, range)
    }

    fn request(&self, id: SegmentId) -> SegmentFuture {
        loop {
            match self.in_flight.entry(id) {
                Entry::Occupied(e) => {
                    if let Some(shared_future) = e.get().upgrade() {
                        return shared_future.map_err(VortexError::from).boxed();
                    } else {
                        // The future has been dropped, remove the entry and try again.
                        e.remove();
                    }
                }
                Entry::Vacant(e) => {
                    let future = self.inner.request(id).map_err(Arc::new).boxed().shared();
                    e.insert(
                        future
                            .downgrade()
                            .vortex_expect("just created, cannot be polled to completion"),
                    );
                    return future.map_err(VortexError::from).boxed();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use vortex_buffer::ByteBuffer;

    use super::*;
    use crate::segments::SegmentSink;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;

    // Custom source that tracks how many times a segment is requested
    #[derive(Default, Clone)]
    struct CountingSegmentSource {
        segments: TestSegments,
        request_count: Arc<AtomicUsize>,
    }

    impl SegmentSource for CountingSegmentSource {
        fn request(&self, id: SegmentId) -> SegmentFuture {
            self.request_count.fetch_add(1, Ordering::SeqCst);
            self.segments.request(id)
        }
    }

    #[tokio::test]
    async fn test_shared_source_deduplicates_concurrent_requests() {
        let source = CountingSegmentSource::default();

        // Add a segment to the test source
        let data = ByteBuffer::from(vec![1, 2, 3, 4]);
        let seq_id = SequenceId::root().downgrade();
        source
            .segments
            .write(seq_id, vec![data.clone()])
            .await
            .unwrap();

        let shared_source = SharedSegmentSource::new(source.clone());

        // Request the same segment twice concurrently
        let id = SegmentId::from(0);
        let future1 = shared_source.request(id);
        let future2 = shared_source.request(id);

        // Both futures should resolve to the same data
        let (result1, result2) = futures::join!(future1, future2);
        assert_eq!(result1.unwrap().unwrap_host(), data);
        assert_eq!(result2.unwrap().unwrap_host(), data);

        // The inner source should have been called only once
        assert_eq!(source.request_count.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn test_shared_source_handles_dropped_futures() {
        let source = CountingSegmentSource::default();

        // Add a segment
        let data = ByteBuffer::from(vec![5, 6, 7, 8]);
        let seq_id = SequenceId::root().downgrade();
        source
            .segments
            .write(seq_id, vec![data.clone()])
            .await
            .unwrap();

        let shared_source = SharedSegmentSource::new(source.clone());
        let id = SegmentId::from(0);

        // Create and immediately drop a future
        {
            let _future = shared_source.request(id);
            // Future is dropped here
        }

        // A new request should still work correctly
        let result = shared_source.request(id).await;
        assert_eq!(result.unwrap().unwrap_host(), data);

        // Should have made 2 requests since the first was dropped before completion
        assert_eq!(source.request_count.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn test_shared_source_deduplicates_full_only_range_requests() {
        #[derive(Clone)]
        struct FullOnlyCountingSource {
            buffer: Option<ByteBuffer>,
            full_requests: Arc<AtomicUsize>,
            range_requests: Arc<AtomicUsize>,
            capability: RangeReadCapability,
        }

        impl SegmentSource for FullOnlyCountingSource {
            fn range_read_capability(&self, _id: SegmentId) -> RangeReadCapability {
                self.capability
            }

            fn request(&self, _id: SegmentId) -> SegmentFuture {
                self.full_requests.fetch_add(1, Ordering::SeqCst);
                let buffer = self.buffer.clone();
                async move {
                    tokio::task::yield_now().await;
                    let buf = buffer.ok_or_else(|| vortex_error::vortex_err!("auth failed"))?;
                    Ok(BufferHandle::new_host(buf))
                }
                .boxed()
            }

            fn request_range(&self, id: SegmentId, range: std::ops::Range<usize>) -> SegmentFuture {
                self.range_requests.fetch_add(1, Ordering::SeqCst);
                slice_segment_future(self.request(id), id, range)
            }
        }

        let aligned = ByteBuffer::copy_from_aligned(
            [10u8, 11, 12, 13, 14, 15, 16, 17],
            vortex_buffer::Alignment::new(8),
        );
        let full_requests = Arc::new(AtomicUsize::new(0));
        let range_requests = Arc::new(AtomicUsize::new(0));
        let shared = SharedSegmentSource::new(FullOnlyCountingSource {
            buffer: Some(aligned.clone()),
            full_requests: Arc::clone(&full_requests),
            range_requests: Arc::clone(&range_requests),
            capability: RangeReadCapability::FullOnly,
        });

        let id = SegmentId::from(0);
        // Unaligned start offset (1..4) + second range (3..7) + full request share 1 underlying read.
        let r1 = shared.request_range(id, 1..4);
        let r2 = shared.request_range(id, 3..7);
        let full = shared.request(id);
        let (b1, b2, b_full) = futures::join!(r1, r2, full);
        assert_eq!(b1.unwrap().unwrap_host().as_slice(), &[11, 12, 13]);
        assert_eq!(b2.unwrap().unwrap_host().as_slice(), &[13, 14, 15, 16]);
        assert_eq!(b_full.unwrap().unwrap_host(), aligned);
        assert_eq!(full_requests.load(Ordering::SeqCst), 1);
        assert_eq!(range_requests.load(Ordering::SeqCst), 0);

        // Dropping one of two pending range waiters keeps the remaining waiter's shared read alive.
        let r_drop = shared.request_range(id, 0..3);
        let r_keep = shared.request_range(id, 2..6);
        drop(r_drop);
        assert_eq!(
            r_keep.await.unwrap().unwrap_host().as_slice(),
            &[12, 13, 14, 15]
        );
        assert_eq!(full_requests.load(Ordering::SeqCst), 2);

        // Dropping all pending range waiters cancels the in-flight entry so a later range read
        // registers a fresh underlying request.
        {
            let _cancelled_a = shared.request_range(id, 0..2);
            let _cancelled_b = shared.request_range(id, 4..8);
        }
        assert_eq!(full_requests.load(Ordering::SeqCst), 3);
        assert_eq!(
            shared
                .request_range(id, 4..8)
                .await
                .unwrap()
                .unwrap_host()
                .as_slice(),
            &[14, 15, 16, 17]
        );
        assert_eq!(full_requests.load(Ordering::SeqCst), 4);

        // Out-of-bounds range errors cleanly.
        assert!(shared.request_range(id, 5..9).await.is_err());

        // Underlying authentication/read failure propagates to range callers.
        let failing = SharedSegmentSource::new(FullOnlyCountingSource {
            buffer: None,
            full_requests: Arc::default(),
            range_requests: Arc::default(),
            capability: RangeReadCapability::FullOnly,
        });
        assert!(failing.request_range(id, 0..2).await.is_err());

        // Plain sources preserve direct inner `request_range` delegation.
        let plain_ranges = Arc::new(AtomicUsize::new(0));
        let plain = SharedSegmentSource::new(FullOnlyCountingSource {
            buffer: Some(aligned),
            full_requests: Arc::default(),
            range_requests: Arc::clone(&plain_ranges),
            capability: RangeReadCapability::Plain,
        });
        assert_eq!(
            plain
                .request_range(id, 2..5)
                .await
                .unwrap()
                .unwrap_host()
                .as_slice(),
            &[12, 13, 14]
        );
        assert_eq!(plain_ranges.load(Ordering::SeqCst), 1);
    }
}
