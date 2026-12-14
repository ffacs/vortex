// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::sync::Arc;

use async_stream::stream;
use async_trait::async_trait;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::stream;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::children::OwnedLayoutChildren;
use crate::layouts::chunked::ChunkedLayout;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt as _;

/// Writes each input chunk as a child layout, preserving input order.
#[derive(Clone)]
pub struct ChunkedLayoutStrategy {
    /// The layout strategy for each chunk.
    pub chunk_strategy: Arc<dyn LayoutStrategy>,
    max_concurrent_children: NonZeroUsize,
}

impl ChunkedLayoutStrategy {
    /// Create a writer with no limit on the number of concurrent children.
    pub fn new<S: LayoutStrategy>(chunk_strategy: S) -> Self {
        Self {
            chunk_strategy: Arc::new(chunk_strategy),
            max_concurrent_children: NonZeroUsize::MAX,
        }
    }

    /// Sets the maximum number of child layouts processed concurrently.
    ///
    /// With a finite limit, each child must be able to finish writing its chunk without
    /// waiting for the writer to poll later chunks.
    pub fn with_max_concurrent_children(mut self, max_concurrent_children: NonZeroUsize) -> Self {
        self.max_concurrent_children = max_concurrent_children;
        self
    }
}

#[async_trait]
impl LayoutStrategy for ChunkedLayoutStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        mut eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let dtype = stream.dtype().clone();
        let dtype2 = dtype.clone();
        let chunk_strategy = Arc::clone(&self.chunk_strategy);
        let handle = session.handle();

        // We spawn each child to allow parallelism when processing chunks.
        let stream = stream! {
            let mut stream = stream;
            while let Some(chunk) = stream.next().await {
                let chunk_eof = eof.split_off();

                let chunk_strategy = Arc::clone(&chunk_strategy);
                let ctx = ctx.clone();
                let segment_sink = Arc::clone(&segment_sink);
                let dtype = dtype2.clone();
                let session = session.clone();

                yield handle.spawn_nested(move |_| async move {
                    chunk_strategy
                        .write_stream(
                            ctx,
                            segment_sink,
                            SequentialStreamAdapter::new(
                                dtype,
                                stream::iter([chunk]),
                            )
                            .sendable(),
                            chunk_eof,
                            &session,
                        )
                        .await
                })
            }
        };

        let mut child_layouts: Vec<LayoutRef> = stream
            .buffered(self.max_concurrent_children.get())
            .try_collect()
            .await?;

        if child_layouts.len() == 1 {
            Ok(child_layouts.pop().vortex_expect("must have one child"))
        } else {
            let row_count = child_layouts.iter().map(|layout| layout.row_count()).sum();
            Ok(ChunkedLayout::new(
                row_count,
                dtype,
                OwnedLayoutChildren::layout_children(child_layouts),
            )
            .into_layout())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use async_stream::try_stream;
    use vortex_array::ArrayContext;
    use vortex_array::IntoArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_error::VortexResult;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;

    use super::ChunkedLayoutStrategy;
    use crate::LayoutStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::segments::SegmentId;
    use crate::segments::SegmentSource;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialStreamAdapter;
    use crate::sequence::SequentialStreamExt;
    use crate::test::new_session;

    #[test]
    fn one_child_at_a_time_finishes_each_write_before_polling_again() -> VortexResult<()> {
        let segments = Arc::new(TestSegments::default());
        let written = Arc::clone(&segments);
        let (mut ptr, eof) = SequenceId::root().split();
        let chunks = try_stream! {
            for index in 0..3u32 {
                yield (ptr.advance(), PrimitiveArray::from_iter([index]).into_array());
                // Each flat child writes exactly one segment. This fails if the writer reads ahead.
                written.request(SegmentId::from(index)).await?;
            }
        };
        let dtype = DType::Primitive(PType::U32, Nullability::NonNullable);
        let stream = SequentialStreamAdapter::new(dtype, chunks).sendable();
        let strategy = ChunkedLayoutStrategy::new(FlatLayoutStrategy::default())
            .with_max_concurrent_children(NonZeroUsize::MIN);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(ArrayContext::empty().into(), segments, stream, eof, &session)
                .await
        })?;
        assert_eq!(layout.row_count(), 3);
        Ok(())
    }
}
