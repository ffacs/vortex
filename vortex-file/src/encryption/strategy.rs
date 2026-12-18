// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use vortex_array::ArrayContext;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_layout::LayoutRef;
use vortex_layout::LayoutStrategy;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSeal;
use vortex_layout::segments::SegmentSink;
use vortex_layout::segments::SegmentSinkRef;
use vortex_layout::sequence::SendableSequentialStream;
use vortex_layout::sequence::SequenceId;
use vortex_layout::sequence::SequencePointer;
use vortex_session::VortexSession;

use crate::encryption::Encrypted;
use crate::encryption::NONCE_TAG_LEN;
use crate::encryption::SegmentCipher;
use crate::encryption::SegmentRole;

// Reserve an invocation for dtype, layout, statistics and footer.
const MAX_ENCRYPTED_SEGMENTS: u64 = (1u64 << 32) - 4;

fn validate_segment_id(id: SegmentId) -> VortexResult<()> {
    vortex_ensure!(
        u64::from(*id) < MAX_ENCRYPTED_SEGMENTS,
        "Encrypted file exceeds its AES-GCM invocation limit"
    );
    Ok(())
}

/// Wrap the entire chosen strategy so data and auxiliary segments use the same key.
pub(crate) struct EncryptingStrategy {
    child: Arc<dyn LayoutStrategy>,
    seal: SegmentSeal,
}

impl EncryptingStrategy {
    pub(crate) fn new(child: Arc<dyn LayoutStrategy>, cipher: SegmentCipher) -> Self {
        let seal: SegmentSeal = Arc::new(move |segment_id, buffers| {
            validate_segment_id(segment_id)?;
            let stored_len = buffers.iter().try_fold(NONCE_TAG_LEN, |total, buffer| {
                total
                    .checked_add(buffer.len())
                    .ok_or_else(|| vortex_err!("Encrypted segment length overflow"))
            })?;
            vortex_ensure!(
                u32::try_from(stored_len).is_ok(),
                "Encrypted segment exceeds maximum u32"
            );
            cipher.encrypt(SegmentRole::Data(*segment_id), &buffers, Alignment::none())
        });
        Self { child, seal }
    }
}

#[async_trait]
impl LayoutStrategy for EncryptingStrategy {
    async fn write_stream(
        &self,
        ctx: ArrayContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let sink = Arc::new(SealingSegmentSink {
            inner: segment_sink,
            seal: Arc::clone(&self.seal),
        });
        let child = self
            .child
            .write_stream(ctx, sink, stream, eof, session)
            .await?;
        Ok(Encrypted::wrap(child))
    }

    fn buffered_bytes(&self) -> u64 {
        self.child.buffered_bytes()
    }
}

struct SealingSegmentSink {
    inner: SegmentSinkRef,
    seal: SegmentSeal,
}

#[async_trait]
impl SegmentSink for SealingSegmentSink {
    async fn write(
        &self,
        sequence_id: SequenceId,
        buffers: Vec<ByteBuffer>,
    ) -> VortexResult<SegmentId> {
        self.inner
            .write_sealed(sequence_id, buffers, Arc::clone(&self.seal))
            .await
    }

    // Keep the default rejection of write_sealed here. Nested strategies cannot
    // override the file's seal in a single-key file.
}

#[cfg(test)]
mod tests {
    use vortex_error::VortexResult;
    use vortex_layout::segments::SegmentId;

    use super::MAX_ENCRYPTED_SEGMENTS;
    use super::validate_segment_id;

    #[test]
    fn reserves_invocations_for_footer() -> VortexResult<()> {
        assert_eq!(MAX_ENCRYPTED_SEGMENTS, u64::from(u32::MAX - 3));
        validate_segment_id(SegmentId::from(u32::MAX - 4))?;
        assert!(validate_segment_id(SegmentId::from(u32::MAX - 3)).is_err());
        Ok(())
    }
}
