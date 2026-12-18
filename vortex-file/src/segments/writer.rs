// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSeal;
use vortex_layout::segments::SegmentSink;
use vortex_layout::sequence::SequenceId;

use crate::footer::SegmentSpec;

pub struct BufferedSegmentSink {
    buffers: kanal::AsyncSender<ByteBuffer>,
    state: Mutex<WriterState>,
}

struct WriterState {
    byte_offset: u64,
    specs: Vec<SegmentSpec>,
    incomplete: bool,
}

impl BufferedSegmentSink {
    pub fn new(send: kanal::AsyncSender<ByteBuffer>, byte_offset: u64) -> Self {
        Self {
            buffers: send,
            state: Mutex::new(WriterState {
                byte_offset,
                specs: Vec::new(),
                incomplete: false,
            }),
        }
    }

    /// Return the ordered segment specs after the layout has finished writing.
    pub fn segment_specs(&self) -> VortexResult<Arc<[SegmentSpec]>> {
        let state = self.state.lock();
        vortex_ensure!(!state.incomplete, "Cannot finalize an incomplete segment");
        Ok(state.specs.clone().into())
    }

    async fn write_segment(
        &self,
        mut sequence_id: SequenceId,
        buffers: Vec<ByteBuffer>,
        seal: Option<SegmentSeal>,
    ) -> VortexResult<SegmentId> {
        // Holding the collapsed sequence id serializes assignment and emission, including
        // the seal. No mutex is held while encrypting a segment or waiting on the channel.
        // TODO: Reserve the ordered slot via a oneshot channel and drop `sequence_id` before
        // running `seal` (like upstream) so segments encrypt in parallel while the writer loop
        // tracks offsets and specs without `self.state`.
        sequence_id.collapse().await;
        let (segment_id, byte_offset) = {
            let mut state = self.state.lock();
            vortex_ensure!(!state.incomplete, "Previous segment write did not complete");
            // Even if a custom strategy discards an error or drops a pending send, the
            // writer cannot issue the same ID again or commit a malformed file.
            state.incomplete = true;
            (SegmentId::try_from(state.specs.len())?, state.byte_offset)
        };
        // The plaintext's first buffer carries the alignment needed after decryption.
        let alignment = buffers
            .first()
            .map(|buffer| buffer.alignment())
            .unwrap_or_else(Alignment::none);
        // TODO: Avoid the extra plaintext memcpy in `SegmentCipher::encrypt` via single-pass
        // encryption.
        let buffers = match seal {
            Some(seal) => vec![seal(segment_id, buffers)?],
            None => buffers,
        };
        let length = buffers.iter().try_fold(0u32, |n, buf| {
            u32::try_from(buf.len())
                .ok()
                .and_then(|len| n.checked_add(len))
                .ok_or_else(|| vortex_err!("Segment buffer length exceeds maximum u32"))
        })?;
        let offset = byte_offset
            .checked_next_multiple_of(*alignment as u64)
            .ok_or_else(|| vortex_err!("Segment alignment overflows file offset"))?;
        let end = offset
            .checked_add(u64::from(length))
            .ok_or_else(|| vortex_err!("Segment length overflows file offset"))?;
        let padding = usize::try_from(offset - byte_offset)?;
        if padding > 0 {
            self.send(ByteBuffer::zeroed(padding)).await?;
        }
        for buffer in buffers {
            self.send(buffer).await?;
        }
        let mut state = self.state.lock();
        state.specs.push(SegmentSpec {
            offset,
            length,
            alignment,
        });
        state.byte_offset = end;
        state.incomplete = false;
        Ok(segment_id)
    }

    async fn send(&self, buffer: ByteBuffer) -> VortexResult<()> {
        self.buffers
            .send(buffer)
            .await
            .map_err(|err| vortex_err!("Segment output channel closed: {err}"))
    }
}

#[async_trait]
impl SegmentSink for BufferedSegmentSink {
    async fn write(
        &self,
        sequence_id: SequenceId,
        buffers: Vec<ByteBuffer>,
    ) -> VortexResult<SegmentId> {
        self.write_segment(sequence_id, buffers, None).await
    }

    async fn write_sealed(
        &self,
        sequence_id: SequenceId,
        buffers: Vec<ByteBuffer>,
        seal: SegmentSeal,
    ) -> VortexResult<SegmentId> {
        self.write_segment(sequence_id, buffers, Some(seal)).await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use futures::FutureExt;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_layout::segments::SegmentSink;
    use vortex_layout::sequence::SequenceId;

    use super::BufferedSegmentSink;

    #[tokio::test]
    async fn sealed_segments_keep_input_alignment_and_use_physical_lengths() -> VortexResult<()> {
        let (send, recv) = kanal::bounded_async(4);
        let sink = BufferedSegmentSink::new(send, 4);
        let alignment = Alignment::new(8);
        let mut seq = SequenceId::root();
        let first = seq.advance();
        let second = seq.advance();
        let write = |id| {
            sink.write_sealed(
                id,
                vec![
                    ByteBuffer::copy_from_aligned([7], alignment),
                    ByteBuffer::copy_from([8, 9]),
                ],
                Arc::new(|id, buffers| {
                    assert_eq!(buffers.len(), 2);
                    Ok(ByteBuffer::copy_from([u8::try_from(*id)? + 1; 5]))
                }),
            )
        };
        // Poll the later write first. The assigned IDs must still follow the input order.
        let (later, earlier) = futures::join!(write(second), write(first));
        assert_eq!(*earlier?, 0);
        assert_eq!(*later?, 1);
        let specs = sink.segment_specs()?;
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].offset, 8);
        assert_eq!(specs[1].offset, 16);
        for spec in specs.iter() {
            assert_eq!(spec.length, 5);
            assert_eq!(spec.alignment, alignment);
        }
        drop(sink);
        for expected in [vec![0; 4], vec![1; 5], vec![0; 3], vec![2; 5]] {
            let actual = recv
                .recv()
                .await
                .map_err(|err| vortex_err!("Missing bytes: {err}"))?;
            assert_eq!(actual.as_slice(), expected);
        }
        Ok(())
    }

    #[tokio::test]
    async fn failed_seal_never_emits_plaintext_or_commits_a_spec() {
        let (send, recv) = kanal::bounded_async(1);
        let sink = BufferedSegmentSink::new(send, 4);
        let result = sink
            .write_sealed(
                SequenceId::root().advance(),
                vec![ByteBuffer::copy_from(b"secret")],
                Arc::new(|_, _| Err(vortex_err!("seal failed"))),
            )
            .await;
        assert!(result.is_err());
        assert!(sink.state.lock().specs.is_empty());
        assert!(sink.segment_specs().is_err());
        assert!(recv.is_empty());
    }

    #[test]
    fn cancelled_send_prevents_further_writes_and_finalization() {
        let (send, _recv) = kanal::bounded_async(1);
        let sink = BufferedSegmentSink::new(send, 4);
        let mut seq = SequenceId::root();
        // The first buffer fills the channel, so dropping the pending second send
        // would leave an orphaned prefix in the output.
        let write = sink.write(seq.advance(), vec![ByteBuffer::zeroed(1); 2]);
        assert!(write.now_or_never().is_none());
        assert!(sink.segment_specs().is_err());
        let retry = sink.write(seq.advance(), vec![ByteBuffer::zeroed(1)]);
        assert!(matches!(retry.now_or_never(), Some(Err(_))));
    }

    #[tokio::test]
    async fn closed_output_is_a_write_error() {
        let (send, recv) = kanal::bounded_async(1);
        drop(recv);
        let sink = BufferedSegmentSink::new(send, 4);
        let result = sink
            .write(
                SequenceId::root().advance(),
                vec![ByteBuffer::copy_from(b"data")],
            )
            .await;
        assert!(result.is_err());
    }
}
