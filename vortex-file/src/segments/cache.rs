// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::RwLock;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_layout::segments::SegmentCache;
use vortex_layout::segments::SegmentId;
use vortex_utils::aliases::hash_map::HashMap;

/// Segment cache containing the initial read segments.
pub struct InitialReadSegmentCache {
    pub initial: RwLock<HashMap<SegmentId, ByteBuffer>>,
    pub fallback: Arc<dyn SegmentCache>,
}

#[async_trait]
impl SegmentCache for InitialReadSegmentCache {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        if let Some(buffer) = self.initial.read().get(&id) {
            return Ok(Some(buffer.clone()));
        }
        self.fallback.get(id).await
    }

    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()> {
        self.fallback.put(id, buffer).await
    }
}

/// The bit that [`PlaintextSegmentCache`] sets in the segment ids it gives to its cache.
const PLAINTEXT_ID_BIT: u32 = 1 << 31;

/// A view of a [`SegmentCache`] that keeps the plaintext of an encrypted file apart from its
/// ciphertext.
///
/// The cache keeps the ciphertext of a segment under the segment id. This view keeps the
/// plaintext under the segment id with [`PLAINTEXT_ID_BIT`] set. Thus, opens of one file with
/// different cache modes can share a cache and never read the entries of the other mode. Segment
/// ids that already have the bit set are not cached.
pub(crate) struct PlaintextSegmentCache {
    inner: Arc<dyn SegmentCache>,
}

impl PlaintextSegmentCache {
    pub(crate) fn new(inner: Arc<dyn SegmentCache>) -> Self {
        Self { inner }
    }

    /// The id that the plaintext of segment `id` uses in the cache, or `None` if it has none.
    fn plaintext_id(id: SegmentId) -> Option<SegmentId> {
        (*id & PLAINTEXT_ID_BIT == 0).then(|| SegmentId::from(*id | PLAINTEXT_ID_BIT))
    }
}

#[async_trait]
impl SegmentCache for PlaintextSegmentCache {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        match Self::plaintext_id(id) {
            Some(id) => self.inner.get(id).await,
            None => Ok(None),
        }
    }

    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()> {
        match Self::plaintext_id(id) {
            Some(id) => self.inner.put(id, buffer).await,
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_layout::segments::MokaSegmentCache;
    use vortex_layout::segments::SegmentCache;
    use vortex_layout::segments::SegmentId;

    use super::PLAINTEXT_ID_BIT;
    use super::PlaintextSegmentCache;

    #[tokio::test]
    async fn plaintext_cache_isolates_ids_and_skips_high_bit() -> VortexResult<()> {
        let inner = Arc::new(MokaSegmentCache::new(1024));
        let plaintext = PlaintextSegmentCache::new(Arc::clone(&inner) as Arc<dyn SegmentCache>);

        inner
            .put(SegmentId::from(0), ByteBuffer::copy_from(b"cipher"))
            .await?;
        plaintext
            .put(SegmentId::from(0), ByteBuffer::copy_from(b"plain"))
            .await?;

        assert_eq!(
            inner.get(SegmentId::from(0)).await?.as_deref(),
            Some(b"cipher".as_slice())
        );
        assert_eq!(
            inner
                .get(SegmentId::from(PLAINTEXT_ID_BIT))
                .await?
                .as_deref(),
            Some(b"plain".as_slice())
        );
        assert_eq!(
            plaintext.get(SegmentId::from(0)).await?.as_deref(),
            Some(b"plain".as_slice())
        );

        let high = SegmentId::from(PLAINTEXT_ID_BIT);
        plaintext
            .put(high, ByteBuffer::copy_from(b"ignored"))
            .await?;
        assert!(plaintext.get(high).await?.is_none());
        Ok(())
    }
}
