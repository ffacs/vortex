// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Authenticate whole data segments after retrieving ciphertext from the cache.

use std::sync::Arc;

use futures::FutureExt;
use vortex_array::buffer::BufferHandle;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_layout::segments::RangeReadCapability;
use vortex_layout::segments::SegmentCache;
use vortex_layout::segments::SegmentFuture;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSource;
use vortex_layout::segments::SharedSegmentSource;

use crate::Footer;
use crate::SegmentSpec;
use crate::encryption::Encrypted;
use crate::encryption::NONCE_TAG_LEN;
use crate::encryption::SegmentCipher;
use crate::encryption::SegmentRole;

/// Authenticate and decrypt whole data segments using a single shared state per opened file.
pub(crate) fn decrypting_segment_source(
    raw: Arc<dyn SegmentSource>,
    cipher: Arc<SegmentCipher>,
    footer: &Footer,
    plaintext_cache: Option<Arc<dyn SegmentCache>>,
) -> VortexResult<Arc<dyn SegmentSource>> {
    vortex_ensure!(
        footer.layout().is::<Encrypted>(),
        "Missing encrypted layout"
    );
    Ok(Arc::new(SharedSegmentSource::new(DecryptingSegmentSource(
        Arc::new(DecryptingState {
            raw,
            cipher,
            segments: Arc::clone(footer.segment_map()),
            plaintext_cache,
        }),
    ))))
}

struct DecryptingState {
    raw: Arc<dyn SegmentSource>,
    cipher: Arc<SegmentCipher>,
    segments: Arc<[SegmentSpec]>,
    plaintext_cache: Option<Arc<dyn SegmentCache>>,
}

struct DecryptingSegmentSource(Arc<DecryptingState>);

impl SegmentSource for DecryptingSegmentSource {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        let Some(&spec) = self.0.segments.get(*id as usize) else {
            return futures::future::ready(Err(vortex_err!("Unknown encrypted segment {id}")))
                .boxed();
        };
        let state = Arc::clone(&self.0);
        // Register before polling so the IO driver can coalesce adjacent segment requests.
        let read = state.raw.request(id);
        async move {
            if let Some(cache) = &state.plaintext_cache
                && let Ok(Some(segment)) = cache.get(id).await
            {
                vortex_ensure!(
                    segment.len().checked_add(NONCE_TAG_LEN) == Some(spec.length as usize),
                    "Incorrect cached plaintext segment length"
                );
                return Ok(BufferHandle::new_host(segment.aligned(spec.alignment)));
            }
            let bytes = read.await?.try_into_host()?.await?;
            vortex_ensure!(
                bytes.len() == spec.length as usize,
                "Incorrect segment length"
            );
            let plain = state
                .cipher
                .decrypt(SegmentRole::Data(*id), bytes, spec.alignment)?;
            if let Some(cache) = &state.plaintext_cache
                && let Err(e) = cache.put(id, plain.clone()).await
            {
                tracing::warn!("Failed to store decrypted segment {id} in cache: {e}");
            }
            Ok(BufferHandle::new_host(plain))
        }
        .boxed()
    }

    // Ordinary request_range uses the trait default, authenticating before slicing.
    fn range_read_capability(&self, _id: SegmentId) -> RangeReadCapability {
        RangeReadCapability::FullOnly
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use vortex_buffer::Alignment;

    use super::*;
    use crate::encryption::EncryptionAlgorithm;
    use crate::encryption::EncryptionKey;
    use crate::encryption::KeyConfig;

    #[derive(Default)]
    struct CountingSource(AtomicUsize);

    impl SegmentSource for CountingSource {
        fn request(&self, _id: SegmentId) -> SegmentFuture {
            self.0.fetch_add(1, Ordering::Relaxed);
            futures::future::pending().boxed()
        }
    }

    #[test]
    fn encrypted_reads_register_before_polling() -> VortexResult<()> {
        let raw = Arc::new(CountingSource::default());
        let cipher = KeyConfig::new(EncryptionKey::from([42; 32]), b"key".as_slice())
            .file_cipher(EncryptionAlgorithm::AesGcm, None)?;
        let source: Arc<dyn SegmentSource> = Arc::new(SharedSegmentSource::new(
            DecryptingSegmentSource(Arc::new(DecryptingState {
                raw: Arc::<CountingSource>::clone(&raw),
                cipher: Arc::new(cipher),
                segments: Arc::from([SegmentSpec {
                    offset: 0,
                    length: u32::try_from(NONCE_TAG_LEN)?,
                    alignment: Alignment::none(),
                }]),
                plaintext_cache: None,
            })),
        ));
        let read = source.request(SegmentId::from(0));
        assert_eq!(raw.0.load(Ordering::Relaxed), 1);

        let invalid = source.request(SegmentId::from(1));
        assert!(matches!(invalid.now_or_never(), Some(Err(_))));
        assert_eq!(raw.0.load(Ordering::Relaxed), 1);
        drop(read);
        Ok(())
    }
}
