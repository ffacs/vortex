// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use async_trait::async_trait;
use parking_lot::Mutex;
use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::stream::ArrayStreamExt;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_io::session::RuntimeSession;
use vortex_layout::segments::SegmentCache;
use vortex_layout::segments::SegmentId;
use vortex_layout::session::LayoutSession;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use super::*;
use crate::Footer;
use crate::OpenOptionsSessionExt;
use crate::VortexFile;
use crate::WriteOptionsSessionExt;

fn session() -> VortexSession {
    let session = vortex_array::array_session()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    crate::register_default_encodings(&session);
    session
}

fn encryption() -> FileEncryption {
    FileEncryption::new(KeyConfig::new(
        EncryptionKey::from([42; 32]),
        b"k1".as_slice(),
    ))
}

fn decryption() -> FileDecryption {
    FileDecryption::new(Arc::new(EncryptionKey::from([42; 32])))
}

fn flip(bytes: &ByteBuffer, offset: u64) -> VortexResult<ByteBuffer> {
    let mut copy = bytes.to_vec();
    copy[usize::try_from(offset)?] ^= 1;
    Ok(ByteBuffer::from(copy))
}

async fn write_i32(
    session: &VortexSession,
    len: i32,
    enc: Option<FileEncryption>,
) -> VortexResult<(ArrayRef, ByteBuffer, Footer)> {
    let array = PrimitiveArray::from_iter(0..len).into_array();
    let mut opts = session.write_options();
    if let Some(enc) = enc {
        opts = opts.with_encryption(enc);
    }
    let mut out = ByteBufferMut::empty();
    let summary = opts.write(&mut out, array.to_array_stream()).await?;
    Ok((array, out.freeze(), summary.footer().clone()))
}

async fn assert_reads_all(file: &VortexFile, expected: &ArrayRef) -> VortexResult<()> {
    let rows = file.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(rows, expected);
    Ok(())
}

#[tokio::test]
async fn encrypted_open_authenticates_keys_prefix_and_footer_before_use() -> VortexResult<()> {
    let session = session();
    let prefix = b"tenant/file-1".as_slice();
    let (array, bytes, footer) =
        write_i32(&session, 256, Some(encryption().with_aad_prefix(prefix))).await?;
    let open = |keys: FileDecryption| {
        session
            .open_options()
            .with_decryption(keys)
            .open_buffer(bytes.clone())
    };

    assert!(session.open_options().open_buffer(bytes.clone()).is_err());
    assert!(open(decryption()).is_err());
    assert!(open(decryption().with_aad_prefix(b"other".as_slice())).is_err());
    let wrong = FileDecryption::new(Arc::new(EncryptionKey::from([43; 32])));
    assert!(open(wrong.with_aad_prefix(prefix)).is_err());

    let keys = decryption().with_aad_prefix(prefix);
    let good = open(keys.clone())?;
    assert!(
        session
            .open_options()
            .with_footer(footer.clone())
            .open_buffer(bytes.clone())
            .is_err()
    );
    assert!(
        session
            .open_options()
            .with_footer(footer.clone())
            .with_decryption(decryption())
            .open_buffer(bytes.clone())
            .is_err()
    );
    let from_cached_footer = session
        .open_options()
        .with_footer(footer.clone())
        .with_decryption(keys.clone())
        .open_buffer(bytes.clone())?;
    assert_reads_all(&from_cached_footer, &array).await?;
    assert!(footer.into_serializer().serialize().is_err());

    let tail = good
        .footer()
        .segments_end()
        .ok_or_else(|| vortex_err!("No footer"))?;
    assert!(
        session
            .open_options()
            .with_decryption(keys)
            .open_buffer(flip(&bytes, tail)?)
            .is_err()
    );

    let count = Arc::new(AtomicUsize::new(0));
    let hits = Arc::clone(&count);
    let retriever = FileDecryption::new(Arc::new(move |id: &[u8]| {
        assert_eq!(id, b"k1");
        hits.fetch_add(1, Ordering::Relaxed);
        Ok(EncryptionKey::from([42; 32]))
    }))
    .with_aad_prefix(prefix);
    let file = session
        .open_options()
        .with_decryption(retriever)
        .open_buffer(bytes)?;
    assert_reads_all(&file, &array).await?;
    assert_eq!(count.load(Ordering::Relaxed), 1);
    Ok(())
}

#[tokio::test]
async fn plaintext_files_are_rejected_unless_explicitly_allowed() -> VortexResult<()> {
    let session = session();
    let (_, plain, footer) = write_i32(&session, 32, None).await?;
    for with_footer in [false, true] {
        let opts = || {
            let mut opts = session.open_options();
            if with_footer {
                opts = opts.with_footer(footer.clone());
            }
            opts
        };
        assert!(
            opts()
                .with_decryption(decryption())
                .open_buffer(plain.clone())
                .is_err()
        );
        let file = opts()
            .with_decryption(decryption().with_plaintext_files_allowed())
            .open_buffer(plain.clone())?;
        assert_eq!(file.row_count(), 32);
    }
    Ok(())
}

fn unhex(s: &str) -> VortexResult<Vec<u8>> {
    (0..s.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&s[i..i + 2], 16).map_err(|_| vortex_err!("Invalid test vector"))
        })
        .collect()
}

#[test]
fn independent_gcm_vector() -> VortexResult<()> {
    // Fixed, public OpenSSL reference vector. Never reuse these keys or nonces in production.
    let spec = EncryptionSpec {
        algorithm: EncryptionAlgorithm::AesGcm,
        aad_file_unique: (16..32u8).collect::<Vec<_>>().into(),
        key_metadata: Arc::from(b"k1".as_slice()),
        requires_aad_prefix: false,
    };
    let cipher = SegmentCipher::new(
        spec,
        EncryptionKey::try_from_slice(&(0..32u8).collect::<Vec<_>>())?,
        &[],
    )?;
    let sealed = unhex(concat!(
        "d23ba473689d1c09127548c5cd15faf6c058fe8f939575f974ef760955974016",
        "55afc727aa0013fd3cd444b9742431e7d21bdebdae091b56f65b4526708f34e2",
        "202122232425262728292a2b",
        "d1a84d952523fbced9f0525ef013a85b"
    ))?;
    let expected = (0..64u8).collect::<Vec<_>>();
    let strict = cipher.decrypt(
        SegmentRole::Data(0),
        ByteBuffer::copy_from(&sealed),
        Alignment::none(),
    )?;
    assert_eq!(&strict[..], &expected);
    Ok(())
}

#[derive(Default)]
struct RecordingCache {
    entries: Mutex<HashMap<SegmentId, ByteBuffer>>,
    hits: AtomicUsize,
}

#[async_trait]
impl SegmentCache for RecordingCache {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        let found = self.entries.lock().get(&id).cloned();
        if found.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        }
        Ok(found)
    }

    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()> {
        self.entries.lock().insert(id, buffer);
        Ok(())
    }
}

#[tokio::test]
async fn plaintext_cache_stores_decrypted_segments_and_isolates_modes() -> VortexResult<()> {
    let session = session();
    let (array, bytes, footer) = write_i32(&session, 256, Some(encryption())).await?;
    let open_with_cache = |dec: FileDecryption, cache: &Arc<RecordingCache>| {
        session
            .open_options()
            .with_initial_read_cache(false)
            .with_decryption(dec)
            .with_segment_cache(Arc::clone(cache) as Arc<dyn SegmentCache>)
            .open_read(bytes.clone())
    };

    // Default mode caches ciphertext under segment id 0.
    let cipher_cache = Arc::new(RecordingCache::default());
    let file = open_with_cache(decryption(), &cipher_cache).await?;
    assert_reads_all(&file, &array).await?;
    let seg = footer.segment_map()[0];
    let ciphertext = bytes.slice_unaligned(
        usize::try_from(seg.offset)?..usize::try_from(seg.offset + u64::from(seg.length))?,
    );
    let cached_cipher = cipher_cache
        .entries
        .lock()
        .get(&SegmentId::from(0))
        .cloned()
        .ok_or_else(|| vortex_err!("segment 0 should be cached as ciphertext"))?;
    assert_eq!(cached_cipher.as_slice(), ciphertext.as_slice());

    // Plaintext cache stores decrypted bytes under id | (1 << 31) and serves repeated scans.
    let plain_cache = Arc::new(RecordingCache::default());
    let file = open_with_cache(decryption().with_plaintext_cache(), &plain_cache).await?;
    assert_reads_all(&file, &array).await?;
    assert_eq!(plain_cache.hits.load(Ordering::Relaxed), 0);
    assert!(!plain_cache.entries.lock().contains_key(&SegmentId::from(0)));
    let cached_plain = plain_cache
        .entries
        .lock()
        .get(&SegmentId::from(1u32 << 31))
        .cloned()
        .ok_or_else(|| vortex_err!("segment 0 should be cached as plaintext"))?;
    assert_eq!(cached_plain.len() + NONCE_TAG_LEN, ciphertext.len());
    assert_ne!(cached_plain.as_slice(), &ciphertext[..cached_plain.len()]);

    assert_reads_all(&file, &array).await?;
    assert!(plain_cache.hits.load(Ordering::Relaxed) >= 1);
    Ok(())
}

#[rstest]
#[case::ciphertext_then_plaintext(false)]
#[case::plaintext_then_ciphertext(true)]
#[tokio::test]
async fn shared_cache_can_switch_between_ciphertext_and_plaintext_modes(
    #[case] first_plaintext: bool,
) -> VortexResult<()> {
    let session = session();
    let (array, bytes, _) = write_i32(&session, 64, Some(encryption())).await?;
    let cache: Arc<dyn SegmentCache> = Arc::new(RecordingCache::default());

    for plaintext in [first_plaintext, !first_plaintext] {
        let dec = if plaintext {
            decryption().with_plaintext_cache()
        } else {
            decryption()
        };
        let file = session
            .open_options()
            .with_initial_read_cache(false)
            .with_decryption(dec)
            .with_segment_cache(Arc::clone(&cache))
            .open_read(bytes.clone())
            .await?;
        assert_reads_all(&file, &array).await?;
    }
    Ok(())
}

#[tokio::test]
async fn cached_footer_open_buffer_avoids_nested_block_on_and_async_retriever_suspends()
-> VortexResult<()> {
    struct YieldingRetriever(EncryptionKey);

    #[async_trait]
    impl KeyRetriever for YieldingRetriever {
        async fn retrieve_key(&self, _key_metadata: &[u8]) -> VortexResult<EncryptionKey> {
            tokio::task::yield_now().await;
            Ok(self.0.clone())
        }
    }

    let session = session();
    let (_, plain_bytes, plain_footer) = write_i32(&session, 32, None).await?;
    let (array, enc_bytes, enc_footer) = write_i32(&session, 32, Some(encryption())).await?;

    // `futures::executor::block_on` panics on nested `LocalPool` entry; cached footers with
    // plaintext or static keys must resolve on the first poll without entering `block_on`.
    futures::executor::block_on(async {
        let plain = session
            .open_options()
            .with_footer(plain_footer)
            .open_buffer(plain_bytes)?;
        assert_eq!(plain.row_count(), 32);

        let enc = session
            .open_options()
            .with_footer(enc_footer)
            .with_decryption(decryption())
            .open_buffer(enc_bytes.clone())?;
        assert_eq!(enc.row_count(), 32);
        VortexResult::Ok(())
    })?;

    let yielding = FileDecryption::new(Arc::new(YieldingRetriever(EncryptionKey::from([42; 32]))));
    let async_file = session
        .open_options()
        .with_decryption(yielding)
        .open_buffer_async(enc_bytes)
        .await?;
    assert_reads_all(&async_file, &array).await
}

#[tokio::test]
async fn optional_statistics_drop_unreadable_payload_after_auth_but_reject_tampering()
-> VortexResult<()> {
    use flatbuffers::root;
    use vortex_array::expr::stats::Stat;
    use vortex_flatbuffers::ReadFlatBuffer;

    use crate::EOF_SIZE;
    use crate::footer::postscript::Postscript;

    fn read_postscript(bytes: &[u8]) -> VortexResult<Postscript> {
        let ps_len = u16::from_le_bytes([bytes[bytes.len() - 6], bytes[bytes.len() - 5]]) as usize;
        let ps_start = bytes.len() - EOF_SIZE - ps_len;
        let fb =
            root::<vortex_flatbuffers::footer::Postscript>(&bytes[ps_start..ps_start + ps_len])?;
        Postscript::read_flatbuffer(&fb)
    }

    let session = session();
    let array = PrimitiveArray::from_iter(0i32..64).into_array();

    // 1. Plaintext file with corrupted statistics drops optional stats instead of failing open.
    let mut plain_out = ByteBufferMut::empty();
    session
        .write_options()
        .with_file_statistics(vec![Stat::Min, Stat::Max])
        .write(&mut plain_out, array.clone().to_array_stream())
        .await?;
    let plain_bytes = plain_out.freeze();
    let plain_ps = read_postscript(&plain_bytes)?;
    let plain_stats = plain_ps.statistics.expect("statistics written");
    let mut bad_plain = plain_bytes.to_vec();
    for b in &mut bad_plain
        [plain_stats.offset as usize..plain_stats.offset as usize + plain_stats.length as usize]
    {
        *b = 0xff;
    }
    let opened_plain = session
        .open_options()
        .open_buffer(ByteBuffer::from(bad_plain))?;
    assert!(opened_plain.file_stats().is_none());

    // 2. Encrypted file with tampered statistics fails GCM authentication, while authenticated
    //    unrecognized statistics bytes are ignored cleanly.
    let key = EncryptionKey::from([42; 32]);
    let mut enc_out = ByteBufferMut::empty();
    session
        .write_options()
        .with_file_statistics(vec![Stat::Min, Stat::Max])
        .with_encryption(encryption())
        .write(&mut enc_out, array.clone().to_array_stream())
        .await?;
    let enc_bytes = enc_out.freeze();
    let enc_ps = read_postscript(&enc_bytes)?;
    let enc_stats = enc_ps.statistics.as_ref().expect("encrypted statistics");

    let tampered = flip(&enc_bytes, enc_stats.offset)?;
    assert!(
        session
            .open_options()
            .with_decryption(decryption())
            .open_buffer(tampered)
            .is_err()
    );

    // Replace the statistics payload in place with an authenticated non-FlatBuffer blob of the
    // exact same length so segment offsets remain unchanged.
    let cipher = SegmentCipher::new(enc_stats.encryption.clone(), key, &[])?;
    let plain_len = enc_stats.length as usize - NONCE_TAG_LEN;
    let sealed_garbage = cipher.encrypt(
        SegmentRole::Statistics,
        &[ByteBuffer::from(vec![0xffu8; plain_len])],
        enc_stats.alignment,
    )?;
    assert_eq!(sealed_garbage.len(), enc_stats.length as usize);
    let mut rebuilt = enc_bytes.to_vec();
    rebuilt[enc_stats.offset as usize..enc_stats.offset as usize + sealed_garbage.len()]
        .copy_from_slice(&sealed_garbage);

    let opened_enc = session
        .open_options()
        .with_decryption(decryption())
        .open_buffer(ByteBuffer::from(rebuilt))?;
    assert!(opened_enc.file_stats().is_none());
    let rows = opened_enc.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(rows, array);
    Ok(())
}
