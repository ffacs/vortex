// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Deref;
use std::sync::Arc;

use flatbuffers::root;
use vortex_array::dtype::DType;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_flatbuffers::FlatBuffer;
use vortex_flatbuffers::ReadFlatBuffer;
use vortex_session::VortexSession;

use crate::EOF_SIZE;
use crate::Footer;
use crate::MAGIC_BYTES;
use crate::MAX_POSTSCRIPT_SIZE;
use crate::VERSION;
use crate::encryption::CipherResolver;
use crate::encryption::Encrypted;
use crate::encryption::FileDecryption;
use crate::encryption::NONCE_TAG_LEN;
use crate::encryption::SegmentCipher;
use crate::encryption::SegmentRole;
use crate::footer::FileStatistics;
use crate::footer::postscript::Postscript;
use crate::footer::postscript::PostscriptSegment;

/// Deserialize a footer from the end of a Vortex file or created from a
/// [`crate::footer::FooterSerializer`].
///
/// The deserializer is incremental because callers may initially read only the tail of a file. Call
/// [`deserialize`](Self::deserialize) until it returns [`DeserializeStep::Done`]. If it asks for
/// [`DeserializeStep::NeedMoreData`], prefix the requested bytes with [`prefix_data`](Self::prefix_data).
/// If it asks for [`DeserializeStep::NeedFileSize`], call [`with_size`](Self::with_size) and retry.
/// If it asks for [`DeserializeStep::NeedKeys`], await [`resolve_keys`](Self::resolve_keys) and
/// retry.
pub struct FooterDeserializer {
    // A buffer representing the end of a Vortex file.
    // During deserialization, we may need to expand this buffer by requesting more data from
    // the caller.
    buffer: ByteBuffer,
    // The session to use for deserialization.
    session: VortexSession,
    // The DType, if provided externally.
    dtype: Option<DType>,
    // Resolves the ciphers that decrypt encrypted footer segments.
    resolver: Arc<CipherResolver>,

    // Internal state that we accumulate

    // The size of the file containing the serialized footer. For a standalone footer, this is the
    // size of the footer blob rather than the data file described by the footer.
    file_size: Option<u64>,
    // The postscript, once we've parsed it.
    postscript: Option<Postscript>,
    postscript_tail_len: u64,
    // A standalone footer has offsets into a separate file for the data segments.
    data_file: bool,
}

impl FooterDeserializer {
    pub(super) fn new(initial_read: ByteBuffer, session: VortexSession) -> Self {
        Self {
            buffer: initial_read,
            session,
            dtype: None,
            resolver: CipherResolver::new(None),
            file_size: None,
            postscript: None,
            postscript_tail_len: 0,
            data_file: false,
        }
    }

    /// All segment offsets are relative to the same physical file.
    pub(crate) fn with_data_file(mut self) -> Self {
        self.data_file = true;
        self
    }

    /// Decrypt the footer of an encrypted file.
    pub fn with_decryption(self, decryption: FileDecryption) -> Self {
        self.with_some_decryption(Some(decryption))
    }

    /// Provide or clear the [`FileDecryption`] of the footer.
    pub fn with_some_decryption(self, decryption: Option<FileDecryption>) -> Self {
        self.with_resolver(CipherResolver::new(decryption))
    }

    /// Resolve the file's encryption key through `resolver` so it is retrieved at most once per
    /// opened file and reused for data segments.
    pub(crate) fn with_resolver(mut self, resolver: Arc<CipherResolver>) -> Self {
        self.resolver = resolver;
        self
    }

    /// Retrieve the footer encryption key when requested by [`DeserializeStep::NeedKeys`].
    ///
    /// Any retrieval error is cached and reported by the next call to
    /// [`deserialize`](Self::deserialize).
    pub async fn resolve_keys(&mut self) {
        if let Some(postscript) = &self.postscript {
            // All protected segments use the same key. Failures are cached by the resolver.
            drop(self.resolver.cipher(&postscript.footer.encryption).await);
        }
    }

    /// Provide the file dtype externally.
    ///
    /// This is required for files written with [`VortexWriteOptions::exclude_dtype`](crate::VortexWriteOptions::exclude_dtype).
    pub fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = Some(dtype);
        self
    }

    /// Provide or clear the externally known file dtype.
    pub fn with_some_dtype(mut self, dtype: Option<DType>) -> Self {
        self.dtype = dtype;
        self
    }

    /// Provide the size of the file containing this serialized footer.
    ///
    /// For a footer read from the end of a Vortex file, this is the file size. For a standalone
    /// blob created by [`crate::footer::FooterSerializer`] with its default offset, this is the
    /// size of that blob, not the size of the data file described by the footer.
    pub fn with_size(mut self, file_size: u64) -> Self {
        self.file_size = Some(file_size);
        self
    }

    /// Provide or clear the size of the file containing this serialized footer.
    pub fn with_some_size(mut self, file_size: Option<u64>) -> Self {
        self.file_size = file_size;
        self
    }

    /// Prefix more data to the existing buffer when requested by the deserializer.
    pub fn prefix_data(&mut self, more_data: ByteBuffer) {
        let mut buffer = ByteBufferMut::with_capacity(self.buffer.len() + more_data.len());
        buffer.extend_from_slice(&more_data);
        buffer.extend_from_slice(&self.buffer);
        self.buffer = buffer.freeze();
    }

    /// Advance footer deserialization.
    ///
    /// Returns the next missing input requirement or the finished [`Footer`].
    pub fn deserialize(&mut self) -> VortexResult<DeserializeStep> {
        let postscript = if let Some(postscript) = &self.postscript {
            postscript
        } else {
            let (postscript, tail_len) = self.parse_postscript(&self.buffer)?;
            self.postscript_tail_len = tail_len;
            self.postscript = Some(postscript);
            self.postscript
                .as_ref()
                .vortex_expect("Just set postscript")
        };

        // Reject incompatible options before requesting any more bytes or resolving keys.
        // The postscript can tell us whether a prefix is required, but only GCM can verify it.
        let spec = &postscript.footer.encryption;
        let encrypted = spec.is_encrypted();
        let decryption = self.resolver.decryption();
        if encrypted {
            SegmentCipher::validate_decryption(spec, decryption)?;
        } else if let Some(options) = decryption {
            options.check_plaintext_file()?;
        }

        // If we haven't been provided a DType, we must read one from the file.
        let dtype_segment = self
            .dtype
            .is_none()
            .then(|| {
                postscript.dtype.as_ref().ok_or_else(|| {
                    vortex_err!(
                        "Vortex file doesn't embed a DType and none provided to VortexOpenOptions"
                    )
                })
            })
            .transpose()?;

        // The initial offset is the file size minus the size of our initial read.
        let Some(file_size) = self.file_size else {
            return Ok(DeserializeStep::NeedFileSize);
        };
        let initial_offset = file_size
            .checked_sub(self.buffer.len() as u64)
            .ok_or_else(|| {
                vortex_err!(
                    "Footer buffer length {} exceeds declared file size {file_size}",
                    self.buffer.len()
                )
            })?;

        let postscript_start = file_size
            .checked_sub(self.postscript_tail_len)
            .ok_or_else(|| vortex_err!("Postscript is larger than the file"))?;
        let footer_start = self.validate_postscript(postscript, postscript_start)?;
        // Skip the (potentially large) dtype read when one is supplied externally.
        let read_more_offset = if dtype_segment.is_some() {
            footer_start
        } else {
            let mut start = postscript.layout.offset.min(postscript.footer.offset);
            if let Some(stats) = &postscript.statistics {
                start = start.min(stats.offset);
            }
            start
        };

        // Read more bytes if necessary.
        if read_more_offset < initial_offset {
            tracing::trace!(
                "Initial read from {initial_offset} did not cover all footer segments, reading from {read_more_offset}"
            );
            return Ok(DeserializeStep::NeedMoreData {
                offset: read_more_offset,
                len: usize::try_from(initial_offset - read_more_offset)?,
            });
        }

        let cipher = if encrypted {
            let Some(resolved) = self.resolver.resolved(spec) else {
                return Ok(DeserializeStep::NeedKeys);
            };
            Some(resolved?.ok_or_else(|| {
                vortex_err!("Encrypted footer segment has a plaintext encryption spec")
            })?)
        } else {
            None
        };

        // Now we read our initial segments.
        let segments = InitialSegments {
            initial_offset,
            initial_read: &self.buffer,
            cipher: cipher.as_deref(),
        };
        let binding = postscript.binding();
        let footer_bytes = segments.read(&postscript.footer, SegmentRole::Footer(&binding))?;
        let layout_bytes = segments.read(&postscript.layout, SegmentRole::Layout)?;
        let dtype = dtype_segment
            .map(|segment| {
                let bytes = segments.read(segment, SegmentRole::DType)?;
                DType::from_flatbuffer(bytes.into_flatbuffer(), &self.session)
            })
            .transpose()?
            .unwrap_or_else(|| self.dtype.clone().vortex_expect("DType was provided"));
        // File statistics are optional, so ones that can't be parsed are dropped rather than
        // failing the open. Ones that fail to decrypt were tampered with, which fails the open.
        let file_stats = match &postscript.statistics {
            None => None,
            Some(segment) => {
                let bytes = match segments.read(segment, SegmentRole::Statistics) {
                    Ok(bytes) => Some(bytes),
                    Err(error) if segment.encryption.is_encrypted() => return Err(error),
                    Err(error) => {
                        tracing::warn!(%error, "ignoring unreadable file statistics");
                        None
                    }
                };
                bytes.and_then(|bytes| {
                    root::<vortex_flatbuffers::footer::FileStatistics>(&bytes)
                        .map_err(VortexError::from)
                        .and_then(|fb| FileStatistics::from_flatbuffer(&fb, &dtype, &self.session))
                        .inspect_err(
                            |error| tracing::warn!(%error, "ignoring unreadable file statistics"),
                        )
                        .ok()
                })
            }
        };

        let footer = Footer::from_flatbuffer(
            &footer_bytes,
            layout_bytes.into_flatbuffer(),
            dtype,
            file_stats,
            &self.session,
        )?;
        if footer.encryption_specs().first() != encrypted.then_some(&postscript.footer.encryption) {
            vortex_bail!("Footer key does not match the postscript encryption spec");
        }
        if footer.layout().is::<Encrypted>() != encrypted {
            vortex_bail!(
                "Encrypted files must have an encrypted root layout and a protected footer"
            );
        }
        if self.data_file {
            footer.validate_file_size(footer_start)?;
            if footer
                .segment_map()
                .first()
                .is_some_and(|s| s.offset < MAGIC_BYTES.len() as u64)
            {
                vortex_bail!("Data segment overlaps the file magic");
            }
        }
        Ok(DeserializeStep::Done(footer))
    }

    // The postscript is not authenticated. Verify the protection of every entry and bound the
    // ranges before fetching keys or expanding the tail read.
    fn validate_postscript(&self, ps: &Postscript, postscript_start: u64) -> VortexResult<u64> {
        let spec = &ps.footer.encryption;
        let check = |segment: &PostscriptSegment| -> VortexResult<(u64, u64)> {
            if &segment.encryption != spec {
                vortex_bail!("Postscript segment is not protected by the footer key");
            }
            if spec.is_encrypted() && (segment.length as usize) < NONCE_TAG_LEN {
                vortex_bail!("Encrypted footer segment too short for nonce and tag");
            }
            let end = segment
                .offset
                .checked_add(u64::from(segment.length))
                .ok_or_else(|| vortex_err!("Postscript segment out of bounds"))?;
            Ok((segment.offset, end))
        };

        let min_offset = if self.data_file {
            MAGIC_BYTES.len() as u64
        } else {
            0
        };
        let mut tail = ps
            .dtype
            .iter()
            .chain(&ps.statistics)
            .chain([&ps.layout, &ps.footer])
            .map(check)
            .collect::<VortexResult<Vec<_>>>()?;
        tail.sort_unstable();
        let footer_start = tail[0].0;
        let mut previous_end = min_offset;
        for (offset, end) in tail {
            if offset < previous_end || end > postscript_start {
                vortex_bail!("Postscript segment out of bounds or overlapping");
            }
            previous_end = end;
        }
        Ok(footer_start)
    }

    /// The current buffer being used for deserialization.
    pub fn buffer(&self) -> &ByteBuffer {
        &self.buffer
    }

    /// Parse the postscript from the initial read.
    fn parse_postscript(&self, initial_read: &[u8]) -> VortexResult<(Postscript, u64)> {
        if initial_read.len() < EOF_SIZE {
            vortex_bail!(
                "Initial read must be at least EOF_SIZE ({}) bytes",
                EOF_SIZE
            );
        }
        let eof_loc = initial_read.len() - EOF_SIZE;
        let magic_bytes_loc = eof_loc + 4;

        let magic_number = &initial_read[magic_bytes_loc..];
        if magic_number != MAGIC_BYTES {
            vortex_bail!("Malformed file, invalid magic bytes, got {magic_number:?}")
        }

        let version = u16::from_le_bytes(
            initial_read[eof_loc..eof_loc + 2]
                .try_into()
                .map_err(|e| vortex_err!("Version was not a u16 {e}"))?,
        );
        if version != VERSION {
            vortex_bail!("Malformed file, unsupported version {version}")
        }

        let ps_size = u16::from_le_bytes(
            initial_read[eof_loc + 2..magic_bytes_loc]
                .try_into()
                .map_err(|e| vortex_err!("Postscript size was not a u16 {e}"))?,
        ) as usize;

        if ps_size > usize::from(MAX_POSTSCRIPT_SIZE) {
            vortex_bail!("Postscript exceeds maximum size");
        }
        if initial_read.len() < ps_size + EOF_SIZE {
            vortex_bail!(
                "Initial read must be at least {} bytes to include the Postscript",
                ps_size + EOF_SIZE
            );
        }

        let postscript =
            Postscript::read_flatbuffer_bytes(&initial_read[eof_loc - ps_size..eof_loc])?;
        Ok((postscript, (ps_size + EOF_SIZE) as u64))
    }
}

/// The footer segments covered by the deserializer's buffer.
struct InitialSegments<'a> {
    initial_offset: u64,
    initial_read: &'a [u8],
    cipher: Option<&'a SegmentCipher>,
}

impl<'a> InitialSegments<'a> {
    /// Slice a segment out of the buffer, decrypting it if necessary.
    fn read(
        &self,
        segment: &PostscriptSegment,
        role: SegmentRole<'_>,
    ) -> VortexResult<SegmentBytes<'a>> {
        let bytes = checked_segment_slice(self.initial_read, self.initial_offset, segment)?;
        let Some(cipher) = self.cipher else {
            return Ok(SegmentBytes::Borrowed(bytes));
        };
        let plaintext = cipher.decrypt(
            role,
            ByteBuffer::copy_from_aligned(bytes, segment.alignment),
            segment.alignment,
        )?;
        Ok(SegmentBytes::Decrypted(plaintext))
    }
}

/// A footer segment, borrowed from the read buffer, or decrypted into a buffer of its own.
enum SegmentBytes<'a> {
    Borrowed(&'a [u8]),
    Decrypted(ByteBuffer),
}

impl SegmentBytes<'_> {
    /// The segment as a flatbuffer, copied only if it is borrowed or misaligned.
    fn into_flatbuffer(self) -> FlatBuffer {
        match self {
            SegmentBytes::Borrowed(bytes) => FlatBuffer::copy_from(bytes),
            SegmentBytes::Decrypted(buffer) => FlatBuffer::align_from(buffer),
        }
    }
}

impl Deref for SegmentBytes<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            SegmentBytes::Borrowed(bytes) => bytes,
            SegmentBytes::Decrypted(buffer) => buffer.as_slice(),
        }
    }
}

fn checked_segment_slice<'a>(
    read: &'a [u8],
    read_offset: u64,
    segment: &PostscriptSegment,
) -> VortexResult<&'a [u8]> {
    let offset = usize::try_from(segment.offset.checked_sub(read_offset).ok_or_else(|| {
        vortex_err!(
            "Segment offset {} is smaller than file read offset {read_offset}",
            segment.offset
        )
    })?)?;
    offset
        .checked_add(segment.length as usize)
        .and_then(|end| read.get(offset..end))
        .ok_or_else(|| {
            vortex_err!(
                "Segment length {} (at offset {}) out of bounds of slice of length {}",
                segment.length,
                offset,
                read.len()
            )
        })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::expr::stats::Precision;
    use vortex_array::expr::stats::Stat;
    use vortex_array::scalar::Scalar;
    use vortex_array::stats::StatsSet;
    use vortex_buffer::Alignment;
    use vortex_flatbuffers::WriteFlatBufferExt;
    use vortex_layout::IntoLayout;
    use vortex_layout::layouts::flat::FlatLayout;
    use vortex_layout::segments::SegmentId;
    use vortex_layout::session::LayoutSession;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::*;
    use crate::encryption::EncryptionAlgorithm;
    use crate::encryption::EncryptionKey;
    use crate::encryption::EncryptionSpec;
    use crate::encryption::KeyConfig;
    use crate::footer::SegmentSpec;

    fn segment(offset: u64, length: u32) -> PostscriptSegment {
        PostscriptSegment {
            offset,
            length,
            alignment: FlatBuffer::alignment(),
            encryption: EncryptionSpec::plaintext(),
        }
    }

    fn encrypted_tail() -> VortexResult<Vec<u8>> {
        let cipher = KeyConfig::new(EncryptionKey::from([7; 32]), b"key".as_slice())
            .file_cipher(EncryptionAlgorithm::AesGcm, None)?;
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let layout = FlatLayout::new(1, dtype.clone(), SegmentId::from(0), ReadContext::new([]))
            .into_layout();
        let data = SegmentSpec {
            offset: 4,
            length: 32,
            alignment: Alignment::none(),
        };
        let stats = FileStatistics::new_with_dtype(
            Arc::from([StatsSet::from_iter([(
                Stat::Min,
                Precision::Exact(Scalar::from(1i32).into_value().unwrap()),
            )])]),
            &dtype,
        );
        let footer = Footer::new(
            Encrypted::wrap(layout),
            Arc::from([data]),
            Some(stats),
            ReadContext::new([]),
        )
        .with_encryption_spec(cipher.spec().clone())?;
        let buffers = footer
            .into_serializer()
            .with_offset(36)
            .with_cipher(cipher)
            .serialize()?;
        let mut bytes = Vec::from(MAGIC_BYTES);
        // A placeholder for a sealed four-byte segment. Opening the footer never reads it.
        bytes.resize(36, 0);
        for buffer in buffers {
            bytes.extend_from_slice(&buffer);
        }
        Ok(bytes)
    }

    fn encrypted_reader(bytes: Vec<u8>) -> FooterDeserializer {
        let file_size = bytes.len() as u64;
        let session = vortex_array::array_session().with::<LayoutSession>();
        crate::register_default_encodings(&session);
        Footer::deserializer(bytes.into(), session)
            .with_size(file_size)
            .with_data_file()
            .with_decryption(FileDecryption::new(Arc::new(EncryptionKey::from([7; 32]))))
    }

    #[tokio::test]
    async fn protected_footer_roundtrip_with_external_dtype() -> VortexResult<()> {
        let bytes = encrypted_tail()?;
        let mut reader = encrypted_reader(bytes.clone());
        assert!(matches!(reader.deserialize()?, DeserializeStep::NeedKeys));
        reader.resolve_keys().await;
        let DeserializeStep::Done(footer) = reader.deserialize()? else {
            vortex_bail!("Expected a complete footer");
        };
        assert_eq!(footer.row_count(), 1);
        assert!(footer.statistics().is_some());
        assert!(footer.clone().into_serializer().serialize().is_err());

        // Supplying an external DType skips reading the embedded DType segment.
        let (ps, _) = encrypted_reader(bytes.clone()).parse_postscript(&bytes)?;
        let tail_without_dtype = bytes[usize::try_from(ps.layout.offset)?..].to_vec();
        let session = vortex_array::array_session().with::<LayoutSession>();
        crate::register_default_encodings(&session);
        let mut reader = Footer::deserializer(tail_without_dtype.into(), session)
            .with_size(bytes.len() as u64)
            .with_data_file()
            .with_dtype(DType::Primitive(PType::I32, Nullability::NonNullable))
            .with_decryption(FileDecryption::new(Arc::new(EncryptionKey::from([7; 32]))));
        assert!(matches!(reader.deserialize()?, DeserializeStep::NeedKeys));
        reader.resolve_keys().await;
        let DeserializeStep::Done(with_external) = reader.deserialize()? else {
            vortex_bail!("Expected a complete footer with external DType");
        };
        assert_eq!(with_external.row_count(), 1);
        assert_eq!(with_external.dtype(), footer.dtype());
        Ok(())
    }

    #[tokio::test]
    async fn removed_statistics_is_bound_to_footer() -> VortexResult<()> {
        let mut bytes = encrypted_tail()?;
        let (mut ps, tail_len) = encrypted_reader(bytes.clone()).parse_postscript(&bytes)?;
        assert!(ps.statistics.take().is_some());
        bytes.truncate(bytes.len() - usize::try_from(tail_len)?);
        bytes.extend_from_slice(&eof_buffer(&ps)?);
        let mut reader = encrypted_reader(bytes);
        assert!(matches!(reader.deserialize()?, DeserializeStep::NeedKeys));
        reader.resolve_keys().await;
        assert!(
            reader
                .deserialize()
                .unwrap_err()
                .to_string()
                .contains("decrypt Footer")
        );
        Ok(())
    }

    #[test]
    fn rejects_malformed_tail_before_key_lookup_or_more_io() -> VortexResult<()> {
        let bytes = encrypted_tail()?;
        let reader = encrypted_reader(bytes.clone());
        let (mut ps, tail_len) = reader.parse_postscript(&bytes)?;
        let file_size = bytes.len() as u64 - tail_len;
        let check_error = |ps: &Postscript, expected: &str| -> VortexResult<()> {
            let buf = eof_buffer(ps)?;
            let mut reader = encrypted_reader(buf.to_vec()).with_size(file_size + buf.len() as u64);
            let err = reader.deserialize().unwrap_err();
            assert!(err.to_string().contains(expected), "{err}");
            Ok(())
        };
        ps.layout.encryption = EncryptionSpec::plaintext();
        check_error(&ps, "not protected")?;
        ps.layout.encryption = ps.footer.encryption.clone();
        ps.dtype.as_mut().unwrap().offset = ps.layout.offset;
        check_error(&ps, "overlapping")?;
        ps.footer.encryption = EncryptionSpec::plaintext();
        check_error(&ps, "not encrypted")?;
        Ok(())
    }

    #[test]
    fn mixed_mode_skips_unneeded_plaintext_dtype() -> VortexResult<()> {
        let layout_start = 1024;
        let ps = Postscript {
            dtype: Some(segment(4, 1020)),
            layout: segment(layout_start, 8),
            statistics: None,
            footer: segment(layout_start + 8, 8),
        };
        let buf = eof_buffer(&ps)?;
        let file_size = layout_start + 16 + buf.len() as u64;
        let decryption = FileDecryption::new(Arc::new(EncryptionKey::from([7; 32])))
            .with_plaintext_files_allowed();
        let mut reader = FooterDeserializer::new(buf, VortexSession::empty())
            .with_size(file_size)
            .with_data_file()
            .with_decryption(decryption)
            .with_dtype(DType::Primitive(PType::I32, Nullability::NonNullable));
        assert!(matches!(
            reader.deserialize()?,
            DeserializeStep::NeedMoreData { offset, len: 16 } if offset == layout_start
        ));
        Ok(())
    }

    #[test]
    fn in_bounds_segment_slice() -> VortexResult<()> {
        let read: Vec<u8> = (0u8..10).collect();
        let sliced = checked_segment_slice(&read, 100, &segment(104, 4))?;
        assert_eq!(sliced, &read[4..8]);
        Ok(())
    }

    #[rstest]
    #[case::offset_before_read_start(100, 99, 4, "smaller than file read offset")]
    #[case::end_past_buffer(100, 105, 6, "out of bounds")]
    #[case::offset_past_buffer(100, 120, 1, "out of bounds")]
    #[case::end_overflows_usize(0, usize::MAX as u64, u32::MAX, "out of bounds")]
    fn out_of_bounds_segment_slice(
        #[case] read_offset: u64,
        #[case] segment_offset: u64,
        #[case] segment_length: u32,
        #[case] expected: &str,
    ) {
        let read = [0u8; 10];
        let err =
            checked_segment_slice(&read, read_offset, &segment(segment_offset, segment_length))
                .unwrap_err();
        assert!(err.to_string().contains(expected), "{err}");
    }

    fn eof_buffer(postscript: &Postscript) -> VortexResult<ByteBuffer> {
        let postscript_bytes = postscript.write_flatbuffer_bytes()?;
        let mut buffer = ByteBufferMut::with_capacity(postscript_bytes.len() + EOF_SIZE);
        buffer.extend_from_slice(&postscript_bytes);
        buffer.extend_from_slice(&VERSION.to_le_bytes());
        buffer.extend_from_slice(&u16::try_from(postscript_bytes.len())?.to_le_bytes());
        buffer.extend_from_slice(&MAGIC_BYTES);
        Ok(buffer.freeze())
    }

    #[rstest]
    #[case::length_past_eof(None, Some(u32::MAX))]
    #[case::offset_overflow(Some(u64::MAX), Some(u32::MAX))]
    #[tokio::test]
    async fn deserialize_rejects_out_of_bounds_footer_segment(
        #[case] bad_offset: Option<u64>,
        #[case] bad_length: Option<u32>,
    ) -> VortexResult<()> {
        let valid_bytes = encrypted_tail()?;
        let mut control = encrypted_reader(valid_bytes.clone());
        assert!(matches!(control.deserialize()?, DeserializeStep::NeedKeys));
        control.resolve_keys().await;
        assert!(matches!(control.deserialize()?, DeserializeStep::Done(_)));

        // Corrupt only the `footer` segment on an otherwise valid tail so `dtype`, `layout`, and
        // `statistics` remain completely in bounds.
        let (mut ps, tail_len) =
            encrypted_reader(valid_bytes.clone()).parse_postscript(&valid_bytes)?;
        if let Some(offset) = bad_offset {
            ps.footer.offset = offset;
        }
        if let Some(length) = bad_length {
            ps.footer.length = length;
        }
        let mut malformed = valid_bytes;
        malformed.truncate(malformed.len() - usize::try_from(tail_len)?);
        malformed.extend_from_slice(&eof_buffer(&ps)?);

        let err = encrypted_reader(malformed).deserialize().unwrap_err();
        assert!(err.to_string().contains("out of bounds"), "{err}");
        Ok(())
    }

    #[test]
    fn deserialize_rejects_buffer_larger_than_declared_size() -> VortexResult<()> {
        let postscript = Postscript {
            dtype: None,
            layout: segment(0, 1),
            statistics: None,
            footer: segment(1, 1),
        };
        let buffer = eof_buffer(&postscript)?;
        let declared_size = buffer.len() as u64 - 1;

        let mut deserializer = FooterDeserializer::new(buffer, VortexSession::empty())
            .with_dtype(DType::Primitive(PType::I32, Nullability::NonNullable))
            .with_size(declared_size);
        let err = deserializer.deserialize().unwrap_err();
        assert!(err.to_string().contains("exceeds declared"), "{err}");
        Ok(())
    }
}

#[derive(Debug)]
/// Result of one [`FooterDeserializer::deserialize`] step.
pub enum DeserializeStep {
    /// Additional data needed to continue deserialization.
    NeedMoreData {
        /// Absolute file offset to read from.
        offset: u64,
        /// Number of bytes to read and prefix into the deserializer.
        len: usize,
    },
    /// The total file size is required before offsets can be resolved.
    NeedFileSize,
    /// The footer encryption key must be retrieved with [`FooterDeserializer::resolve_keys`].
    NeedKeys,
    /// Footer deserialization is complete.
    Done(Footer),
}
