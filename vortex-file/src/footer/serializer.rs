// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_flatbuffers::FlatBuffer;
use vortex_flatbuffers::FlatBufferRoot;
use vortex_flatbuffers::WriteFlatBuffer;
use vortex_flatbuffers::WriteFlatBufferExt;
use vortex_layout::LayoutContext;
use vortex_session::registry::ReadContext;

use crate::EOF_SIZE;
use crate::Footer;
use crate::MAGIC_BYTES;
use crate::MAX_POSTSCRIPT_SIZE;
use crate::VERSION;
use crate::encryption::EncryptionSpec;
use crate::encryption::FileEncryption;
use crate::encryption::SegmentCipher;
use crate::encryption::SegmentRole;
use crate::footer::file_layout::FooterFlatBufferWriter;
use crate::footer::postscript::Postscript;
use crate::footer::postscript::PostscriptSegment;
use crate::footer::postscript::postscript_binding;

fn check_postscript_size(len: usize) -> VortexResult<()> {
    if len > usize::from(MAX_POSTSCRIPT_SIZE) {
        vortex_bail!("Postscript is too large; max postscript size is {MAX_POSTSCRIPT_SIZE}");
    }
    Ok(())
}

/// Measure the same FlatBuffer as the writer, without sealing any data. Offsets and
/// lengths of encrypted segments always use non-default, fixed-width fields.
pub(crate) fn validate_encrypted_postscript(
    spec: &EncryptionSpec,
    has_dtype: bool,
    has_statistics: bool,
) -> VortexResult<()> {
    let flatbuffer = || PostscriptSegment {
        offset: 1,
        length: 1,
        alignment: FlatBuffer::alignment(),
        encryption: spec.clone(),
    };
    let postscript = Postscript {
        dtype: has_dtype.then(flatbuffer),
        layout: flatbuffer(),
        statistics: has_statistics.then(flatbuffer),
        footer: flatbuffer(),
    };
    check_postscript_size(postscript.write_flatbuffer_bytes()?.len())
}

/// Serializes a [`Footer`] into footer buffers and the trailing postscript/EOF marker.
pub struct FooterSerializer {
    footer: Footer,
    exclude_dtype: bool,
    offset: u64,
    cipher: Option<SegmentCipher>,
}

impl FooterSerializer {
    pub(super) fn new(footer: Footer) -> Self {
        Self {
            footer,
            exclude_dtype: false,
            offset: 0,
            cipher: None,
        }
    }

    /// Update the offset used to generate absolute segment locations.
    ///
    /// This represents the byte position that the first buffer emitted by this serializer will be
    /// written to.
    pub fn with_offset(mut self, offset: u64) -> Self {
        self.offset = offset;
        self
    }

    /// Exclude the DType from the serialized footer.
    /// If excluded, the reader must be provided the DType from an external source.
    pub fn exclude_dtype(mut self) -> Self {
        self.exclude_dtype = true;
        self
    }

    /// Whether to exclude the DType from the serialized footer.
    /// If excluded, the reader must be provided the DType from an external source.
    pub fn with_exclude_dtype(mut self, exclude_dtype: bool) -> Self {
        self.exclude_dtype = exclude_dtype;
        self
    }

    /// Re-serialize the protected footer of an encrypted file with the footer key of
    /// `encryption`.
    ///
    /// This is required to serialize the footer of a file with encrypted segments, so that a
    /// standalone footer does not leak the file's metadata in plaintext.
    ///
    /// Callers must supply the original file's key bytes and exact `aad_prefix` (if bound):
    /// because [`Footer`] does not retain raw key or external prefix bytes, matching
    /// `key_metadata` and prefix presence cannot verify credential equality.
    pub fn with_encryption(self, encryption: &FileEncryption) -> VortexResult<Self> {
        encryption.validate()?;
        // Readers require the footer segments to be protected by the footer's own footer key
        // spec, so reuse it when the footer describes an encrypted file.
        let footer_cipher = match self.footer.encryption_specs().first() {
            Some(spec) if spec.key_metadata() == encryption.footer_key().key_metadata() => {
                encryption.cipher_for_spec(spec)?
            }
            Some(_) => vortex_bail!(
                "The footer key of the FileEncryption does not match the footer's footer key"
            ),
            None => vortex_bail!("Cannot encrypt only the footer of a plaintext file"),
        };
        Ok(self.with_cipher(footer_cipher))
    }

    /// Encrypt the footer segments with `cipher`.
    pub(crate) fn with_cipher(mut self, cipher: SegmentCipher) -> Self {
        self.cipher = Some(cipher);
        self
    }

    /// Serialize the footer into a byte buffer that can later be deserialized as a [`Footer`].
    /// This can be helpful for storing some footer data out-of-band to accelerate opening a file.
    pub fn serialize(self) -> VortexResult<Vec<ByteBuffer>> {
        if self.footer.encryption_specs().first() != self.cipher.as_ref().map(SegmentCipher::spec) {
            vortex_bail!(
                "Use FooterSerializer::with_encryption with the original file's matching encryption spec"
            );
        }

        let mut buffers = vec![];
        let mut offset = self.offset;
        let cipher = self.cipher.as_ref();
        let protect = |role| match cipher {
            None => Protection::None,
            Some(cipher) => Protection::Encrypt(cipher, role),
        };
        let footer = &self.footer;

        let dtype_segment = if self.exclude_dtype {
            None
        } else {
            let (buffer, dtype_segment) =
                write_flatbuffer(&mut offset, footer.dtype(), protect(SegmentRole::DType))?;
            buffers.push(buffer);
            Some(dtype_segment)
        };

        // TODO(ngates): we should separate the read/write side of Context since the write side
        //  doesn't need to look anything up in the registry.
        let layout_ctx = LayoutContext::default();

        let (buffer, layout_segment) = write_flatbuffer(
            &mut offset,
            &footer.layout().flatbuffer_writer(&layout_ctx),
            protect(SegmentRole::Layout),
        )?;
        buffers.push(buffer);

        let statistics_segment = match footer.statistics() {
            None => None,
            Some(stats) if stats.stats_sets().is_empty() => None,
            Some(stats) => {
                let (buffer, stats_segment) =
                    write_flatbuffer(&mut offset, stats, protect(SegmentRole::Statistics))?;
                buffers.push(buffer);
                Some(stats_segment)
            }
        };

        // The footer authenticates the postscript entries it cannot otherwise protect.
        let binding = postscript_binding(dtype_segment.is_some(), statistics_segment.is_some());
        let (buffer, footer_segment) = write_flatbuffer(
            &mut offset,
            &FooterFlatBufferWriter {
                ctx: footer.array_read_ctx.clone(),
                layout_ctx: ReadContext::new(layout_ctx.to_ids()),
                segment_specs: Arc::clone(&footer.segments),
                encryption_specs: Arc::clone(footer.encryption_specs()),
            },
            protect(SegmentRole::Footer(&binding)),
        )?;
        buffers.push(buffer);

        // Assemble the postscript, and write it manually to avoid any framing.
        let postscript = Postscript {
            dtype: dtype_segment,
            layout: layout_segment,
            statistics: statistics_segment,
            footer: footer_segment,
        };
        let postscript_buffer = postscript.write_flatbuffer_bytes()?;
        check_postscript_size(postscript_buffer.len())?;

        let postscript_len = u16::try_from(postscript_buffer.len())
            .vortex_expect("Postscript already verified to fit into u16");
        buffers.push(postscript_buffer.into_inner());

        // And finally, the EOF 8-byte footer.
        let mut eof = [0u8; EOF_SIZE];
        eof[..2].copy_from_slice(&VERSION.to_le_bytes());
        eof[2..4].copy_from_slice(&postscript_len.to_le_bytes());
        eof[4..].copy_from_slice(&MAGIC_BYTES);
        buffers.push(ByteBuffer::copy_from(eof));

        Ok(buffers)
    }
}

/// How a footer segment is protected.
#[derive(Clone, Copy)]
enum Protection<'a> {
    None,
    Encrypt(&'a SegmentCipher, SegmentRole<'a>),
}

fn write_flatbuffer<F: FlatBufferRoot + WriteFlatBuffer>(
    offset: &mut u64,
    flatbuffer: &F,
    protection: Protection<'_>,
) -> VortexResult<(ByteBuffer, PostscriptSegment)> {
    let alignment = FlatBuffer::alignment();
    let mut buffer = flatbuffer.write_flatbuffer_bytes()?.into_inner();
    let mut spec = EncryptionSpec::plaintext();
    if let Protection::Encrypt(cipher, role) = protection {
        buffer = cipher.encrypt(role, &[buffer], alignment)?;
        spec = cipher.spec().clone();
    }
    let length = u32::try_from(buffer.len())
        .map_err(|_| vortex_err!("flatbuffer length exceeds maximum u32"))?;

    let segment = PostscriptSegment {
        offset: *offset,
        length,
        alignment,
        encryption: spec,
    };

    *offset = offset
        .checked_add(u64::from(length))
        .ok_or_else(|| vortex_err!("Footer segment end offset overflow"))?;

    Ok((buffer, segment))
}
