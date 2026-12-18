// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Vortex file footer metadata.
//!
//! A footer contains the root layout, file-level statistics, the segment map, and the read contexts
//! needed to resolve array/layout encoding ids during deserialization.
//!
//! The byte-level footer and postscript layout is part of the file-format spec; this module exposes
//! the structured Rust representation and serializer/deserializer state machine.
mod file_layout;
mod file_statistics;
pub(crate) mod postscript;
mod segment;

use std::sync::Arc;

mod serializer;
pub use serializer::*;
mod deserializer;
pub use deserializer::*;
pub use file_statistics::FileStatistics;
use flatbuffers::root;
use itertools::Itertools;
pub use segment::*;
use vortex_array::ArrayId;
use vortex_array::dtype::DType;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_flatbuffers::FlatBuffer;
use vortex_flatbuffers::footer as fb;
use vortex_flatbuffers::layout as fbl;
use vortex_layout::LayoutEncodingId;
use vortex_layout::LayoutRef;
use vortex_layout::layout_from_flatbuffer_with_validation;
use vortex_layout::session::LayoutSessionExt;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use crate::encryption::EncryptedLayoutEncoding;
use crate::encryption::EncryptionSpec;
use crate::encryption::NONCE_TAG_LEN;

/// Captures the layout information of a Vortex file.
#[derive(Debug, Clone)]
pub struct Footer {
    root_layout: LayoutRef,
    segments: Arc<[SegmentSpec]>,
    statistics: Option<FileStatistics>,
    // The largest end offset of any segment in `segments`, or `None` if one overflows `u64`.
    // Precomputed so validating a cached footer against a file size does not walk every segment.
    segments_end: Option<u64>,
    // The specs of the keys that encrypt data segments, the footer key's first. Empty if the file is
    // not encrypted.
    encryption_specs: Arc<[EncryptionSpec]>,
    // The specific arrays used within the file, in the order they were registered.
    array_read_ctx: ReadContext,
    // The approximate size of the footer in bytes, used for caching and memory management.
    approx_byte_size: Option<usize>,
}

impl Footer {
    pub(crate) fn new(
        root_layout: LayoutRef,
        segments: Arc<[SegmentSpec]>,
        statistics: Option<FileStatistics>,
        array_read_ctx: ReadContext,
    ) -> Self {
        let segments_end = segments_end(&segments);
        Self {
            root_layout,
            segments,
            statistics,
            segments_end,
            encryption_specs: Arc::from([]),
            array_read_ctx,
            approx_byte_size: None,
        }
    }

    /// Set the single encryption spec protecting data segments and the footer.
    pub(crate) fn with_encryption_spec(mut self, spec: EncryptionSpec) -> VortexResult<Self> {
        if !spec.is_encrypted() {
            vortex_bail!("Every encryption spec of the footer must encrypt");
        }
        if self
            .segments
            .iter()
            .any(|segment| (segment.length as usize) < NONCE_TAG_LEN)
        {
            vortex_bail!("Encrypted data segment too short for nonce and tag");
        }
        self.encryption_specs = Arc::from([spec]);
        Ok(self)
    }

    pub(crate) fn with_approx_byte_size(mut self, approx_byte_size: usize) -> Self {
        self.approx_byte_size = Some(approx_byte_size);
        self
    }

    /// Read the [`Footer`] from a flatbuffer.
    pub(crate) fn from_flatbuffer(
        footer_bytes: &[u8],
        layout_bytes: FlatBuffer,
        dtype: DType,
        statistics: Option<FileStatistics>,
        session: &VortexSession,
    ) -> VortexResult<Self> {
        let approx_byte_size = footer_bytes.len() + layout_bytes.len();
        let fb_footer = root::<fb::Footer>(footer_bytes)?;

        // Create a LayoutContext from the registry.
        let layout_specs = fb_footer.layout_specs();
        let layout_ids: Arc<[_]> = layout_specs
            .iter()
            .flat_map(|e| e.iter())
            .map(|encoding| LayoutEncodingId::new(encoding.id()))
            .collect();
        let layout_read_ctx = ReadContext::new(layout_ids);

        // Create an ArrayContext from the registry.
        let array_specs = fb_footer.array_specs();
        let array_ids: Arc<[_]> = array_specs
            .iter()
            .flat_map(|e| e.iter())
            .map(|encoding| ArrayId::new(encoding.id()))
            .collect();
        let array_read_ctx = ReadContext::new(array_ids);

        let encryption_specs: Arc<[EncryptionSpec]> = match fb_footer.encryption_specs() {
            None => Arc::from([]),
            Some(specs) if specs.is_empty() => Arc::from([]),
            Some(specs) if specs.len() == 1 => {
                let spec = EncryptionSpec::read_flatbuffer(&specs.get(0))?;
                if !spec.is_encrypted() {
                    vortex_bail!("Every encryption spec of the footer must encrypt");
                }
                Arc::from([spec])
            }
            Some(_) => vortex_bail!("Only single-key Vortex files are supported"),
        };
        let encrypted = !encryption_specs.is_empty();

        let segment_specs = fb_footer
            .segment_specs()
            .ok_or_else(|| vortex_err!("FileLayout missing segment specs"))?;
        let root_layout = layout_from_flatbuffer_with_validation(
            layout_bytes,
            &dtype,
            &layout_read_ctx,
            &array_read_ctx,
            session.layouts().registry(),
            session.allows_unknown(),
            |root| {
                if encrypted {
                    validate_encrypted_descendants(root, &layout_read_ctx, segment_specs.len())?;
                }
                Ok(())
            },
        )?;

        let segments: Arc<[SegmentSpec]> = segment_specs
            .iter()
            .map(SegmentSpec::try_from)
            .try_collect()?;

        let mut previous_end = 0;
        for segment in segments.iter() {
            // Since `segment.length` is non-negative, `offset < previous_end` checks both
            // non-decreasing ordering (including zero-length segments) and non-overlap in one pass.
            if segment.offset < previous_end {
                vortex_bail!("Unordered or overlapping Vortex data segments");
            }
            if encrypted && (segment.length as usize) < NONCE_TAG_LEN {
                vortex_bail!("Encrypted data segment too short for nonce and tag");
            }
            previous_end = segment
                .offset
                .checked_add(u64::from(segment.length))
                .ok_or_else(|| vortex_err!("Data segment range overflowed u64"))?;
        }

        Ok(Self {
            root_layout,
            segments,
            statistics,
            segments_end: Some(previous_end),
            encryption_specs,
            array_read_ctx,
            approx_byte_size: Some(approx_byte_size),
        })
    }

    /// Returns the root [`LayoutRef`] of the file.
    pub fn layout(&self) -> &LayoutRef {
        &self.root_layout
    }

    /// Returns the segment map of the file.
    ///
    /// Segment IDs in the [`Self::layout`] tree index this map. This includes segments in
    /// auxiliary `zones` children of zoned layouts; walk the child's subtree to find all of its
    /// segments, since a zone map need not occupy a single segment.
    pub fn segment_map(&self) -> &Arc<[SegmentSpec]> {
        &self.segments
    }

    /// Returns the largest exclusive byte end of the data segments.
    ///
    /// Returns `Some(0)` when there are no segments, or `None` if any segment's end overflows
    /// `u64`. For files produced by the Vortex writer, reading from this offset through the end
    /// of the file includes the serialized footer.
    pub fn segments_end(&self) -> Option<u64> {
        self.segments_end
    }

    /// Returns the statistics of the file.
    pub fn statistics(&self) -> Option<&FileStatistics> {
        self.statistics.as_ref()
    }

    /// Returns the specs of the keys that encrypt data segments.
    ///
    /// Empty if the file was written without encryption. Otherwise the first spec is the footer
    /// key's. Each `vortex.encrypted` layout refers to the spec of its key by index.
    pub fn encryption_specs(&self) -> &Arc<[EncryptionSpec]> {
        &self.encryption_specs
    }

    /// Returns the footer key's encryption spec when the file is encrypted.
    pub(crate) fn file_encryption(&self) -> Option<&EncryptionSpec> {
        self.encryption_specs.first()
    }

    /// Returns the root layout data type.
    pub fn dtype(&self) -> &DType {
        self.root_layout.dtype()
    }

    /// Returns the approximate size of the footer in bytes, used for caching and memory management.
    pub fn approx_byte_size(&self) -> Option<usize> {
        self.approx_byte_size
    }

    /// Returns the number of rows in the file.
    pub fn row_count(&self) -> u64 {
        self.root_layout.row_count()
    }

    /// Validate that every segment declared in the footer lies within a file of `file_size` bytes.
    pub(crate) fn validate_file_size(&self, file_size: u64) -> VortexResult<()> {
        if self.segments_end.is_some_and(|end| end <= file_size) {
            return Ok(());
        }
        // Walk the segments only to name the offending one in the error.
        validate_segments_within_file(&self.segments, file_size)
    }

    /// Returns a serializer for this footer.
    pub fn into_serializer(self) -> FooterSerializer {
        FooterSerializer::new(self)
    }

    /// Create a deserializer for a Vortex file footer.
    pub fn deserializer(eof_buffer: ByteBuffer, session: VortexSession) -> FooterDeserializer {
        FooterDeserializer::new(eof_buffer, session)
    }
}

// The encrypted root validates its own spec and data child (child 0); any trailing children on
// `vortex.encrypted` are ignored for forward compatibility. Check all descendant references of the
// data child without loading plugins or decoding metadata for unprojected fields.
fn validate_encrypted_descendants(
    root: fbl::Layout<'_>,
    layouts: &ReadContext,
    segment_count: usize,
) -> VortexResult<()> {
    let encrypted = EncryptedLayoutEncoding.id();
    let validate_node = |node: &fbl::Layout<'_>| -> VortexResult<()> {
        let id = layouts
            .resolve(node.encoding())
            .ok_or_else(|| vortex_err!("Invalid encoding ID: {}", node.encoding()))?;
        if id == encrypted {
            vortex_bail!("Nested encrypted layouts are unsupported");
        }
        for segment in node.segments().unwrap_or_default() {
            if segment as usize >= segment_count {
                vortex_bail!("Layout references an unknown segment {segment}");
            }
        }
        Ok(())
    };

    let Some(data_child) = root
        .children()
        .and_then(|children| (!children.is_empty()).then(|| children.get(0)))
    else {
        return Ok(());
    };
    validate_node(&data_child)?;

    // Keep one iterator per depth, even for very wide schemas.
    let mut stack: Vec<_> = data_child
        .children()
        .into_iter()
        .map(|c| c.iter())
        .collect();
    while let Some(children) = stack.last_mut() {
        let Some(child) = children.next() else {
            stack.pop();
            continue;
        };
        validate_node(&child)?;
        if let Some(children) = child.children() {
            stack.push(children.iter());
        }
    }
    Ok(())
}

fn segments_end(segments: &[SegmentSpec]) -> Option<u64> {
    segments.iter().try_fold(0u64, |end, segment| {
        Some(end.max(segment.offset.checked_add(u64::from(segment.length))?))
    })
}

/// Validate that every segment declared in the footer lies within a file of `file_size` bytes.
///
/// A corrupt or malicious file can declare a segment whose offset or length extends past the end
/// of the file. Rejecting such files up front ensures that later slicing of the backing buffer
/// returns a [`VortexError`](vortex_error::VortexError) rather than panicking (see issue #8819).
fn validate_segments_within_file(segments: &[SegmentSpec], file_size: u64) -> VortexResult<()> {
    for segment in segments {
        let within_file = segment
            .offset
            .checked_add(segment.length as u64)
            .is_some_and(|end| end <= file_size);
        if !within_file {
            vortex_bail!(
                "Segment at offset {} with length {} extends past the end of the \
                 {file_size}-byte file",
                segment.offset,
                segment.length,
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_buffer::Alignment;
    use vortex_flatbuffers::WriteFlatBufferExt;
    use vortex_layout::IntoLayout;
    use vortex_layout::LayoutContext;
    use vortex_layout::LayoutEncodingRef;
    use vortex_layout::layouts::flat::FlatLayout;
    use vortex_layout::layouts::flat::FlatLayoutEncoding;
    use vortex_layout::layouts::struct_::StructLayout;
    use vortex_layout::segments::SegmentId;
    use vortex_layout::segments::TestSegments;
    use vortex_layout::session::LayoutSession;

    use super::file_layout::FooterFlatBufferWriter;
    use super::*;
    use crate::encryption::Encrypted;
    use crate::encryption::EncryptionAlgorithm;
    use crate::encryption::EncryptionKey;
    use crate::encryption::KeyConfig;
    use crate::segments::decrypt::decrypting_segment_source;

    fn segment(offset: u64, length: u32) -> SegmentSpec {
        SegmentSpec {
            offset,
            length,
            alignment: Alignment::none(),
        }
    }

    // Build the authenticated footer and layout tables as they arrive after decryption.
    // The field uses a plugin unavailable in this session, so materializing it must fail.
    fn encrypted_field_footer(id: u32, nested: bool) -> VortexResult<Footer> {
        let session = VortexSession::empty().with::<LayoutSession>();
        session
            .layouts()
            .register(LayoutEncodingRef::new_ref(EncryptedLayoutEncoding.as_ref()));
        let cipher = KeyConfig::new(EncryptionKey::from([7; 32]), b"key".as_slice())
            .file_cipher(EncryptionAlgorithm::AesGcm, None)?;
        let field = DType::Primitive(PType::I32, Nullability::NonNullable);
        let flat = FlatLayout::new(1, field.clone(), SegmentId::from(id), ReadContext::new([]))
            .into_layout();
        let child = if nested { Encrypted::wrap(flat) } else { flat };
        let dtype = DType::Struct(
            StructFields::from_iter([("field", field)]),
            Nullability::NonNullable,
        );
        let root = Encrypted::wrap(StructLayout::new(1, dtype.clone(), vec![child]).into_layout());
        let ctx = LayoutContext::new(vec![LayoutEncodingId::new("vortex.flat")]);
        let layout_bytes = root.flatbuffer_writer(&ctx).write_flatbuffer_bytes()?;
        let mut ids = ctx.to_ids();
        ids[0] = LayoutEncodingId::new("test.unregistered");
        let footer_bytes = FooterFlatBufferWriter {
            ctx: ReadContext::new([]),
            layout_ctx: ReadContext::new(ids),
            segment_specs: Arc::from([segment(4, 32)]),
            encryption_specs: Arc::from([cipher.spec().clone()]),
        }
        .write_flatbuffer_bytes()?;
        let footer = Footer::from_flatbuffer(&footer_bytes, layout_bytes, dtype, None, &session)?;
        decrypting_segment_source(
            Arc::new(TestSegments::default()),
            Arc::new(cipher),
            &footer,
            None,
        )?;
        Ok(footer)
    }

    #[test]
    fn encrypted_open_keeps_unprojected_fields_lazy() -> VortexResult<()> {
        let footer = encrypted_field_footer(0, false)?;
        assert!(footer.layout().child(0)?.child(0).is_err());
        Ok(())
    }

    #[test]
    fn encrypted_open_checks_lazy_field_references() {
        let invalid = encrypted_field_footer(1, false).unwrap_err();
        assert!(invalid.to_string().contains("unknown segment"), "{invalid}");
        let nested = encrypted_field_footer(0, true).unwrap_err();
        assert!(nested.to_string().contains("Nested encrypted"), "{nested}");
    }

    #[test]
    fn encrypted_footer_ignores_trailing_root_children() -> VortexResult<()> {
        let session = VortexSession::empty().with::<LayoutSession>();
        session
            .layouts()
            .register(LayoutEncodingRef::new_ref(EncryptedLayoutEncoding.as_ref()));
        session
            .layouts()
            .register(LayoutEncodingRef::new_ref(FlatLayoutEncoding.as_ref()));
        let cipher = KeyConfig::new(EncryptionKey::from([7; 32]), b"key".as_slice())
            .file_cipher(EncryptionAlgorithm::AesGcm, None)?;
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);

        let mut fbb = flatbuffers::FlatBufferBuilder::new();
        let data_segs = fbb.create_vector(&[0u32]);
        let data_child = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: 1,
                row_count: 4,
                metadata: None,
                segments: Some(data_segs),
                children: None,
            },
        );
        // Trailing child with an out-of-table encoding index and out-of-range segment must be
        // ignored on `vortex.encrypted` for forward compatibility.
        let trailing_segs = fbb.create_vector(&[99u32]);
        let trailing_child = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: u16::MAX,
                row_count: 0,
                metadata: None,
                segments: Some(trailing_segs),
                children: None,
            },
        );
        let root_children = fbb.create_vector(&[data_child, trailing_child]);
        let root = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: 0,
                row_count: 4,
                metadata: None,
                segments: None,
                children: Some(root_children),
            },
        );
        fbb.finish_minimal(root);
        let layout_bytes = FlatBuffer::copy_from(fbb.finished_data());

        let footer_bytes = FooterFlatBufferWriter {
            ctx: ReadContext::new([]),
            layout_ctx: ReadContext::new(vec![
                LayoutEncodingId::new("vortex.encrypted"),
                LayoutEncodingId::new("vortex.flat"),
            ]),
            segment_specs: Arc::from([segment(4, 32)]),
            encryption_specs: Arc::from([cipher.spec().clone()]),
        }
        .write_flatbuffer_bytes()?;

        let footer = Footer::from_flatbuffer(&footer_bytes, layout_bytes, dtype, None, &session)?;
        assert_eq!(footer.row_count(), 4);
        Ok(())
    }

    #[test]
    fn accepts_segments_within_file() -> VortexResult<()> {
        validate_segments_within_file(&[segment(0, 100), segment(100, 50)], 150)?;
        Ok(())
    }

    #[test]
    fn rejects_segment_extending_past_end_of_file() {
        let err =
            validate_segments_within_file(&[segment(0, 100), segment(100, 51)], 150).unwrap_err();
        assert!(err.to_string().contains("past the end"), "{err}");
    }

    #[test]
    fn rejects_segment_offset_length_overflow() {
        let err = validate_segments_within_file(&[segment(u64::MAX, 1)], u64::MAX).unwrap_err();
        assert!(err.to_string().contains("past the end"), "{err}");
    }

    #[test]
    fn segments_end_covers_overlapping_segments() {
        // Valid files never overlap segments, but a malformed footer may declare an earlier
        // segment that ends after a later one, and the end must cover it so that file size
        // validation still rejects it.
        assert_eq!(
            segments_end(&[segment(0, 300), segment(100, 50)]),
            Some(300)
        );
        assert_eq!(segments_end(&[]), Some(0));
        assert_eq!(segments_end(&[segment(0, 1), segment(u64::MAX, 1)]), None);
    }
}
