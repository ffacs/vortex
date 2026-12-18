// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use flatbuffers::FlatBufferBuilder;
use flatbuffers::Follow;
use flatbuffers::WIPOffset;
use vortex_buffer::Alignment;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_flatbuffers::FlatBufferRoot;
use vortex_flatbuffers::ReadFlatBuffer;
use vortex_flatbuffers::WriteFlatBuffer;
use vortex_flatbuffers::footer as fb;

use crate::encryption::EncryptionSpec;

/// The postscript captures the locations and compression for the initial segments required for
/// reading a Vortex file.
pub(crate) struct Postscript {
    pub(crate) dtype: Option<PostscriptSegment>,
    pub(crate) layout: PostscriptSegment,
    pub(crate) statistics: Option<PostscriptSegment>,
    pub(crate) footer: PostscriptSegment,
}

impl Postscript {
    /// The [`postscript_binding`] of this postscript.
    pub(crate) fn binding(&self) -> [u8; 9] {
        postscript_binding(self.dtype.is_some(), self.statistics.is_some())
    }
}

/// Encode the postscript entries that a protected footer authenticates through its additional
/// authenticated data: whether the dtype and statistics segments are present, followed by a zero
/// `u64` user-metadata count (since postscript user metadata is not supported in this release).
///
/// The postscript itself is not authenticated, so without this an attacker could drop these
/// entries unnoticed.
pub(crate) fn postscript_binding(has_dtype: bool, has_statistics: bool) -> [u8; 9] {
    let mut binding = [0u8; 9];
    binding[0] = u8::from(has_dtype) | (u8::from(has_statistics) << 1);
    binding
}

/// The `EncryptionSpec` tables already written to a postscript, by spec.
#[derive(Default)]
struct SharedSpecs<'fb>(Vec<(EncryptionSpec, WIPOffset<fb::EncryptionSpec<'fb>>)>);

impl<'fb> SharedSpecs<'fb> {
    fn offset(
        &mut self,
        fbb: &mut FlatBufferBuilder<'fb>,
        spec: &EncryptionSpec,
    ) -> WIPOffset<fb::EncryptionSpec<'fb>> {
        if let Some((_, offset)) = self.0.iter().find(|(known, _)| known == spec) {
            return *offset;
        }
        let offset = spec.write_flatbuffer(fbb);
        self.0.push((spec.clone(), offset));
        offset
    }
}

impl FlatBufferRoot for Postscript {}

impl WriteFlatBuffer for Postscript {
    type Target<'a> = fb::Postscript<'a>;

    fn write_flatbuffer<'fb>(
        &self,
        fbb: &mut FlatBufferBuilder<'fb>,
    ) -> VortexResult<WIPOffset<Self::Target<'fb>>> {
        // Segments protected by the same key share one `EncryptionSpec` table, which the
        // segments reference by offset, so key metadata is stored once per key.
        let mut specs = SharedSpecs::default();
        let dtype = self
            .dtype
            .as_ref()
            .map(|ps| ps.write_flatbuffer_shared(fbb, &mut specs))
            .transpose()?;
        let layout = self.layout.write_flatbuffer_shared(fbb, &mut specs)?;
        let statistics = self
            .statistics
            .as_ref()
            .map(|ps| ps.write_flatbuffer_shared(fbb, &mut specs))
            .transpose()?;
        let footer = self.footer.write_flatbuffer_shared(fbb, &mut specs)?;
        Ok(fb::Postscript::create(
            fbb,
            &fb::PostscriptArgs {
                dtype,
                layout: Some(layout),
                statistics,
                footer: Some(footer),
            },
        ))
    }
}

impl ReadFlatBuffer for Postscript {
    type Source<'a> = fb::Postscript<'a>;
    type Error = VortexError;

    fn read_flatbuffer<'buf>(
        fb: &<Self::Source<'buf> as Follow<'buf>>::Inner,
    ) -> Result<Self, Self::Error> {
        Ok(Self {
            dtype: fb
                .dtype()
                .map(|ps| PostscriptSegment::read_flatbuffer(&ps))
                .transpose()?,
            layout: PostscriptSegment::read_flatbuffer(
                &fb.layout()
                    .ok_or_else(|| vortex_err!("Postscript missing layout segment"))?,
            )?,
            statistics: fb
                .statistics()
                .map(|ps| PostscriptSegment::read_flatbuffer(&ps))
                .transpose()?,
            footer: PostscriptSegment::read_flatbuffer(
                &fb.footer()
                    .ok_or_else(|| vortex_err!("Postscript missing footer segment"))?,
            )?,
        })
    }
}

pub struct PostscriptSegment {
    pub(crate) offset: u64,
    pub(crate) length: u32,
    pub(crate) alignment: Alignment,
    pub(crate) encryption: EncryptionSpec,
}

impl PostscriptSegment {
    fn write_flatbuffer_shared<'fb>(
        &self,
        fbb: &mut FlatBufferBuilder<'fb>,
        specs: &mut SharedSpecs<'fb>,
    ) -> VortexResult<WIPOffset<fb::PostscriptSegment<'fb>>> {
        let encryption = self
            .encryption
            .is_encrypted()
            .then(|| specs.offset(fbb, &self.encryption));
        Ok(fb::PostscriptSegment::create(
            fbb,
            &fb::PostscriptSegmentArgs {
                offset: self.offset,
                length: self.length,
                alignment_exponent: self.alignment.exponent(),
                _compression: None,
                encryption,
            },
        ))
    }
}

impl ReadFlatBuffer for PostscriptSegment {
    type Source<'a> = fb::PostscriptSegment<'a>;
    type Error = VortexError;

    fn read_flatbuffer<'buf>(
        fb: &<Self::Source<'buf> as Follow<'buf>>::Inner,
    ) -> Result<Self, Self::Error> {
        Ok(PostscriptSegment {
            offset: fb.offset(),
            length: fb.length(),
            // The alignment exponent comes from the file and may be corrupt, so validate it rather
            // than panicking on a too-large shift (see issue #8819).
            alignment: super::segment::checked_alignment(fb.alignment_exponent())?,
            encryption: fb
                .encryption()
                .map(|spec| EncryptionSpec::read_flatbuffer(&spec))
                .transpose()?
                .unwrap_or_else(EncryptionSpec::plaintext),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::postscript_binding;

    #[test]
    fn binding_encodes_flags_and_zero_metadata_count() {
        assert_eq!(postscript_binding(false, false), [0; 9]);
        assert_eq!(postscript_binding(true, false), [1, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(postscript_binding(false, true), [2, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(postscript_binding(true, true), [3, 0, 0, 0, 0, 0, 0, 0, 0]);
    }
}
