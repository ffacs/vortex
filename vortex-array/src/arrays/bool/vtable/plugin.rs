// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`Bool`].

use std::ops::Range;

use prost::Message;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use super::BoolMetadata;
use crate::Array;
use crate::ArrayDeserialization;
use crate::ArrayId;
use crate::ArrayParts;
use crate::ArrayPlugin;
use crate::ArrayRef;
use crate::ArraySerialization;
use crate::BufferSubRange;
use crate::EncodingRangeRead;
use crate::IntoArray;
use crate::VTable;
use crate::ValidityRangeRead;
use crate::arrays::Bool;
use crate::arrays::bool::BoolData;
use crate::dtype::DType;
use crate::validity::Validity;

impl ArrayPlugin for Bool {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        vortex_ensure_eq!(
            array.encoding_id(),
            ArrayPlugin::id(self),
            "Bool plugin cannot serialize an array of another encoding",
        );
        let array = array.as_::<Bool>();
        let offset = array.meta.offset();
        assert!(offset < 8, "Offset must be <8, got {offset}");
        let metadata = BoolMetadata {
            offset: u32::try_from(offset).vortex_expect("checked"),
        }
        .encode_to_vec();
        Ok(Some(ArraySerialization::from_array(
            ArrayPlugin::id(self),
            array.array(),
            metadata,
        )))
    }

    fn plan_range_read(
        &self,
        serialized_id: ArrayId,
        metadata: &[u8],
        row_range: Range<usize>,
        _row_count: usize,
        _dtype: &DType,
        _session: &VortexSession,
    ) -> VortexResult<Option<EncodingRangeRead>> {
        if serialized_id != ArrayPlugin::id(self) {
            return Ok(None);
        }
        let offset = BoolMetadata::decode(metadata)?.offset as usize;
        if offset >= 8 {
            return Ok(None);
        }
        // Keep the bit offset in the metadata by starting at a whole byte of logical rows.
        let byte_start = row_range.start / 8;
        let Some(physical_end) = offset.checked_add(row_range.end) else {
            return Ok(None);
        };

        Ok(Some(EncodingRangeRead::leaf(
            byte_start * 8..row_range.end,
            vec![BufferSubRange::Range(byte_start..physical_end.div_ceil(8))],
            ValidityRangeRead::Optional,
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            ArrayPlugin::id(self),
            "Bool plugin does not recognize the serialized ID",
        );
        let ArrayDeserialization {
            dtype,
            len,
            metadata,
            buffers,
            children,
            ..
        } = parts;
        let metadata = BoolMetadata::decode(metadata)?;
        if buffers.len() != 1 {
            vortex_bail!("Expected 1 buffer, got {}", buffers.len());
        }

        let validity = if children.is_empty() {
            Validity::from(dtype.nullability())
        } else if children.len() == 1 {
            let validity = children.get(0, &Validity::DTYPE, len)?;
            Validity::Array(validity)
        } else {
            vortex_bail!("Expected 0 or 1 child, got {}", children.len());
        };

        let buffer = buffers[0].clone();
        let slots = BoolData::make_slots(&validity, len);
        let data = BoolData::try_new_from_handle(buffer, metadata.offset as usize, len, validity)?;
        Ok(Array::try_from_parts(ArrayParts::new(
            self.clone(),
            dtype.clone(),
            len,
            data,
            slots,
        ))?
        .into_array())
    }
}
