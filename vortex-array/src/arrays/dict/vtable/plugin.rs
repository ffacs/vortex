// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`Dict`].

use std::ops::Range;

use prost::Message;
use smallvec::smallvec;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::Array;
use crate::ArrayDeserialization;
use crate::ArrayId;
use crate::ArrayParts;
use crate::ArrayPlugin;
use crate::ArrayRef;
use crate::ArraySerialization;
use crate::ChildRangeRead;
use crate::EncodingRangeRead;
use crate::IntoArray;
use crate::VTable;
use crate::arrays::Dict;
use crate::arrays::dict::DictArrayExt;
use crate::arrays::dict::DictArraySlotsExt;
use crate::arrays::dict::DictData;
use crate::arrays::dict::DictMetadata;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;

impl ArrayPlugin for Dict {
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
            "Dict plugin cannot serialize an array of another encoding",
        );
        let array = array.as_::<Dict>();
        let metadata = DictMetadata {
            codes_ptype: PType::try_from(array.codes().dtype())? as i32,
            values_len: u32::try_from(array.values().len()).map_err(|_| {
                vortex_err!(
                    "Dictionary values size {} overflowed u32",
                    array.values().len()
                )
            })?,
            is_nullable_codes: Some(array.codes().dtype().is_nullable()),
            all_values_referenced: Some(array.has_all_values_referenced()),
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
        row_count: usize,
        dtype: &DType,
        _session: &VortexSession,
    ) -> VortexResult<Option<EncodingRangeRead>> {
        if serialized_id != ArrayPlugin::id(self) {
            return Ok(None);
        }
        let metadata = DictMetadata::decode(metadata)?;
        let codes_nullable = metadata
            .is_nullable_codes
            .map(Nullability::from)
            .unwrap_or_else(|| dtype.nullability());
        let codes_dtype = DType::Primitive(metadata.get_codes_ptype()?, codes_nullable);
        let mut plan = EncodingRangeRead::row_aligned(row_range, row_count, codes_dtype, []);
        plan.children.push(ChildRangeRead::Full);
        Ok(Some(plan))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            ArrayPlugin::id(self),
            "Dict plugin does not recognize the serialized ID",
        );
        let ArrayDeserialization {
            dtype,
            len,
            metadata,
            children,
            ..
        } = parts;
        let metadata = DictMetadata::decode(metadata)?;
        let codes_ptype = metadata.get_codes_ptype()?;
        vortex_ensure!(
            codes_ptype.is_int(),
            "DictArray codes must be integers, got {codes_ptype}"
        );

        if children.len() != 2 {
            vortex_bail!(
                "Expected 2 children for dict encoding, found {}",
                children.len()
            )
        }
        let codes_nullable = metadata
            .is_nullable_codes
            .map(Nullability::from)
            // If no `is_nullable_codes` metadata use the nullability of the values
            // (and whole array) as before.
            .unwrap_or_else(|| dtype.nullability());
        let codes_dtype = DType::Primitive(codes_ptype, codes_nullable);
        let codes = children.get(0, &codes_dtype, len)?;
        // Only the codes are sliced. They may now reference a subset of the dictionary.
        let values = children.get_full(1, dtype, metadata.values_len as usize)?;
        let all_values_referenced =
            !children.is_partial_decode() && metadata.all_values_referenced.unwrap_or(false);

        Ok(Array::try_from_parts(ArrayParts::new(
            self.clone(),
            dtype.clone(),
            len,
            // SAFETY: `Array::try_from_parts` validates the codes and values against the dtype and
            // length before the array is exposed. `all_values_referenced` is the writer's claim
            // about the array it serialized, carried in the metadata.
            unsafe { DictData::new_unchecked().set_all_values_referenced(all_values_referenced) },
            smallvec![Some(codes), Some(values)],
        ))?
        .into_array())
    }
}
