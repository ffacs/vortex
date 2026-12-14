// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`FixedSizeList`].

use std::ops::Range;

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
use crate::RangeDecodeInfo;
use crate::VTable;
use crate::ValidityRangeRead;
use crate::arrays::FixedSizeList;
use crate::arrays::fixed_size_list::FixedSizeListData;
use crate::dtype::DType;
use crate::validity::Validity;

impl ArrayPlugin for FixedSizeList {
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
            "FixedSizeList plugin cannot serialize an array of another encoding",
        );
        Ok(Some(ArraySerialization::from_array(
            ArrayPlugin::id(self),
            array,
            vec![],
        )))
    }

    fn plan_range_read(
        &self,
        serialized_id: ArrayId,
        _metadata: &[u8],
        row_range: Range<usize>,
        row_count: usize,
        dtype: &DType,
        _session: &VortexSession,
    ) -> VortexResult<Option<EncodingRangeRead>> {
        if serialized_id != ArrayPlugin::id(self) {
            return Ok(None);
        }
        let DType::FixedSizeList(element_dtype, list_size, _) = dtype else {
            return Ok(None);
        };
        let list_size = *list_size as usize;
        if list_size == 0 {
            return Ok(None);
        }
        let Some(element_start) = row_range.start.checked_mul(list_size) else {
            return Ok(None);
        };
        let Some(element_end) = row_range.end.checked_mul(list_size) else {
            return Ok(None);
        };
        let Some(element_count) = row_count.checked_mul(list_size) else {
            return Ok(None);
        };

        Ok(Some(EncodingRangeRead {
            buffer_sub_ranges: vec![],
            children: vec![ChildRangeRead::Recurse {
                row_range: element_start..element_end,
                row_count: element_count,
                dtype: element_dtype.as_ref().clone(),
            }],
            decode_info: RangeDecodeInfo::FromChild {
                child_idx: 0,
                divisor: list_size,
            },
            validity: ValidityRangeRead::Optional,
        }))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            ArrayPlugin::id(self),
            "FixedSizeList plugin does not recognize the serialized ID",
        );
        let ArrayDeserialization {
            dtype,
            len,
            metadata,
            buffers,
            children,
            ..
        } = parts;
        if !metadata.is_empty() {
            vortex_bail!(
                "FixedSizeListArray expects empty metadata, got {} bytes",
                metadata.len()
            );
        }
        vortex_ensure!(
            buffers.is_empty(),
            "`FixedSizeList::build` expects no buffers"
        );

        let DType::FixedSizeList(element_dtype, list_size, _) = &dtype else {
            vortex_bail!("Expected `DType::FixedSizeList`, got {:?}", dtype);
        };

        let validity = {
            if children.len() > 2 {
                vortex_bail!("`FixedSizeList::build` method expected 1 or 2 children")
            }

            if children.len() == 2 {
                let validity = children.get(1, &Validity::DTYPE, len)?;
                Validity::Array(validity)
            } else {
                debug_assert_eq!(children.len(), 1);
                Validity::from(dtype.nullability())
            }
        };

        let num_elements = len.checked_mul(*list_size as usize).ok_or_else(|| {
            vortex_err!(
                "FixedSizeListArray element count overflows usize for length {len} and list_size {list_size}"
            )
        })?;
        let elements = children.get(0, element_dtype.as_ref(), num_elements)?;

        let data =
            FixedSizeListData::try_build(elements.clone(), *list_size, validity.clone(), len)?;
        let slots = FixedSizeListData::make_slots(&elements, &validity, len);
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
