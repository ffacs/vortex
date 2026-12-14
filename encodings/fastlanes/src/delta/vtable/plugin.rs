// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`Delta`].

use std::ops::Range;

use prost::Message;
use vortex_array::Array;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayId;
use vortex_array::ArrayParts;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::ArraySerialization;
use vortex_array::ChildRangeRead;
use vortex_array::EncodingRangeRead;
use vortex_array::IntoArray;
use vortex_array::RangeDecodeInfo;
use vortex_array::VTable;
use vortex_array::ValidityRangeRead;
use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::Delta;
use super::DeltaMetadata;
use crate::DeltaData;
use crate::FL_CHUNK_SIZE;
use crate::delta::array::DeltaArrayExt;
use crate::delta::array::DeltaArraySlotsExt;
use crate::delta::array::DeltaSlots;
use crate::delta::array::lane_count;

impl ArrayPlugin for Delta {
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
            "Delta plugin cannot serialize an array of another encoding",
        );
        let array = array.as_::<Delta>();
        let deltas_len = array.deltas().len();
        let canonical_deltas_len = (array.offset() + array.len()).next_multiple_of(FL_CHUNK_SIZE);
        vortex_ensure_eq!(
            deltas_len,
            canonical_deltas_len,
            "DeltaArray deltas length must be (offset + len) rounded up to a multiple of \
             {FL_CHUNK_SIZE}",
        );
        let metadata = DeltaMetadata {
            deltas_len: deltas_len as u64,
            offset: u32::try_from(array.offset())?,
            has_validity: array.validity_child().is_some(),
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
        let metadata = DeltaMetadata::decode(metadata)?;
        if metadata.offset != 0 || !dtype.is_int() || row_range.end > row_count {
            return Ok(None);
        }
        let deltas_len = usize::try_from(metadata.deltas_len)?;
        if row_count.checked_next_multiple_of(FL_CHUNK_SIZE) != Some(deltas_len) {
            return Ok(None);
        }

        // Both children store whole chunks, including padding in the last chunk. Validity
        // follows the logical rows only. The chunk count bounds all products below.
        let lanes = lane_count(PType::try_from(dtype)?);
        let first = row_range.start / FL_CHUNK_SIZE;
        let end = row_range.end.div_ceil(FL_CHUNK_SIZE);
        let start_row = first * FL_CHUNK_SIZE;
        Ok(Some(EncodingRangeRead {
            buffer_sub_ranges: vec![],
            children: vec![
                ChildRangeRead::RecurseExact {
                    row_range: first * lanes..end * lanes,
                    row_count: deltas_len / FL_CHUNK_SIZE * lanes,
                    dtype: dtype.as_nonnullable(),
                },
                ChildRangeRead::RecurseExact {
                    row_range: start_row..end * FL_CHUNK_SIZE,
                    row_count: deltas_len,
                    dtype: dtype.as_nonnullable(),
                },
            ],
            decode_info: RangeDecodeInfo::Rows(start_row..row_range.end),
            validity: if metadata.has_validity {
                ValidityRangeRead::Optional
            } else {
                ValidityRangeRead::None
            },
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
            "Delta plugin does not recognize the serialized ID",
        );
        let ArrayDeserialization {
            dtype,
            len,
            metadata,
            buffers,
            children,
            ..
        } = parts;
        vortex_ensure!(
            buffers.is_empty(),
            "DeltaArray expects 0 buffers, got {}",
            buffers.len()
        );
        let metadata = DeltaMetadata::decode(metadata)?;
        let required_children = 2 + usize::from(metadata.has_validity);
        vortex_ensure!(
            children.len() >= required_children,
            "DeltaArray expects at least {required_children} children, got {}",
            children.len()
        );
        vortex_ensure!(
            dtype.is_int(),
            "DeltaArray dtype must be an integer, got {dtype}"
        );
        vortex_ensure!(
            !metadata.has_validity || dtype.is_nullable(),
            "DeltaArray validity child requires a nullable dtype, got {dtype}"
        );
        let offset = metadata.offset as usize;
        vortex_ensure!(
            offset < FL_CHUNK_SIZE,
            "DeltaArray offset must be less than {FL_CHUNK_SIZE}, got {offset}"
        );
        let lanes = lane_count(PType::try_from(dtype)?);

        let stored_deltas_len = usize::try_from(metadata.deltas_len)
            .map_err(|_| vortex_err!("deltas_len {} overflowed usize", metadata.deltas_len))?;
        let deltas_len = offset
            .checked_add(len)
            .and_then(|end| end.checked_next_multiple_of(FL_CHUNK_SIZE))
            .ok_or_else(|| vortex_err!("DeltaArray offset + len overflowed usize"))?;
        if children.is_partial_decode() {
            // Metadata still describes the original array. The range planner selected a
            // subset of its chunks and left the last selected chunk padded.
            vortex_ensure!(
                offset == 0
                    && stored_deltas_len.is_multiple_of(FL_CHUNK_SIZE)
                    && deltas_len <= stored_deltas_len,
                "DeltaArray partial read requires whole chunks within the stored deltas",
            );
        } else {
            vortex_ensure_eq!(
                stored_deltas_len,
                deltas_len,
                "DeltaArray deltas length must be (offset + len) rounded up to a multiple of \
                 {FL_CHUNK_SIZE}",
            );
        }
        let bases_len = deltas_len / FL_CHUNK_SIZE * lanes;

        let bases = children.get(0, &dtype.as_nonnullable(), bases_len)?;
        let deltas = children.get(1, &dtype.as_nonnullable(), deltas_len)?;
        let validity_child = metadata
            .has_validity
            .then(|| children.get(2, &Validity::DTYPE, len))
            .transpose()?;

        let data = DeltaData::try_new(offset)?;
        let slots = DeltaSlots {
            bases,
            deltas,
            validity_child,
        }
        .into_slots();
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
