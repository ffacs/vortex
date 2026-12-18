// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::tests_outside_test_module)]

use std::sync::Arc;

use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::stream::ArrayStreamExt;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::encryption::EncryptionKey;
use vortex_file::encryption::FileDecryption;
use vortex_io::session::RuntimeSession;
use vortex_layout::segments::SegmentId;
use vortex_layout::session::LayoutSession;

// Written by unmodified vortex-data/vortex PR #12791, commit 4f0cc2c2, with key metadata
// b"k1" and the default FlatLayoutStrategy.
#[tokio::test]
async fn reads_upstream_gcm_file() -> VortexResult<()> {
    let session = vortex_array::array_session()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    vortex_file::register_default_encodings(&session);
    let bytes = ByteBuffer::copy_from(include_bytes!("fixtures/upstream-gcm.vortex.bin"));
    let file = session
        .open_options()
        .with_decryption(FileDecryption::new(Arc::new(EncryptionKey::from([42; 32]))))
        .open_buffer(bytes)?;
    let actual = file.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(actual, PrimitiveArray::from_iter(0i32..16).into_array());
    Ok(())
}

#[tokio::test]
async fn ordinary_ranges_reject_damage_outside_the_requested_bytes() -> VortexResult<()> {
    let session = vortex_array::array_session()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    vortex_file::register_default_encodings(&session);
    let open = |bytes| {
        session
            .open_options()
            .with_decryption(FileDecryption::new(Arc::new(EncryptionKey::from([42; 32]))))
            .open_buffer(bytes)
    };
    let mut bytes = include_bytes!("fixtures/upstream-gcm.vortex.bin").to_vec();
    let file = open(ByteBuffer::copy_from(&bytes))?;
    let id = SegmentId::from(0);
    let range = file.segment_source().request_range(id, 0..4).await?;
    assert_eq!(range.len(), 4);
    // Flip a bit in the GCM tag. A plain byte slice would miss this change.
    let end = file.footer().segment_map()[0].byte_range().end;
    bytes[usize::try_from(end)? - 1] ^= 1;
    let damaged = open(ByteBuffer::from(bytes))?;
    assert!(
        damaged
            .segment_source()
            .request_range(id, 0..4)
            .await
            .is_err()
    );
    Ok(())
}
