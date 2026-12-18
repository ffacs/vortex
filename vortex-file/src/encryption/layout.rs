// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The single-key `vortex.encrypted` root. The file installs a decrypting source once,
//! including for consumers that read segments without building a layout reader.

use std::sync::Arc;

use vortex_array::ProstMetadata;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_layout::IntoLayout;
use vortex_layout::LayoutChildType;
use vortex_layout::LayoutChildren;
use vortex_layout::LayoutEncodingRef;
use vortex_layout::LayoutId;
use vortex_layout::LayoutReaderContext;
use vortex_layout::LayoutReaderRef;
use vortex_layout::LayoutRef;
use vortex_layout::VTable;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSource;
use vortex_layout::vtable;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;
use vortex_session::registry::ReadContext;

/// The serialized ID of the encrypted layout.
pub(crate) const ENCRYPTED_LAYOUT_ID: &str = "vortex.encrypted";

vtable!(Encrypted);

/// Encoding marker for the encrypted layout.
#[derive(Debug)]
pub struct EncryptedLayoutEncoding;

/// A transparent wrapper around a subtree encrypted with the footer key.
#[derive(Clone, Debug)]
pub struct EncryptedLayout {
    child: LayoutRef,
}

/// Index into the encryption specs in the footer. Spec zero is the footer key.
#[derive(prost::Message)]
pub struct EncryptedMetadata {
    #[prost(uint32, tag = "1")]
    spec: u32,
}

static DECRYPTION_CONTEXT_ID: CachedId = CachedId::new("vortex.file.decryption_context");

struct DecryptionContext(Arc<dyn SegmentSource>);

/// Authorize the file's already-decrypting source for the root of this reader tree.
pub(crate) fn encrypted_reader_context(source: &Arc<dyn SegmentSource>) -> LayoutReaderContext {
    LayoutReaderContext::new().with(
        *DECRYPTION_CONTEXT_ID,
        Arc::new(DecryptionContext(Arc::clone(source))),
    )
}

impl Encrypted {
    pub(crate) fn wrap(child: LayoutRef) -> LayoutRef {
        EncryptedLayout { child }.into_layout()
    }
}

impl VTable for Encrypted {
    type Layout = EncryptedLayout;
    type Encoding = EncryptedLayoutEncoding;
    type Metadata = ProstMetadata<EncryptedMetadata>;

    fn id(_encoding: &Self::Encoding) -> LayoutId {
        static ID: CachedId = CachedId::new(ENCRYPTED_LAYOUT_ID);
        *ID
    }

    fn encoding(_layout: &Self::Layout) -> LayoutEncodingRef {
        LayoutEncodingRef::new_ref(EncryptedLayoutEncoding.as_ref())
    }

    fn row_count(layout: &Self::Layout) -> u64 {
        layout.child.row_count()
    }

    fn dtype(layout: &Self::Layout) -> &DType {
        layout.child.dtype()
    }

    fn metadata(_layout: &Self::Layout) -> Self::Metadata {
        ProstMetadata(EncryptedMetadata { spec: 0 })
    }

    fn segment_ids(_layout: &Self::Layout) -> Vec<SegmentId> {
        Vec::new()
    }

    fn nchildren(_layout: &Self::Layout) -> usize {
        1
    }

    fn child(layout: &Self::Layout, idx: usize) -> VortexResult<LayoutRef> {
        vortex_ensure!(
            idx == 0,
            "Encrypted layout child index out of bounds: {idx}"
        );
        Ok(Arc::clone(&layout.child))
    }

    fn child_type(_layout: &Self::Layout, idx: usize) -> LayoutChildType {
        match idx {
            0 => LayoutChildType::Transparent("data".into()),
            _ => vortex_panic!("Encrypted layout child index out of bounds: {idx}"),
        }
    }

    fn new_reader(
        layout: &Self::Layout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        let decryption = ctx
            .get::<DecryptionContext>(*DECRYPTION_CONTEXT_ID)
            .ok_or_else(|| vortex_err!("Encrypted layout requires a verified VortexFile"))?;
        vortex_ensure!(
            Arc::ptr_eq(&decryption.0, &segment_source),
            "Encrypted layout source does not match the verified file"
        );
        // A nested encrypted layout must not inherit authorization for the root.
        let child_ctx = ctx.with(*DECRYPTION_CONTEXT_ID, Arc::new(()));
        layout
            .child
            .new_reader(name, segment_source, session, &child_ctx)
    }

    fn build(
        _encoding: &Self::Encoding,
        dtype: &DType,
        row_count: u64,
        metadata: &EncryptedMetadata,
        segment_ids: Vec<SegmentId>,
        children: &dyn LayoutChildren,
        _ctx: &ReadContext,
    ) -> VortexResult<Self::Layout> {
        vortex_ensure!(metadata.spec == 0, "Only encryption spec 0 is supported");
        vortex_ensure!(
            segment_ids.is_empty(),
            "Encrypted layout must not own segments"
        );
        vortex_ensure!(
            children.nchildren() >= 1,
            "Encrypted layout requires its data child"
        );
        let child = children.child(0, dtype)?;
        vortex_ensure!(
            child.row_count() == row_count && child.dtype() == dtype,
            "Encrypted layout's data child must match its row count and dtype"
        );
        vortex_ensure!(
            !child.is::<Encrypted>(),
            "Nested encrypted layouts are unsupported"
        );
        Ok(EncryptedLayout { child })
    }

    fn with_children(layout: &mut Self::Layout, children: Vec<LayoutRef>) -> VortexResult<()> {
        let [child] = children.as_slice() else {
            vortex_bail!("Encrypted layout requires one data child");
        };
        vortex_ensure!(
            child.dtype() == layout.child.dtype()
                && child.row_count() == layout.child.row_count()
                && !child.is::<Encrypted>(),
            "Invalid replacement child for encrypted layout"
        );
        layout.child = Arc::clone(child);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_error::VortexResult;
    use vortex_layout::IntoLayout;
    use vortex_layout::LayoutReaderContext;
    use vortex_layout::layouts::flat::FlatLayout;
    use vortex_layout::segments::SegmentId;
    use vortex_layout::segments::SegmentSource;
    use vortex_layout::segments::TestSegments;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::Encrypted;
    use super::encrypted_reader_context;

    #[test]
    fn encrypted_layout_accepts_only_the_verified_source_once() -> VortexResult<()> {
        let child = FlatLayout::new(
            8,
            DType::Primitive(PType::U8, Nullability::NonNullable),
            SegmentId::from(0),
            ReadContext::new(vec![]),
        )
        .into_layout();
        let root = Encrypted::wrap(child);
        let session = VortexSession::empty();
        let source: Arc<dyn SegmentSource> = Arc::new(TestSegments::default());
        let context = encrypted_reader_context(&source);
        let reader = root.new_reader("".into(), Arc::clone(&source), &session, &context)?;
        assert_eq!(reader.row_count(), 8);
        assert!(
            root.new_reader(
                "".into(),
                Arc::clone(&source),
                &session,
                &LayoutReaderContext::new()
            )
            .is_err()
        );
        assert!(
            root.new_reader(
                "".into(),
                Arc::new(TestSegments::default()),
                &session,
                &context
            )
            .is_err()
        );
        assert!(
            Encrypted::wrap(root)
                .new_reader("".into(), source, &session, &context)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn encrypted_layout_ignores_trailing_children_and_rejects_empty() -> VortexResult<()> {
        use vortex_layout::LayoutChildren;
        use vortex_layout::LayoutRef;

        use super::EncryptedLayoutEncoding;

        #[derive(Clone)]
        struct VecChildren(Vec<LayoutRef>);

        impl LayoutChildren for VecChildren {
            fn to_arc(&self) -> Arc<dyn LayoutChildren> {
                Arc::new(self.clone())
            }

            fn child(&self, idx: usize, _dtype: &DType) -> VortexResult<LayoutRef> {
                Ok(Arc::clone(&self.0[idx]))
            }

            fn child_row_count(&self, idx: usize) -> u64 {
                self.0[idx].row_count()
            }

            fn nchildren(&self) -> usize {
                self.0.len()
            }
        }

        let dtype = DType::Primitive(PType::U8, Nullability::NonNullable);
        let data_child =
            FlatLayout::new(8, dtype.clone(), SegmentId::from(0), ReadContext::new([]))
                .into_layout();
        let trailing_child =
            FlatLayout::new(99, dtype.clone(), SegmentId::from(7), ReadContext::new([]))
                .into_layout();
        let ctx = ReadContext::new([]);

        let err = EncryptedLayoutEncoding
            .build(&dtype, 8, &[0, 0][..0], vec![], &VecChildren(vec![]), &ctx)
            .unwrap_err();
        assert!(err.to_string().contains("requires its data child"), "{err}");

        let built = EncryptedLayoutEncoding.build(
            &dtype,
            8,
            &[],
            vec![],
            &VecChildren(vec![data_child, trailing_child]),
            &ctx,
        )?;
        assert_eq!(built.row_count(), 8);
        assert_eq!(built.nchildren(), 1);
        Ok(())
    }
}
