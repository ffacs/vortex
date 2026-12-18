// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use futures::FutureExt;
use futures::executor::block_on;
use futures::pin_mut;
use parking_lot::RwLock;
use vortex_array::dtype::DType;
use vortex_array::memory::MemorySessionExt;
use vortex_array::session::ArraySessionExt;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_io::VortexReadAt;
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::segments::InstrumentedSegmentCache;
use vortex_layout::segments::NoOpSegmentCache;
use vortex_layout::segments::SegmentCache;
use vortex_layout::segments::SegmentCacheSourceAdapter;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSource;
use vortex_layout::segments::SharedSegmentSource;
use vortex_layout::session::LayoutSessionExt;
use vortex_metrics::DefaultMetricsRegistry;
use vortex_metrics::Label;
use vortex_metrics::MetricsRegistry;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use crate::DeserializeStep;
use crate::EOF_SIZE;
use crate::MAX_POSTSCRIPT_SIZE;
use crate::VortexFile;
use crate::encryption::CipherResolver;
use crate::encryption::FileDecryption;
use crate::footer::Footer;
use crate::segments::BufferSegmentSource;
use crate::segments::FileSegmentSource;
use crate::segments::InitialReadSegmentCache;
use crate::segments::PlaintextSegmentCache;
use crate::segments::RequestMetrics;

const INITIAL_READ_SIZE: usize = MAX_POSTSCRIPT_SIZE as usize + EOF_SIZE;

/// Open options for a Vortex file reader.
pub struct VortexOpenOptions {
    /// The session to use for opening the file.
    session: VortexSession,
    /// Cache to use for file segments.
    segment_cache: Option<Arc<dyn SegmentCache>>,
    /// The number of bytes to read when parsing the footer.
    initial_read_size: usize,
    /// Whether to cache segments covered by the initial footer read.
    cache_initial_read: bool,
    /// An optional, externally provided, file size.
    file_size: Option<u64>,
    /// An optional, externally provided, DType.
    dtype: Option<DType>,
    /// An optional, externally provided, file layout.
    footer: Option<Footer>,
    decryption: Option<FileDecryption>,
    /// The segments read during the initial read.
    initial_read_segments: RwLock<HashMap<SegmentId, ByteBuffer>>,
    /// A metrics registry for the file.
    metrics_registry: Option<Arc<dyn MetricsRegistry>>,
    /// Default labels applied to all the file's metrics
    labels: Vec<Label>,
    /// Whether to cache file's LayoutReader between scans
    cache_layout_reader: bool,
}

pub trait OpenOptionsSessionExt:
    ArraySessionExt + LayoutSessionExt + RuntimeSessionExt + MemorySessionExt
{
    /// Create a new [`VortexOpenOptions`] using the provided session to open a file.
    fn open_options(&self) -> VortexOpenOptions {
        VortexOpenOptions {
            session: self.session(),
            segment_cache: None,
            initial_read_size: INITIAL_READ_SIZE,
            cache_initial_read: true,
            file_size: None,
            dtype: None,
            footer: None,
            decryption: None,
            initial_read_segments: Default::default(),
            metrics_registry: None,
            labels: Vec::default(),
            cache_layout_reader: false,
        }
    }
}
impl<S: ArraySessionExt + LayoutSessionExt + RuntimeSessionExt + MemorySessionExt>
    OpenOptionsSessionExt for S
{
}

impl VortexOpenOptions {
    /// Decrypt encrypted files with `decryption`.
    ///
    /// Opening a file with an encrypted footer fails without it. Segments are decrypted as they
    /// are read, after the segment cache, so that the cache only holds ciphertext unless
    /// [`FileDecryption::with_plaintext_cache`] is configured. Files that are not encrypted are
    /// rejected, unless allowed by [`FileDecryption::with_plaintext_files_allowed`].
    pub fn with_decryption(mut self, decryption: FileDecryption) -> Self {
        self.decryption = Some(decryption);
        self
    }

    pub(crate) fn decryption(&self) -> Option<&FileDecryption> {
        self.decryption.as_ref()
    }

    /// Whether the caller explicitly supplied a footer or an external `DType` (`with_footer` sets
    /// `self.dtype` too).
    pub(crate) fn has_external_schema_or_footer(&self) -> bool {
        self.dtype.is_some()
    }

    /// Configure the initial read size for the Vortex file.
    pub fn with_initial_read_size(mut self, initial_read_size: usize) -> Self {
        self.initial_read_size = initial_read_size;
        self
    }

    /// Configure whether to cache segments covered by the initial footer read.
    ///
    /// This is enabled by default. Disable it for sparse sources whose missing ranges may be
    /// populated after the file is opened.
    pub fn with_initial_read_cache(mut self, cache_initial_read: bool) -> Self {
        self.cache_initial_read = cache_initial_read;
        self
    }

    /// Cache file's LayoutReader between scans
    pub fn with_layout_reader_cache(mut self) -> Self {
        self.cache_layout_reader = true;
        self
    }

    /// Configure a custom [`SegmentCache`], scoped to one immutable file.
    ///
    /// For encrypted files, the cache holds ciphertext by default, or plaintext when
    /// [`FileDecryption::with_plaintext_cache`] is configured.
    pub fn with_segment_cache(mut self, segment_cache: Arc<dyn SegmentCache>) -> Self {
        self.segment_cache = Some(segment_cache);
        self
    }

    /// Configure a known file size.
    ///
    /// This helps to prevent an I/O request to discover the size of the file.
    /// Of course, all bets are off if you pass an incorrect value.
    pub fn with_file_size(mut self, file_size: u64) -> Self {
        self.file_size = Some(file_size);
        self
    }

    /// Configure a known file size.
    ///
    /// This helps to prevent an I/O request to discover the size of the file.
    /// Of course, all bets are off if you pass an incorrect value.
    pub fn with_some_file_size(mut self, file_size: Option<u64>) -> Self {
        self.file_size = file_size;
        self
    }

    /// Configure a known DType.
    ///
    /// If this is provided, then the Vortex file may be opened with fewer I/O requests.
    ///
    /// For Vortex files that do not contain a `DType`, this is required.
    pub fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = Some(dtype);
        self
    }

    /// Configure a known file layout.
    ///
    /// If this is provided, then the Vortex file can be opened without performing any I/O.
    /// Once open, the [`Footer`] can be accessed via [`crate::VortexFile::footer`].
    pub fn with_footer(mut self, footer: Footer) -> Self {
        self.dtype = Some(footer.layout().dtype().clone());
        self.footer = Some(footer);
        self
    }

    /// Configure a custom [`MetricsRegistry`] implementation.
    pub fn with_metrics_registry(mut self, metrics: Arc<dyn MetricsRegistry>) -> Self {
        self.metrics_registry = Some(metrics);
        self
    }

    /// Adds labels to all the file's metrics.
    pub fn with_labels(mut self, labels: Vec<Label>) -> Self {
        self.labels.extend(labels);
        self
    }

    /// Open a Vortex file using the provided I/O source.
    ///
    /// This is the most common way to open a [`VortexFile`] and tends to provide the best
    /// out-of-the-box performance. The underlying I/O system will continue to be optimised for
    /// different file systems and object stores so we encourage users to use this method
    /// whenever possible and file issues if they encounter problems.
    pub async fn open(self, source: Arc<dyn VortexReadAt>) -> VortexResult<VortexFile> {
        self.open_read(source).await
    }

    /// Open a Vortex file from a filesystem path.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn open_path(self, path: impl AsRef<std::path::Path>) -> VortexResult<VortexFile> {
        use vortex_io::std_file::FileReadAt;
        let handle = self.session.handle();
        let allocator = self.session.allocator();
        let source = Arc::new(FileReadAt::open_with_allocator(path, handle, allocator)?);
        self.open(source).await
    }

    /// Open a Vortex file from an in-memory buffer.
    ///
    /// This uses a `BufferSegmentSource` that resolves segments synchronously
    /// by slicing the buffer directly, bypassing the async I/O pipeline.
    ///
    /// Segment cache and metrics registry settings are ignored for this path. The keys of an
    /// encrypted footer are retrieved by blocking the calling thread, so with a
    /// [`KeyRetriever`](crate::encryption::KeyRetriever) that needs the async runtime, use
    /// [`open_buffer_async`](Self::open_buffer_async) or [`open_read`](Self::open_read) instead.
    pub fn open_buffer<B: Into<ByteBuffer>>(self, buffer: B) -> VortexResult<VortexFile> {
        let future = self.open_buffer_async(buffer);
        pin_mut!(future);
        match future.as_mut().now_or_never() {
            Some(result) => result,
            None => {
                if futures::executor::enter().is_err() {
                    vortex_bail!(
                        "Key retrieval requires asynchronous progress; \
                         use open_buffer_async or open_read"
                    );
                }
                block_on(future)
            }
        }
    }

    /// Open an in-memory file, allowing an asynchronous key retriever.
    pub async fn open_buffer_async<B: Into<ByteBuffer>>(
        self,
        buffer: B,
    ) -> VortexResult<VortexFile> {
        let resolver = CipherResolver::new(self.decryption.clone());
        let buffer: ByteBuffer = buffer.into();

        if let Some(file_size) = self.file_size
            && file_size > buffer.len() as u64
        {
            vortex_bail!(
                "Declared file size {file_size} exceeds buffer length {}",
                buffer.len()
            );
        }

        if self.segment_cache.is_some() {
            tracing::warn!("segment cache is ignored for in-memory `open_buffer`");
        }
        if self.metrics_registry.is_some() {
            tracing::warn!("metrics registry is ignored for in-memory `open_buffer`");
        }

        let cache_layout_reader = self.cache_layout_reader;
        let mut opts = self.with_initial_read_size(0);

        let footer = match opts.footer.take() {
            Some(footer) => {
                footer.validate_file_size(opts.file_size.unwrap_or(buffer.len() as u64))?;
                footer
            }
            None => opts.read_footer(&buffer, &resolver).await?,
        };

        let segment_source = Arc::new(BufferSegmentSource::new(
            buffer,
            Arc::clone(footer.segment_map()),
        ));
        VortexFile::from_open(
            footer,
            segment_source,
            opts.session,
            resolver,
            None,
            cache_layout_reader,
        )
        .await
    }

    /// An API for opening a [`VortexFile`] using any [`VortexReadAt`] implementation.
    pub async fn open_read<R: VortexReadAt + Clone>(self, reader: R) -> VortexResult<VortexFile> {
        let metrics_registry = self
            .metrics_registry
            .clone()
            .unwrap_or_else(|| Arc::new(DefaultMetricsRegistry::default()));

        let resolver = CipherResolver::new(self.decryption.clone());
        let footer = if let Some(footer) = self.footer {
            if let Some(file_size) = self.file_size {
                footer.validate_file_size(file_size)?;
            }
            footer
        } else {
            self.read_footer(&reader, &resolver).await?
        };

        let cache_plaintext = !footer.encryption_specs().is_empty()
            && self
                .decryption
                .as_ref()
                .is_some_and(|decryption| decryption.cache_plaintext);

        let (segment_cache, plaintext_cache): (
            Arc<dyn SegmentCache>,
            Option<Arc<dyn SegmentCache>>,
        ) = match (cache_plaintext, self.segment_cache) {
            (true, Some(cache)) => (
                Arc::new(InitialReadSegmentCache {
                    initial: self.initial_read_segments,
                    fallback: Arc::new(NoOpSegmentCache),
                }),
                Some(Arc::new(InstrumentedSegmentCache::new(
                    PlaintextSegmentCache::new(cache),
                    metrics_registry.as_ref(),
                    self.labels.clone(),
                ))),
            ),
            (_, fallback) => (
                Arc::new(InstrumentedSegmentCache::new(
                    InitialReadSegmentCache {
                        initial: self.initial_read_segments,
                        fallback: fallback.unwrap_or_else(|| Arc::new(NoOpSegmentCache)),
                    },
                    metrics_registry.as_ref(),
                    self.labels.clone(),
                )),
                None,
            ),
        };

        let metrics = RequestMetrics::new(metrics_registry.as_ref(), self.labels);

        // Create a segment source backed by the VortexRead implementation.
        // Encrypted files wrap the outer `DecryptingSegmentSource` in `SharedSegmentSource`, so
        // only plaintext files need an inner `SharedSegmentSource` here.
        let file_source = FileSegmentSource::open(
            Arc::clone(footer.segment_map()),
            reader,
            self.session.handle(),
            metrics,
        );
        let segment_source: Arc<dyn SegmentSource> = if footer.file_encryption().is_some() {
            Arc::new(file_source)
        } else {
            Arc::new(SharedSegmentSource::new(file_source))
        };

        // Wrap up the segment source to first resolve segments from the initial read cache.
        let segment_source = Arc::new(SegmentCacheSourceAdapter::new(
            segment_cache,
            segment_source,
        ));

        VortexFile::from_open(
            footer,
            segment_source,
            self.session,
            resolver,
            plaintext_cache,
            self.cache_layout_reader,
        )
        .await
    }

    async fn read_footer(
        &self,
        read: &dyn VortexReadAt,
        resolver: &Arc<CipherResolver>,
    ) -> VortexResult<Footer> {
        // Fetch the file size and perform the initial read.
        let file_size = match self.file_size {
            None => read.size().await?,
            Some(file_size) => file_size,
        };
        let mut initial_read_size = self
            .initial_read_size
            // Make sure we read enough to cover the postscript
            .max(MAX_POSTSCRIPT_SIZE as usize + EOF_SIZE);
        if let Ok(file_size) = usize::try_from(file_size) {
            initial_read_size = initial_read_size.min(file_size);
        }

        let initial_offset = file_size - initial_read_size as u64;
        let initial_read: ByteBuffer = read
            .read_at(initial_offset, initial_read_size, Alignment::none())
            .await?
            .try_into_host()?
            .await?;

        if initial_read.len() != initial_read_size {
            vortex_bail!("Short initial read while opening file");
        }
        let mut deserializer = Footer::deserializer(initial_read, self.session.clone())
            .with_data_file()
            .with_resolver(Arc::clone(resolver))
            .with_size(file_size)
            .with_some_dtype(self.dtype.clone());

        let footer = loop {
            match deserializer.deserialize()? {
                DeserializeStep::NeedMoreData { offset, len } => {
                    let more_data = read
                        .read_at(offset, len, Alignment::none())
                        .await?
                        .try_into_host()?
                        .await?;
                    if more_data.len() != len {
                        vortex_bail!("Short read while extending file footer");
                    }
                    deserializer.prefix_data(more_data);
                }
                DeserializeStep::NeedKeys => deserializer.resolve_keys().await,
                DeserializeStep::NeedFileSize => unreachable!("We passed file_size above"),
                DeserializeStep::Done(footer) => break Ok::<_, VortexError>(footer),
            }
        }?;

        if self.cache_initial_read {
            // If the initial read happened to cover any segments, then we can populate the
            // segment cache
            let initial_offset = file_size - (deserializer.buffer().len() as u64);
            self.populate_initial_segments(initial_offset, deserializer.buffer(), &footer);
        }

        Ok(footer)
    }

    /// Populate segments in the cache that were covered by the initial read.
    fn populate_initial_segments(
        &self,
        initial_offset: u64,
        initial_read: &ByteBuffer,
        footer: &Footer,
    ) {
        let segments = footer.segment_map();
        let first_idx = segments.partition_point(|segment| segment.offset < initial_offset);

        let mut initial_read_segments = self.initial_read_segments.write();

        for (idx, segment) in segments.iter().enumerate().skip(first_idx) {
            let segment_id =
                SegmentId::from(u32::try_from(idx).vortex_expect("Invalid segment ID"));
            let offset =
                usize::try_from(segment.offset - initial_offset).vortex_expect("Invalid offset");
            let buffer = initial_read
                .slice_unaligned(offset..offset + (segment.length as usize))
                .aligned(segment.alignment);
            initial_read_segments.insert(segment_id, buffer);
        }
    }
}

#[cfg(feature = "object_store")]
impl VortexOpenOptions {
    pub async fn open_object_store(
        self,
        object_store: &Arc<dyn object_store::ObjectStore>,
        path: &str,
    ) -> VortexResult<VortexFile> {
        use vortex_io::object_store::ObjectStoreReadAt;

        let handle = self.session.handle();
        let allocator = self.session.allocator();
        let source = Arc::new(ObjectStoreReadAt::new_with_allocator(
            Arc::clone(object_store),
            path.into(),
            handle,
            allocator,
        ));
        self.open(source).await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use futures::future::BoxFuture;
    use vortex_array::IntoArray;
    use vortex_array::buffer::BufferHandle;
    use vortex_array::memory::DefaultHostAllocator;
    use vortex_array::memory::HostAllocator;
    use vortex_array::memory::MemorySessionExt;
    use vortex_array::memory::WritableHostBuffer;
    use vortex_buffer::Alignment;
    use vortex_buffer::Buffer;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::ByteBufferMut;
    use vortex_io::session::RuntimeSession;
    use vortex_layout::session::LayoutSession;

    use super::*;
    use crate::WriteOptionsSessionExt;
    use crate::encryption::EncryptionKey;
    use crate::encryption::FileEncryption;
    use crate::encryption::KeyConfig;

    #[derive(Clone)]
    // Define CountingRead struct
    struct CountingRead<R> {
        inner: R,
        total_read: Arc<AtomicUsize>,
        first_read_len: Arc<AtomicUsize>,
    }

    impl<R: VortexReadAt + Clone> VortexReadAt for CountingRead<R> {
        fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
            self.inner.size()
        }

        fn read_at(
            &self,
            offset: u64,
            length: usize,
            alignment: Alignment,
        ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
            self.total_read.fetch_add(length, Ordering::Relaxed);
            let _ = self.first_read_len.compare_exchange(
                0,
                length,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
            self.inner.read_at(offset, length, alignment)
        }

        fn concurrency(&self) -> usize {
            self.inner.concurrency()
        }
    }

    #[derive(Debug)]
    struct CountingAllocator {
        allocations: Arc<AtomicUsize>,
    }

    impl HostAllocator for CountingAllocator {
        fn allocate(&self, len: usize, alignment: Alignment) -> VortexResult<WritableHostBuffer> {
            self.allocations.fetch_add(1, Ordering::Relaxed);
            DefaultHostAllocator.allocate(len, alignment)
        }
    }

    #[tokio::test]
    async fn invalid_decryption_options_stop_after_the_initial_read() -> VortexResult<()> {
        let session = vortex_array::array_session()
            .with::<LayoutSession>()
            .with::<RuntimeSession>();
        crate::register_default_encodings(&session);
        let array = Buffer::from(vec![1i32, 2, 3]).into_array();
        let prefix = b"path".as_slice();
        for bound in [false, true] {
            // The key metadata occurs in both the postscript and the protected footer.
            let key = EncryptionKey::from([42; 32]);
            let mut encryption = FileEncryption::new(KeyConfig::new(key, vec![0u8; 40 * 1024]));
            if bound {
                encryption = encryption.with_aad_prefix(prefix);
            }
            let mut bytes = ByteBufferMut::empty();
            session
                .write_options()
                .with_encryption(encryption)
                .write(&mut bytes, array.to_array_stream())
                .await?;
            let read = CountingRead {
                inner: bytes.freeze(),
                total_read: Arc::default(),
                first_read_len: Arc::default(),
            };
            let lookups = Arc::new(AtomicUsize::new(0));
            let calls = Arc::clone(&lookups);
            let keys = FileDecryption::new(Arc::new(move |_: &[u8]| {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(EncryptionKey::from([42; 32]))
            }));
            let with_prefix = keys.clone().with_aad_prefix(prefix);
            let (valid, invalid) = if bound {
                (with_prefix, keys)
            } else {
                (keys, with_prefix)
            };

            for opts in [
                session.open_options(),
                session.open_options().with_decryption(invalid),
            ] {
                assert!(opts.open_read(read.clone()).await.is_err());
                assert_eq!(
                    read.total_read.swap(0, Ordering::Relaxed),
                    INITIAL_READ_SIZE
                );
                assert_eq!(lookups.load(Ordering::Relaxed), 0);
            }
            let file = session
                .open_options()
                .with_decryption(valid)
                .open_read(read.clone())
                .await?;
            assert_eq!(file.row_count(), 3);
            assert!(read.total_read.load(Ordering::Relaxed) > INITIAL_READ_SIZE);
            assert_eq!(lookups.load(Ordering::Relaxed), 1);
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_initial_read_size() {
        let session = vortex_array::array_session()
            .with::<LayoutSession>()
            .with::<RuntimeSession>();

        crate::register_default_encodings(&session);

        // Create a large file (> 1MB)
        let mut buf = ByteBufferMut::empty();

        // 1.5M integers -> ~6MB. We use a pattern to avoid Sequence encoding.
        let array = Buffer::from(
            (0i32..1_500_000)
                .map(|i| if i % 2 == 0 { i } else { -i })
                .collect::<Vec<i32>>(),
        )
        .into_array();

        session
            .write_options()
            .write(&mut buf, array.to_array_stream())
            .await
            .unwrap();

        let buffer = ByteBuffer::from(buf);
        assert!(
            buffer.len() > 1024 * 1024,
            "Buffer length is only {} bytes",
            buffer.len()
        );

        let total_read = Arc::new(AtomicUsize::new(0));
        let first_read_len = Arc::new(AtomicUsize::new(0));
        let reader = CountingRead {
            inner: buffer,
            total_read: Arc::clone(&total_read),
            first_read_len: Arc::clone(&first_read_len),
        };

        // Open the file
        let _file = session.open_options().open_read(reader).await.unwrap();

        // Assert that we read approximately the postscript size, not 1MB
        let first = first_read_len.load(Ordering::Relaxed);
        assert_eq!(
            first,
            MAX_POSTSCRIPT_SIZE as usize + EOF_SIZE,
            "Read exactly the postscript size"
        );
        let read = total_read.load(Ordering::Relaxed);
        assert!(read < 1024 * 1024, "Read {} bytes, expected < 1MB", read);
    }

    #[tokio::test]
    async fn initial_cache_respects_segment_alignment() -> VortexResult<()> {
        let session = vortex_array::array_session()
            .with::<LayoutSession>()
            .with::<RuntimeSession>();
        crate::register_default_encodings(&session);

        let mut bytes = ByteBufferMut::empty();
        let array = Buffer::from(vec![1i32, 2, 3]).into_array();
        let summary = session
            .write_options()
            .write(&mut bytes, array.to_array_stream())
            .await?;
        let footer = summary.footer();

        // The reader may return a 64-byte-aligned allocation starting at file offset 1.
        // An aligned data segment then begins at an unaligned offset within the read.
        let tail = ByteBuffer::copy_from_aligned(&bytes.as_slice()[1..], Alignment::new(64));
        let options = session.open_options();
        options.populate_initial_segments(1, &tail, footer);

        let segments = footer.segment_map();
        assert!(!segments.is_empty());
        let cached = options.initial_read_segments.read();
        for (idx, spec) in segments.iter().enumerate() {
            let actual = &cached[&SegmentId::try_from(idx)?];
            let start = usize::try_from(spec.offset)?;
            assert_eq!(
                actual.as_slice(),
                &bytes.as_slice()[start..start + spec.length as usize]
            );
            assert_eq!(actual.alignment(), spec.alignment);
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_initial_read_cache_can_be_disabled() -> VortexResult<()> {
        let session = vortex_array::array_session()
            .with::<LayoutSession>()
            .with::<RuntimeSession>();

        crate::register_default_encodings(&session);

        let mut buf = ByteBufferMut::empty();
        let array = Buffer::from((0i32..16).collect::<Vec<_>>()).into_array();
        session
            .write_options()
            .write(&mut buf, array.to_array_stream())
            .await?;
        let buffer = ByteBuffer::from(buf);

        let total_read = Arc::new(AtomicUsize::new(0));
        let file = session
            .open_options()
            .with_initial_read_size(buffer.len())
            .open_read(CountingRead {
                inner: buffer.clone(),
                total_read: Arc::clone(&total_read),
                first_read_len: Arc::new(AtomicUsize::new(0)),
            })
            .await?;
        assert!(!file.footer().segment_map().is_empty());
        let read_after_open = total_read.load(Ordering::Relaxed);
        file.segment_source().request(SegmentId::from(0)).await?;
        assert_eq!(total_read.load(Ordering::Relaxed), read_after_open);

        let total_read = Arc::new(AtomicUsize::new(0));
        let file = session
            .open_options()
            .with_initial_read_size(buffer.len())
            .with_initial_read_cache(false)
            .open_read(CountingRead {
                inner: buffer,
                total_read: Arc::clone(&total_read),
                first_read_len: Arc::new(AtomicUsize::new(0)),
            })
            .await?;
        let read_after_open = total_read.load(Ordering::Relaxed);
        file.segment_source().request(SegmentId::from(0)).await?;
        assert!(total_read.load(Ordering::Relaxed) > read_after_open);

        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn test_open_path_uses_memory_session_allocator() {
        let session = vortex_array::array_session()
            .with::<LayoutSession>()
            .with::<RuntimeSession>();

        crate::register_default_encodings(&session);

        let mut buf = ByteBufferMut::empty();
        let array = Buffer::from((0i32..16_384).collect::<Vec<i32>>()).into_array();
        session
            .write_options()
            .write(&mut buf, array.to_array_stream())
            .await
            .unwrap();

        let file_path = std::env::temp_dir().join(format!(
            "vortex-open-memory-session-{}.vx",
            std::process::id()
        ));
        std::fs::write(&file_path, ByteBuffer::from(buf).as_slice()).unwrap();

        let allocations = Arc::new(AtomicUsize::new(0));
        let session = session.with_allocator(Arc::new(CountingAllocator {
            allocations: Arc::clone(&allocations),
        }));

        let _file = session.open_options().open_path(&file_path).await.unwrap();
        std::fs::remove_file(&file_path).unwrap();

        assert!(
            allocations.load(Ordering::Relaxed) > 0,
            "expected at least one host allocation from MemorySession"
        );
    }
}
