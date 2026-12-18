// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Builder for constructing a [`MultiLayoutDataSource`] from multiple Vortex files.

mod session;

use std::sync::Arc;
use std::sync::Weak;

use async_trait::async_trait;
use futures::TryStreamExt;
use session::FooterCacheKey;
pub use session::MultiFileSession;
use session::MultiFileSessionExt;
use tracing::debug;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_io::filesystem::FileListing;
use vortex_io::filesystem::FileSystem;
use vortex_io::filesystem::FileSystemRef;
use vortex_layout::LayoutReaderRef;
use vortex_layout::scan::multi::LayoutReaderFactory;
use vortex_layout::scan::multi::MultiLayoutDataSource;
use vortex_scan::DataSource;
use vortex_session::VortexSession;

use crate::OpenOptionsSessionExt;
use crate::VortexFile;
use crate::VortexOpenOptions;

type PathOpenOptionsFn = dyn Fn(&str, VortexOpenOptions) -> VortexOpenOptions + Send + Sync;

/// A builder that discovers multiple Vortex files from glob patterns and constructs a
/// [`MultiLayoutDataSource`] to scan them as a single data source.
///
/// The primary interface is [`Self::with_glob`], which accepts a glob pattern and an optional
/// filesystem. For non-local filesystems (S3, GCS, etc.), callers must provide a [`FileSystemRef`].
/// For local files, pass `None` and a local filesystem will be created automatically.
///
/// # Examples
///
/// ```ignore
/// // Local files — filesystem is auto-created:
/// let ds = MultiFileDataSource::new(session)
///     .with_glob("/data/warehouse/*.vortex", None)
///     .build()
///     .await?;
///
/// // S3 — caller provides the filesystem:
/// let ds = MultiFileDataSource::new(session)
///     .with_glob("prefix/*.vortex", Some(s3_fs))
///     .build()
///     .await?;
///
/// // Mixed filesystems — multiple globs with different filesystems:
/// let ds = MultiFileDataSource::new(session)
///     .with_glob("bucket-a/*.vortex", Some(s3_fs.clone()))
///     .with_glob("bucket-b/*.vortex", Some(s3_fs))
///     .with_glob("gcs-bucket/*.vortex", Some(gcs_fs))
///     .build()
///     .await?;
/// ```
pub struct MultiFileDataSource {
    session: VortexSession,
    /// List of (glob, optional filesystem) pairs to resolve.
    /// When the filesystem is None, a local filesystem will be created in build().
    glob_sources: Vec<(String, Option<FileSystemRef>)>,
    open_options_fn: Arc<PathOpenOptionsFn>,
}

impl MultiFileDataSource {
    /// Create a new [`MultiFileDataSource`] builder.
    pub fn new(session: VortexSession) -> Self {
        Self {
            session,
            glob_sources: Vec::new(),
            open_options_fn: Arc::new(|_, opts| opts),
        }
    }

    /// Add a path glob for file discovery.
    ///
    /// The glob path should be relative to the filesystem's base URL. Pass `None` for the
    /// filesystem to use the local filesystem (auto-created in [`Self::build`]).
    ///
    /// Relative paths are resolved against the process working directory.
    pub fn with_glob(mut self, glob: impl Into<String>, fs: Option<FileSystemRef>) -> Self {
        let glob = glob.into();
        let glob = if fs.is_none() && std::path::Path::new(&glob).is_relative() {
            std::env::current_dir()
                .map(|cwd| cwd.join(&glob).to_string_lossy().into_owned())
                .unwrap_or(glob)
                .trim_start_matches('/')
                .to_string()
        } else {
            glob.trim_start_matches('/').to_string()
        };
        self.glob_sources.push((glob, fs));
        self
    }

    /// Customize [`VortexOpenOptions`] applied to each file.
    ///
    /// Use this to configure segment caches, metrics registries, decryption, or other per-file
    /// options. This replaces any callback previously configured by [`Self::with_open_options`] or
    /// [`Self::with_open_options_for_path`]. Returning options with an explicit
    /// [`VortexOpenOptions::with_footer`] or [`VortexOpenOptions::with_dtype`] bypasses the
    /// session footer cache.
    pub fn with_open_options(
        self,
        f: impl Fn(VortexOpenOptions) -> VortexOpenOptions + Send + Sync + 'static,
    ) -> Self {
        self.with_open_options_for_path(move |_, opts| f(opts))
    }

    /// Customize [`VortexOpenOptions`] applied to each resolved file path.
    ///
    /// Use this when per-file options depend on which file is being opened, such as per-file
    /// encryption keys or AAD prefixes. The `&str` argument is the filesystem listing path
    /// ([`FileListing::path`], which is relative to any prefix configured via
    /// `FileSystem::with_prefix`).
    ///
    /// This replaces any callback previously configured by [`Self::with_open_options`] or
    /// [`Self::with_open_options_for_path`]; combine shared and path-specific options in a single
    /// callback.
    pub fn with_open_options_for_path(
        mut self,
        f: impl Fn(&str, VortexOpenOptions) -> VortexOpenOptions + Send + Sync + 'static,
    ) -> Self {
        self.open_options_fn = Arc::new(f);
        self
    }

    /// Build the [`DataSource`].
    ///
    /// Discovers files via glob, opens the first file eagerly to determine the schema,
    /// and creates lazy factories for the remaining files.
    pub async fn build(self) -> VortexResult<MultiLayoutDataSource> {
        if self.glob_sources.is_empty() {
            vortex_bail!("MultiFileDataSource requires at least one glob pattern");
        }

        // Create local filesystem lazily if needed (only if any glob lacks a filesystem).
        let local_fs: Option<FileSystemRef> = self
            .glob_sources
            .iter()
            .any(|(_, fs)| fs.is_none())
            .then(|| create_local_filesystem(&self.session))
            .transpose()?;

        struct ResolvedFile {
            file: FileListing,
            fs: FileSystemRef,
            cache_fs: Option<Weak<dyn FileSystem>>,
        }

        // Collect files from all glob sources, retaining weak identity for explicit filesystems so
        // independent object stores sharing a relative path cannot alias cached footers.
        let mut all_files: Vec<ResolvedFile> = Vec::new();
        for (glob, maybe_fs) in &self.glob_sources {
            let cache_fs = maybe_fs.as_ref().map(Arc::downgrade);
            // Use the provided filesystem, or fall back to the local filesystem.
            // We know local_fs is Some when maybe_fs is None (by construction above).
            let fs = maybe_fs
                .as_ref()
                .or(local_fs.as_ref())
                .map(Arc::clone)
                .unwrap_or_else(|| {
                    unreachable!("local_fs is set when any glob lacks a filesystem")
                });
            let files: Vec<FileListing> = fs.glob(glob)?.try_collect().await?;
            for file in files {
                all_files.push(ResolvedFile {
                    file,
                    fs: Arc::clone(&fs),
                    cache_fs: cache_fs.clone(),
                });
            }
        }

        if all_files.is_empty() {
            let globs: Vec<_> = self.glob_sources.iter().map(|(g, _)| g.as_str()).collect();
            vortex_bail!("No files matched the glob pattern(s): {:?}", globs);
        }

        let file_count = all_files.len();
        let globs: Vec<_> = self.glob_sources.iter().map(|(g, _)| g.as_str()).collect();
        debug!(file_count, glob = ?globs, "discovered files");

        // Open first file eagerly for dtype.
        let first = &all_files[0];
        let open_fn = self.open_options_fn.as_ref();
        let first_file = open_file(
            &first.fs,
            first.cache_fs.clone(),
            &first.file,
            &self.session,
            open_fn,
        )
        .await?;
        let first_reader = first_file.layout_reader()?;

        let factories: Vec<Arc<dyn LayoutReaderFactory>> = all_files[1..]
            .iter()
            .map(|entry| {
                Arc::new(VortexFileReaderFactory {
                    fs: Arc::clone(&entry.fs),
                    cache_fs: entry.cache_fs.clone(),
                    file: entry.file.clone(),
                    session: self.session.clone(),
                    open_options_fn: Arc::clone(&self.open_options_fn),
                }) as Arc<dyn LayoutReaderFactory>
            })
            .collect();

        let inner = MultiLayoutDataSource::new_with_first(first_reader, factories, &self.session);

        debug!(file_count, dtype = %inner.dtype(), "built MultiFileDataSource");

        Ok(inner)
    }
}

/// Creates a local filesystem backed by `object_store::local::LocalFileSystem`.
// TODO(ngates): create a native file system without an object_store dependency.
//  Turns out it's not a trivial change because we have always used object_store with its own
//  coalescing and concurrency configs, so we need to re-tune for local disk.
#[cfg(feature = "object_store")]
fn create_local_filesystem(session: &VortexSession) -> VortexResult<FileSystemRef> {
    use vortex_io::object_store::ObjectStoreFileSystem;
    use vortex_io::session::RuntimeSessionExt;

    let store = Arc::new(object_store::local::LocalFileSystem::default());
    let fs: FileSystemRef = Arc::new(ObjectStoreFileSystem::new(store, session.handle()));
    Ok(fs)
}

#[cfg(not(feature = "object_store"))]
fn create_local_filesystem(_session: &VortexSession) -> VortexResult<FileSystemRef> {
    vortex_bail!(
        "The 'object_store' feature is required for automatic local filesystem creation. \
             Either enable the feature or provide a filesystem via .with_filesystem()."
    );
}

/// Open a single Vortex file, checking the session's footer cache.
async fn open_file(
    fs: &FileSystemRef,
    cache_fs: Option<Weak<dyn FileSystem>>,
    file: &FileListing,
    session: &VortexSession,
    open_options_fn: &PathOpenOptionsFn,
) -> VortexResult<VortexFile> {
    tracing::trace!(path = %file.path, "opening vortex file");

    // Open the reader first so we can retain both the filesystem listing path and any reader
    // URI (which includes prefixes added by `FileSystemExt::with_prefix`) in the cache key.
    // `VortexReadAt::uri` is an optional logging hint with no uniqueness guarantee on its own, so
    // `file.path` is always included alongside it.
    let source = fs.open_read(&file.path).await?;
    let source_uri = source.uri().cloned();

    let mut options = open_options_fn(&file.path, session.open_options());
    if let Some(size) = file.size {
        options = options.with_file_size(size);
    }

    // Do not override or cache footers when the caller explicitly supplied a footer or external DType.
    if options.has_external_schema_or_footer() {
        return options.open(source).await;
    }

    let cache_key = match options.decryption() {
        None => FooterCacheKey::plaintext(cache_fs, &file.path, source_uri, file.size),
        Some(decryption) => match decryption.static_key() {
            Some(static_key) => FooterCacheKey::encrypted(
                cache_fs,
                &file.path,
                source_uri,
                file.size,
                static_key.clone(),
                decryption.aad_prefix.clone(),
            ),
            // Dynamic KeyRetrievers may enforce per-request access control or KMS rotation.
            None => return options.open(source).await,
        },
    };
    let is_encrypted_key = options.decryption().is_some();

    if let Some(footer) = session.multi_file().get_cached(&cache_key) {
        return options.with_footer(footer).open(source).await;
    }

    let vortex_file = options.open(source).await?;
    if is_encrypted_key == vortex_file.footer().file_encryption().is_some() {
        session
            .multi_file()
            .put_cached(cache_key, vortex_file.footer().clone());
    }
    Ok(vortex_file)
}

/// A [`LayoutReaderFactory`] that lazily opens a single Vortex file and returns its layout reader.
struct VortexFileReaderFactory {
    fs: FileSystemRef,
    cache_fs: Option<Weak<dyn FileSystem>>,
    file: FileListing,
    session: VortexSession,
    open_options_fn: Arc<PathOpenOptionsFn>,
}

#[async_trait]
impl LayoutReaderFactory for VortexFileReaderFactory {
    async fn open(&self) -> VortexResult<Option<LayoutReaderRef>> {
        let file = open_file(
            &self.fs,
            self.cache_fs.clone(),
            &self.file,
            &self.session,
            self.open_options_fn.as_ref(),
        )
        .await?;

        Ok(Some(file.layout_reader()?))
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use async_trait::async_trait;
    use futures::TryStreamExt;
    use futures::future::BoxFuture;
    use futures::stream;
    use futures::stream::BoxStream;
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::buffer::BufferHandle;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::expr::get_item;
    use vortex_array::expr::gt;
    use vortex_array::expr::lit;
    use vortex_array::expr::root;
    use vortex_array::expr::stats::Stat;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::ByteBufferMut;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_error::vortex_err;
    use vortex_io::VortexReadAt;
    use vortex_io::filesystem::FileListing;
    use vortex_io::filesystem::FileSystem;
    use vortex_io::session::RuntimeSession;
    use vortex_layout::session::LayoutSession;
    use vortex_scan::DataSource;
    use vortex_scan::ScanRequest;
    use vortex_session::VortexSession;
    use vortex_utils::aliases::hash_map::HashMap;

    use super::FooterCacheKey;
    use super::MultiFileDataSource;
    use super::MultiFileSession;
    use super::MultiFileSessionExt;
    use crate::Footer;
    use crate::WriteOptionsSessionExt;
    use crate::encryption::EncryptionKey;
    use crate::encryption::FileDecryption;
    use crate::encryption::FileEncryption;
    use crate::encryption::KeyConfig;

    #[derive(Clone)]
    struct CountingBuffer {
        inner: ByteBuffer,
        reads: Arc<AtomicUsize>,
        uri: Option<Arc<str>>,
    }

    impl VortexReadAt for CountingBuffer {
        fn uri(&self) -> Option<&Arc<str>> {
            self.uri.as_ref()
        }

        fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
            self.inner.size()
        }

        fn read_at(
            &self,
            offset: u64,
            length: usize,
            alignment: Alignment,
        ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.inner.read_at(offset, length, alignment)
        }

        fn concurrency(&self) -> usize {
            self.inner.concurrency()
        }
    }

    #[derive(Debug)]
    struct MapFs {
        files: parking_lot::RwLock<HashMap<String, ByteBuffer>>,
        reads: Arc<AtomicUsize>,
        shared_uri: Option<Arc<str>>,
    }

    impl MapFs {
        fn with_files(
            files: HashMap<String, ByteBuffer>,
        ) -> (Arc<dyn FileSystem>, Arc<AtomicUsize>) {
            let reads = Arc::new(AtomicUsize::new(0));
            (
                Arc::new(Self {
                    files: parking_lot::RwLock::new(files),
                    reads: Arc::clone(&reads),
                    shared_uri: None,
                }),
                reads,
            )
        }

        fn with_shared_uri(files: HashMap<String, ByteBuffer>, uri: &str) -> Arc<dyn FileSystem> {
            Arc::new(Self {
                files: parking_lot::RwLock::new(files),
                reads: Arc::new(AtomicUsize::new(0)),
                shared_uri: Some(Arc::from(uri)),
            })
        }

        fn single(path: &str, bytes: ByteBuffer) -> (Arc<dyn FileSystem>, Arc<AtomicUsize>) {
            Self::with_files(HashMap::from_iter([(path.to_string(), bytes)]))
        }
    }

    #[async_trait]
    impl FileSystem for MapFs {
        fn list(&self, _prefix: &str) -> BoxStream<'_, VortexResult<FileListing>> {
            let mut entries: Vec<_> = self
                .files
                .read()
                .iter()
                .map(|(path, buf)| {
                    Ok(FileListing {
                        path: path.clone(),
                        size: Some(buf.len() as u64),
                    })
                })
                .collect();
            entries.sort_by(|a, b| a.as_ref().unwrap().path.cmp(&b.as_ref().unwrap().path));
            Box::pin(stream::iter(entries))
        }

        async fn head(&self, path: &str) -> VortexResult<Option<FileListing>> {
            Ok(self.files.read().get(path).map(|buf| FileListing {
                path: path.to_string(),
                size: Some(buf.len() as u64),
            }))
        }

        async fn open_read(&self, path: &str) -> VortexResult<Arc<dyn VortexReadAt>> {
            let buf = self
                .files
                .read()
                .get(path)
                .cloned()
                .ok_or_else(|| vortex_err!("Missing test file {path}"))?;
            Ok(Arc::new(CountingBuffer {
                inner: buf,
                reads: Arc::clone(&self.reads),
                uri: self.shared_uri.clone(),
            }))
        }

        async fn delete(&self, _path: &str) -> VortexResult<()> {
            vortex_bail!("Read-only test file")
        }
    }

    fn test_session() -> VortexSession {
        let session = vortex_array::array_session()
            .with::<LayoutSession>()
            .with::<RuntimeSession>()
            .with::<MultiFileSession>();
        crate::register_default_encodings(&session);
        session
    }

    async fn write_i32_file(
        session: &VortexSession,
        range: Range<i32>,
        encryption: Option<FileEncryption>,
        exclude_dtype: bool,
    ) -> VortexResult<(ByteBuffer, Footer)> {
        let mut opts = session.write_options();
        if let Some(encryption) = encryption {
            opts = opts.with_encryption(encryption);
        }
        if exclude_dtype {
            opts = opts.exclude_dtype();
        }
        let mut bytes = ByteBufferMut::empty();
        let arr = PrimitiveArray::from_iter(range).into_array();
        let summary = opts.write(&mut bytes, arr.to_array_stream()).await?;
        Ok((bytes.freeze(), summary.footer().clone()))
    }

    async fn collect_scan(ds: &dyn DataSource, req: ScanRequest) -> VortexResult<ArrayRef> {
        let dtype = ds.dtype().clone();
        let partitions: Vec<_> = ds.scan(req).await?.partitions().try_collect().await?;
        let mut chunks = Vec::new();
        for part in partitions {
            let arrs: Vec<_> = part.execute()?.try_collect().await?;
            chunks.extend(arrs);
        }
        Ok(ChunkedArray::try_new(chunks, dtype)?.into_array())
    }

    #[rstest]
    #[case::reopen_encrypted(true)]
    #[case::cached_plaintext_in_mixed_mode(false)]
    #[tokio::test]
    async fn decryption_isolates_the_session_footer_cache(
        #[case] encrypted: bool,
    ) -> VortexResult<()> {
        let session = test_session();
        let key = EncryptionKey::from([42; 32]);
        let (enc, decryption) = if encrypted {
            (
                Some(FileEncryption::new(KeyConfig::new(
                    key.clone(),
                    b"k1".as_slice(),
                ))),
                FileDecryption::new(Arc::new(key.clone())),
            )
        } else {
            (
                None,
                FileDecryption::new(Arc::new(key.clone())).with_plaintext_files_allowed(),
            )
        };
        let (bytes, _) = write_i32_file(&session, 1..4, enc, false).await?;
        let size = Some(bytes.len() as u64);
        let path = "test.vortex";
        let (fs, reads) = MapFs::single(path, bytes);
        let source =
            || MultiFileDataSource::new(session.clone()).with_glob(path, Some(Arc::clone(&fs)));

        if !encrypted {
            let _plain = source().build().await?;
            assert!(reads.swap(0, Ordering::Relaxed) > 0);
        }
        let plain_key = FooterCacheKey::plaintext(Some(Arc::downgrade(&fs)), path, None, size);
        let cached_plain = session.multi_file().get_cached(&plain_key);
        assert_eq!(cached_plain.is_some(), !encrypted);

        for pass in 0..2 {
            let keys = decryption.clone();
            let _source = source()
                .with_open_options(move |opts| opts.with_decryption(keys.clone()))
                .build()
                .await?;
            let pass_reads = reads.swap(0, Ordering::Relaxed);
            if encrypted && pass == 1 {
                // Static-key cache hit on the second open skips footer I/O completely.
                assert_eq!(pass_reads, 0);
            } else {
                assert!(pass_reads > 0);
            }
        }
        let encrypted_key =
            FooterCacheKey::encrypted(Some(Arc::downgrade(&fs)), path, None, size, key, None);
        assert_eq!(
            session.multi_file().get_cached(&encrypted_key).is_some(),
            encrypted
        );
        let after = session.multi_file().get_cached(&plain_key);
        match (cached_plain, after) {
            (None, None) => {}
            (Some(before), Some(after)) => assert!(Arc::ptr_eq(before.layout(), after.layout())),
            _ => vortex_bail!("Opening with decryption changed the plaintext footer cache"),
        }
        if encrypted {
            let wrong_key = FileDecryption::new(Arc::new(EncryptionKey::from([99; 32])));
            assert!(
                source()
                    .with_open_options(move |opts| opts.with_decryption(wrong_key.clone()))
                    .build()
                    .await
                    .is_err()
            );
            let lookups = Arc::new(AtomicUsize::new(0));
            for expected in 1..=2 {
                let hits = Arc::clone(&lookups);
                let dynamic = FileDecryption::new(Arc::new(move |_: &[u8]| {
                    hits.fetch_add(1, Ordering::Relaxed);
                    Ok(EncryptionKey::from([42; 32]))
                }));
                let _source = source()
                    .with_open_options(move |opts| opts.with_decryption(dynamic.clone()))
                    .build()
                    .await?;
                assert_eq!(lookups.load(Ordering::Relaxed), expected);
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn distinct_filesystems_do_not_alias_cached_footers_or_prune_matching_rows()
    -> VortexResult<()> {
        let session = test_session();
        let key = EncryptionKey::from([21; 32]);
        let write_struct = |range: Range<i32>| {
            let session = session.clone();
            let key = key.clone();
            async move {
                let st = StructArray::from_fields(&[(
                    "x",
                    PrimitiveArray::from_iter(range).into_array(),
                )])?
                .into_array();
                let mut bytes = ByteBufferMut::empty();
                session
                    .write_options()
                    .with_file_statistics(vec![Stat::Min, Stat::Max])
                    .with_encryption(FileEncryption::new(KeyConfig::new(key, b"k".as_slice())))
                    .write(&mut bytes, st.to_array_stream())
                    .await?;
                VortexResult::Ok((st, bytes.freeze()))
            }
        };

        // 1. Distinct filesystems sharing `"part.vortex"` and equal byte size (`32..42` vs `64..74`)
        //    must not alias cached footers.
        let (_, bytes_a) = write_struct(32..42).await?;
        let (expected_b_eq, bytes_b_eq) = write_struct(64..74).await?;
        let (expected_b_lg, bytes_b_lg) = write_struct(64..1064).await?;
        assert_eq!(bytes_a.len(), bytes_b_eq.len());
        assert_ne!(bytes_a.len(), bytes_b_lg.len());

        let mutable_a = Arc::new(MapFs {
            files: parking_lot::RwLock::new(HashMap::from_iter([(
                "part.vortex".to_string(),
                bytes_a.clone(),
            )])),
            reads: Arc::new(AtomicUsize::new(0)),
            shared_uri: Some(Arc::from("part.vortex")),
        });
        let store_a: Arc<dyn FileSystem> = Arc::clone(&mutable_a) as Arc<dyn FileSystem>;
        let dec = FileDecryption::new(Arc::new(key));
        let filter_gt_50 = || ScanRequest {
            filter: Some(gt(get_item("x", root()), lit(50i32))),
            ordered: true,
            ..Default::default()
        };

        let _warm_a = MultiFileDataSource::new(session.clone())
            .with_glob("part.vortex", Some(Arc::clone(&store_a)))
            .with_open_options({
                let dec = dec.clone();
                move |opts| opts.with_decryption(dec.clone())
            })
            .build()
            .await?;

        let (store_b, _) = MapFs::single("part.vortex", bytes_b_eq.clone());
        let ds_b = MultiFileDataSource::new(session.clone())
            .with_glob("part.vortex", Some(store_b))
            .with_open_options({
                let dec = dec.clone();
                move |opts| opts.with_decryption(dec.clone())
            })
            .build()
            .await?;
        assert_arrays_eq!(collect_scan(&ds_b, filter_gt_50()).await?, expected_b_eq);

        // 2. Same filesystem instance + same path + same URI, replaced by a file of different size:
        //    `file_size` in `FooterCacheKey` must isolate the new footer.
        mutable_a
            .files
            .write()
            .insert("part.vortex".to_string(), bytes_b_lg);
        let ds_resized = MultiFileDataSource::new(session.clone())
            .with_glob("part.vortex", Some(store_a))
            .with_open_options({
                let dec = dec.clone();
                move |opts| opts.with_decryption(dec.clone())
            })
            .build()
            .await?;
        assert_arrays_eq!(
            collect_scan(&ds_resized, filter_gt_50()).await?,
            expected_b_lg
        );

        // 3. Same filesystem instance serving two equal-sized paths (`a/part.vortex` vs
        //    `b/part.vortex`) whose `VortexReadAt::uri()` returns the same non-unique logging
        //    string: retaining `file.path` in `FooterCacheKey` prevents cross-path aliasing.
        let shared_uri_fs = MapFs::with_shared_uri(
            HashMap::from_iter([
                ("a/part.vortex".to_string(), bytes_a),
                ("b/part.vortex".to_string(), bytes_b_eq),
            ]),
            "part.vortex",
        );
        let ds_same_fs = MultiFileDataSource::new(session)
            .with_glob("*/*.vortex", Some(shared_uri_fs))
            .with_open_options(move |opts| opts.with_decryption(dec.clone()))
            .build()
            .await?;
        assert_arrays_eq!(
            collect_scan(&ds_same_fs, filter_gt_50()).await?,
            expected_b_eq
        );
        Ok(())
    }

    #[tokio::test]
    async fn per_path_open_options_bind_each_file_to_its_aad_prefix_and_replace_callbacks()
    -> VortexResult<()> {
        let session = test_session();
        let key = EncryptionKey::from([7; 32]);
        let wrong = FileDecryption::new(Arc::new(EncryptionKey::from([8; 32])));
        let mut files = HashMap::default();
        for (path, start) in [("part-a.vortex", 0i32), ("part-b.vortex", 3i32)] {
            let enc = FileEncryption::new(KeyConfig::new(key.clone(), b"k".as_slice()))
                .with_aad_prefix(path.as_bytes());
            let (bytes, _) = write_i32_file(&session, start..start + 3, Some(enc), false).await?;
            files.insert(path.to_string(), bytes);
        }
        let (fs, _) = MapFs::with_files(files);

        // Later `with_open_options_for_path` replaces an earlier `with_open_options` callback
        // without ever invoking the superseded closure...
        let superseded_first = Arc::new(AtomicUsize::new(0));
        let ds = MultiFileDataSource::new(session.clone())
            .with_glob("*.vortex", Some(Arc::clone(&fs)))
            .with_open_options({
                let wrong = wrong.clone();
                let superseded_first = Arc::clone(&superseded_first);
                move |opts| {
                    superseded_first.fetch_add(1, Ordering::SeqCst);
                    opts.with_decryption(wrong.clone())
                }
            })
            .with_open_options_for_path({
                let key = key.clone();
                move |path, opts| {
                    let decryption =
                        FileDecryption::new(Arc::new(key.clone())).with_aad_prefix(path.as_bytes());
                    opts.with_decryption(decryption)
                }
            })
            .build()
            .await?;
        let actual = collect_scan(
            &ds,
            ScanRequest {
                ordered: true,
                ..Default::default()
            },
        )
        .await?;
        assert_arrays_eq!(actual, PrimitiveArray::from_iter(0i32..6).into_array());
        assert_eq!(superseded_first.load(Ordering::SeqCst), 0);

        // ...and vice versa (`with_open_options` replaces `with_open_options_for_path`).
        let superseded_second = Arc::new(AtomicUsize::new(0));
        assert!(
            MultiFileDataSource::new(session)
                .with_glob("*.vortex", Some(fs))
                .with_open_options_for_path({
                    let superseded_second = Arc::clone(&superseded_second);
                    move |path, opts| {
                        superseded_second.fetch_add(1, Ordering::SeqCst);
                        let decryption = FileDecryption::new(Arc::new(key.clone()))
                            .with_aad_prefix(path.as_bytes());
                        opts.with_decryption(decryption)
                    }
                })
                .with_open_options(move |opts| opts.with_decryption(wrong.clone()))
                .build()
                .await
                .is_err()
        );
        assert_eq!(superseded_second.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[tokio::test]
    async fn multi_file_cache_skips_explicit_footer() -> VortexResult<()> {
        let session = test_session();
        let right_key = EncryptionKey::from([9; 32]);
        let wrong_dec = FileDecryption::new(Arc::new(EncryptionKey::from([10; 32])));
        let enc = FileEncryption::new(KeyConfig::new(right_key, b"k".as_slice()));
        let (bytes, footer) = write_i32_file(&session, 0..8, Some(enc), false).await?;
        let (fs, _) = MapFs::single("enc.vortex", bytes);

        let _ds = MultiFileDataSource::new(session.clone())
            .with_glob("enc.vortex", Some(Arc::clone(&fs)))
            .with_open_options({
                let wrong_dec = wrong_dec.clone();
                move |opts| {
                    opts.with_footer(footer.clone())
                        .with_decryption(wrong_dec.clone())
                }
            })
            .build()
            .await?;

        assert!(
            MultiFileDataSource::new(session)
                .with_glob("enc.vortex", Some(fs))
                .with_open_options(move |opts| opts.with_decryption(wrong_dec.clone()))
                .build()
                .await
                .is_err()
        );
        Ok(())
    }

    #[tokio::test]
    async fn multi_file_cache_skips_external_dtype() -> VortexResult<()> {
        let session = test_session();
        let key = EncryptionKey::from([9; 32]);
        let dec = FileDecryption::new(Arc::new(key.clone()));
        let enc = FileEncryption::new(KeyConfig::new(key, b"k".as_slice()));
        let (bytes, _) = write_i32_file(&session, 0..8, Some(enc), true).await?;
        let (fs, _) = MapFs::single("typed.vortex", bytes);

        for ptype in [PType::I32, PType::U32] {
            let expected = DType::Primitive(ptype, Nullability::NonNullable);
            let dec = dec.clone();
            let dtype = expected.clone();
            let ds = MultiFileDataSource::new(session.clone())
                .with_glob("typed.vortex", Some(Arc::clone(&fs)))
                .with_open_options(move |opts| {
                    opts.with_dtype(dtype.clone()).with_decryption(dec.clone())
                })
                .build()
                .await?;
            assert_eq!(ds.dtype(), &expected);
        }

        assert!(
            MultiFileDataSource::new(session)
                .with_glob("typed.vortex", Some(fs))
                .with_open_options(move |opts| opts.with_decryption(dec.clone()))
                .build()
                .await
                .is_err()
        );
        Ok(())
    }
}
