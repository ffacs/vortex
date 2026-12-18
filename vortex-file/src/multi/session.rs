// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Session extension for multi-file scanning, providing a shared footer cache.

use std::any::Any;
use std::fmt;
use std::fmt::Debug;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;
use std::sync::Weak;

use vortex_io::filesystem::FileSystem;
use vortex_session::SessionExt;
use vortex_session::SessionVar;

use crate::encryption::EncryptionKey;
use crate::footer::Footer;

#[derive(Clone)]
struct DecryptionCacheKey {
    key: EncryptionKey,
    aad_prefix: Option<Arc<[u8]>>,
}

impl PartialEq for DecryptionCacheKey {
    fn eq(&self, other: &Self) -> bool {
        let lhs = self.key.as_bytes();
        let rhs = other.key.as_bytes();
        let key_eq = lhs.len() == rhs.len()
            && std::hint::black_box(
                lhs.iter()
                    .zip(rhs.iter())
                    .fold(0u8, |acc, (&a, &b)| acc | (a ^ b)),
            ) == 0;
        key_eq && self.aad_prefix == other.aad_prefix
    }
}

impl Eq for DecryptionCacheKey {}

impl Hash for DecryptionCacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key.as_bytes().hash(state);
        self.aad_prefix.hash(state);
    }
}

/// Retains the `ArcInner` control block of an explicit [`FileSystem`] so its allocation address
/// cannot be reused while cached entries exist, without keeping the `FileSystem` itself alive.
#[derive(Clone)]
struct FsScope(Weak<dyn FileSystem>);

impl PartialEq for FsScope {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::addr_eq(self.0.as_ptr(), other.0.as_ptr())
    }
}

impl Eq for FsScope {}

impl Hash for FsScope {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.0.as_ptr() as *const () as usize).hash(state);
    }
}

/// Identifies a cached footer entry by filesystem scope, listing path, optional reader URI, known
/// file size, and optional static decryption credentials.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct FooterCacheKey {
    fs: Option<FsScope>,
    path: String,
    uri: Option<Arc<str>>,
    file_size: Option<u64>,
    decryption: Option<DecryptionCacheKey>,
}

impl FooterCacheKey {
    pub(crate) fn plaintext(
        fs: Option<Weak<dyn FileSystem>>,
        path: &str,
        uri: Option<Arc<str>>,
        file_size: Option<u64>,
    ) -> Self {
        Self {
            fs: fs.map(FsScope),
            path: path.to_string(),
            uri,
            file_size,
            decryption: None,
        }
    }

    pub(crate) fn encrypted(
        fs: Option<Weak<dyn FileSystem>>,
        path: &str,
        uri: Option<Arc<str>>,
        file_size: Option<u64>,
        key: EncryptionKey,
        aad_prefix: Option<Arc<[u8]>>,
    ) -> Self {
        Self {
            fs: fs.map(FsScope),
            path: path.to_string(),
            uri,
            file_size,
            decryption: Some(DecryptionCacheKey { key, aad_prefix }),
        }
    }
}

/// Session state for multi-file scanning.
///
/// Provides a shared, in-memory footer cache so that repeated scans over the same immutable files
/// avoid redundant footer I/O. Cached entries assume that a file at a given filesystem, path, and
/// byte size is immutable for the lifetime of the session; replacing an object in place with
/// another object of the exact same byte size at the same path can retain the previously cached
/// footer. The cache is bounded by size and lives as long as the
/// [`VortexSession`](vortex_session::VortexSession).
///
/// # Future Work
///
/// Consider generalizing this cache into [`VortexOpenOptions`](crate::VortexOpenOptions) so
/// that single-file opens also benefit from session-level footer caching.
#[derive(Clone)]
pub struct MultiFileSession {
    footer_cache: moka::sync::Cache<FooterCacheKey, Footer>,
}

impl Default for MultiFileSession {
    fn default() -> Self {
        Self {
            footer_cache: moka::sync::Cache::builder()
                // Capacity and weigher are in KB
                .max_capacity(100 * 1024) // 100MB
                .weigher(|_k, footer: &Footer| {
                    footer
                        .approx_byte_size()
                        .and_then(|bytes| u32::try_from(bytes.div_ceil(1024).max(1)).ok())
                        .unwrap_or(10)
                })
                .build(),
        }
    }
}

impl Debug for MultiFileSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiFileSession")
            .field("footer_cache_entry_count", &self.footer_cache.entry_count())
            .finish()
    }
}

impl MultiFileSession {
    /// Retrieve a cached footer for the given cache key.
    pub(crate) fn get_cached(&self, key: &FooterCacheKey) -> Option<Footer> {
        self.footer_cache.get(key)
    }

    /// Store a footer under the given cache key.
    pub(crate) fn put_cached(&self, key: FooterCacheKey, footer: Footer) {
        self.footer_cache.insert(key, footer);
    }
}

impl SessionVar for MultiFileSession {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Extension trait for accessing the [`MultiFileSession`] from a session.
pub(super) trait MultiFileSessionExt: SessionExt {
    /// Returns a reference to the [`MultiFileSession`] state.
    fn multi_file(&self) -> &MultiFileSession {
        self.get::<MultiFileSession>()
    }
}

impl<S: SessionExt> MultiFileSessionExt for S {}
