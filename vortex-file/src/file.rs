// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! This module defines the [`VortexFile`] struct, which represents a Vortex file on disk or in memory.
//!
//! The `VortexFile` provides methods for accessing file metadata, creating segment sources for reading
//! data from the file, and initiating scans to read the file's contents into memory as Vortex arrays.

use std::ops::Range;
use std::sync::Arc;
use std::sync::OnceLock;

use itertools::Itertools;
use vortex_array::ArrayRef;
use vortex_array::Columnar;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Field;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::FieldPathSet;
use vortex_array::expr::Expression;
use vortex_array::expr::pruning::checked_pruning_expr;
use vortex_array::scalar_fn::internal::row_count::substitute_row_count;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_layout::LayoutReader;
use vortex_layout::LayoutReaderContext;
use vortex_layout::scan::layout::LayoutReaderDataSource;
use vortex_layout::scan::scan_builder::ScanBuilder;
use vortex_layout::scan::split_by::SplitBy;
use vortex_layout::segments::SegmentCache;
use vortex_layout::segments::SegmentSource;
use vortex_scan::DataSourceRef;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use crate::FileStatistics;
use crate::encryption::CipherResolver;
use crate::encryption::encrypted_reader_context;
use crate::footer::Footer;
use crate::pruning::extract_relevant_file_stats_as_struct_row;
use crate::segments::decrypt::decrypting_segment_source;
use crate::v2::FileStatsLayoutReader;

/// Represents a Vortex file, providing access to its metadata and content.
///
/// A `VortexFile` is created by opening a Vortex file using [`VortexOpenOptions`](crate::VortexOpenOptions).
/// It provides methods for accessing file metadata (such as row count, data type, and statistics)
/// and for initiating scans to read the file's contents.
#[derive(Clone)]
pub struct VortexFile {
    /// The footer of the Vortex file, containing metadata and layout information.
    footer: Footer,
    /// The segment source used to read segments from this file.
    segment_source: Arc<dyn SegmentSource>,
    /// The Vortex session used to open this file.
    session: VortexSession,
    /// Reader context carrying encryption authorization for opened encrypted files.
    reader_context: LayoutReaderContext,
    /// None if LayoutReader caching is turned off
    layout_reader_cache: Option<OnceLock<Arc<dyn LayoutReader>>>,
}

impl VortexFile {
    /// Creates a new `VortexFile` from the given footer, segment source, and session.
    pub fn new(
        footer: Footer,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
    ) -> Self {
        Self {
            footer,
            segment_source,
            session,
            reader_context: LayoutReaderContext::default(),
            layout_reader_cache: None,
        }
    }

    pub(crate) async fn from_open(
        footer: Footer,
        source: Arc<dyn SegmentSource>,
        session: VortexSession,
        resolver: Arc<CipherResolver>,
        plaintext_cache: Option<Arc<dyn SegmentCache>>,
        cache_layout_reader: bool,
    ) -> VortexResult<Self> {
        let file = match footer.file_encryption() {
            None => {
                if let Some(decryption) = resolver.decryption() {
                    decryption.check_plaintext_file()?;
                }
                Self::new(footer, source, session)
            }
            Some(spec) => {
                let cipher = resolver
                    .cipher(spec)
                    .await?
                    .ok_or_else(|| vortex_err!("Missing file encryption key"))?;
                let segment_source =
                    decrypting_segment_source(source, cipher, &footer, plaintext_cache)?;
                let reader_context = encrypted_reader_context(&segment_source);
                Self {
                    footer,
                    segment_source,
                    session,
                    reader_context,
                    layout_reader_cache: None,
                }
            }
        };
        Ok(if cache_layout_reader {
            file.with_caching()
        } else {
            file
        })
    }

    /// Enable layout reader caching
    pub fn with_caching(self) -> Self {
        Self {
            layout_reader_cache: Some(OnceLock::new()),
            ..self
        }
    }

    /// Returns a reference to the file's footer, which contains metadata and layout information.
    pub fn footer(&self) -> &Footer {
        &self.footer
    }

    /// Returns the number of rows in the file.
    pub fn row_count(&self) -> u64 {
        self.footer.row_count()
    }

    /// Returns the data type of the file's contents.
    pub fn dtype(&self) -> &DType {
        self.footer.dtype()
    }

    /// Returns the file's statistics, if available.
    ///
    /// Statistics can be used for query optimization and data exploration.
    pub fn file_stats(&self) -> Option<&FileStatistics> {
        self.footer.statistics()
    }

    /// Create a new segment source for reading from the file.
    ///
    /// This may spawn a background I/O driver that will exit when the returned segment source
    /// is dropped.
    pub fn segment_source(&self) -> Arc<dyn SegmentSource> {
        Arc::clone(&self.segment_source)
    }

    /// Returns a reference to the Vortex session used to open this file.
    pub fn session(&self) -> &VortexSession {
        &self.session
    }

    fn build_layout_reader(&self) -> VortexResult<Arc<dyn LayoutReader>> {
        let root_reader = self.footer.layout().new_reader(
            "".into(),
            Arc::clone(&self.segment_source),
            &self.session,
            &self.reader_context,
        )?;
        Ok(if let Some(stats) = self.footer.statistics().cloned() {
            Arc::new(FileStatsLayoutReader::new(
                root_reader,
                stats,
                self.session.clone(),
            ))
        } else {
            root_reader
        })
    }

    /// Create a new layout reader for the file.
    ///
    /// Wraps the root layout in a [`FileStatsLayoutReader`] if file stats are available.
    pub fn layout_reader(&self) -> VortexResult<Arc<dyn LayoutReader>> {
        match &self.layout_reader_cache {
            None => self.build_layout_reader(),
            Some(reader) => {
                // get_or_try_init is unstable
                if let Some(val) = reader.get() {
                    Ok(Arc::clone(val))
                } else {
                    let inner = self.build_layout_reader()?;
                    Ok(if let Err(val) = reader.set(Arc::clone(&inner)) {
                        val
                    } else {
                        inner
                    })
                }
            }
        }
    }

    /// Create a [`DataSource`](vortex_scan::DataSource) from this file for scanning.
    ///
    /// Wraps the file's layout reader with [`FileStatsLayoutReader`] (when file-level
    /// statistics are available) and [`LayoutReaderDataSource`].
    pub fn data_source(&self) -> VortexResult<DataSourceRef> {
        let reader = self.layout_reader()?;

        Ok(Arc::new(LayoutReaderDataSource::new(
            reader,
            self.session.clone(),
        )))
    }

    /// Initiate a scan of the file, returning a builder for configuring the scan.
    pub fn scan(&self) -> VortexResult<ScanBuilder<ArrayRef>> {
        Ok(ScanBuilder::new(
            self.session.clone(),
            self.layout_reader()?,
        ))
    }

    /// Returns `true` if file-level statistics prove the expression cannot
    /// match any rows in this file.
    ///
    /// Row-count-aware pruning predicates are evaluated with the file's total
    /// row count as their scope.
    pub fn can_prune(&self, filter: &Expression) -> VortexResult<bool> {
        let Some((stats, fields)) = self
            .footer
            .statistics()
            .zip(self.footer.dtype().as_struct_fields_opt())
        else {
            return Ok(false);
        };

        let set = FieldPathSet::from_iter(
            fields
                .names()
                .iter()
                .zip(stats.stats_sets().iter())
                .flat_map(|(name, stats)| {
                    stats.iter().map(|(stat, _)| {
                        FieldPath::from_iter([
                            Field::Name(name.clone()),
                            Field::Name(stat.name().into()),
                        ])
                    })
                }),
        );

        let Some((predicate, required_stats)) = checked_pruning_expr(filter, &set) else {
            return Ok(false);
        };

        let required_file_stats = HashMap::from_iter(
            required_stats
                .map()
                .iter()
                .map(|(path, stats)| (path.clone(), stats.clone())),
        );

        let Some(file_stats) = extract_relevant_file_stats_as_struct_row(
            &required_file_stats,
            stats.stats_sets(),
            fields,
        )?
        else {
            return Ok(false);
        };

        // Apply the predicate, then substitute any row_count placeholders in the resulting array
        // tree with a ConstantArray carrying the file-level row count.
        let applied = file_stats.apply(&predicate)?;
        let row_count_replacement =
            ConstantArray::new(self.footer.row_count(), applied.len()).into_array();
        let applied = substitute_row_count(applied, &row_count_replacement)?;

        let mut ctx = self.session.create_execution_ctx();
        Ok(match applied.execute::<Columnar>(&mut ctx)? {
            Columnar::Constant(s) => s.scalar().as_bool().value() == Some(true),
            Columnar::Canonical(c) => {
                c.into_array()
                    .execute_scalar(0, &mut ctx)?
                    .as_bool()
                    .value()
                    == Some(true)
            }
        })
    }

    pub fn splits(&self) -> VortexResult<Vec<Range<u64>>> {
        let reader = self.layout_reader()?;
        Ok(SplitBy::Layout
            .splits(reader.as_ref(), &(0..reader.row_count()), &[FieldMask::All])?
            .into_iter()
            .tuple_windows()
            .map(|(start, end)| start..end)
            .collect())
    }
}
