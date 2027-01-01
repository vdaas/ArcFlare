use crate::config::{Config, Metric, SearchConfig};
use crate::error::{last_error, Error, Result};
use crate::filter::Filter;
use arcflare_sys::*;
use std::ffi::CString;
use std::path::Path;

/// Same memory layout as `ArcFlare_SearchResult` (`#[repr(C)]`, `{u32, f32}`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SearchResult {
    pub id: u32,
    pub distance: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct BitsetFilter<'a> {
    pub bits: &'a [u64],
    pub n_bits: usize,
    pub invert: bool,
}

impl<'a> BitsetFilter<'a> {
    #[must_use]
    pub fn new(bits: &'a [u64], n_bits: usize) -> Self {
        Self {
            bits,
            n_bits,
            invert: false,
        }
    }

    #[must_use]
    pub fn invert(mut self, inv: bool) -> Self {
        self.invert = inv;
        self
    }

    fn to_c(&self) -> ArcFlare_FilterView {
        let max_bits = self.bits.len().saturating_mul(64);
        let use_bits = if self.n_bits > 0 && self.n_bits <= max_bits {
            self.n_bits
        } else {
            max_bits
        };
        unsafe {
            arcflare_filter_view_bitset(
                self.bits.as_ptr(),
                use_bits,
                ArcFlare_FilterScope_ARCFLARE_FILTER_EXTERNAL,
                if self.invert { 1 } else { 0 },
            )
        }
    }
}

pub struct Index {
    ptr: *mut ArcFlare_Index,
    dim: usize,
    metric: Metric,
}

// SAFETY: ArcFlare_Index uses std::shared_mutex internally (shared_lock for queries, unique_lock for mutations).
unsafe impl Send for Index {}
unsafe impl Sync for Index {}

impl Index {
    pub fn new(cfg: &Config) -> Result<Self> {
        if cfg.dimension == 0 || cfg.dimension > i32::MAX as usize {
            return Err(Error::C(format!("invalid dimension: {}", cfg.dimension)));
        }
        let cc = cfg.to_c();
        let ptr = unsafe { arcflare_create(&cc) };
        if ptr.is_null() {
            return Err(last_error());
        }
        Ok(Self {
            ptr,
            dim: cfg.dimension,
            metric: cfg.metric,
        })
    }

    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir_str = dir
            .as_ref()
            .to_str()
            .ok_or_else(|| Error::C("dir is not valid UTF-8".into()))?;
        let cdir = CString::new(dir_str).map_err(|_| Error::C("dir contains null byte".into()))?;
        let mut ptr: *mut ArcFlare_Index = std::ptr::null_mut();
        let rc = unsafe { arcflare_load(&mut ptr, cdir.as_ptr()) };
        if rc != 0 || ptr.is_null() {
            return Err(last_error());
        }
        let dim = unsafe { arcflare_dim(ptr) } as usize;
        let metric = match unsafe { arcflare_metric(ptr) } {
            x if x == ArcFlare_Metric_ARCFLARE_METRIC_COSINE => Metric::Cosine,
            x if x == ArcFlare_Metric_ARCFLARE_METRIC_INNER_PRODUCT => Metric::InnerProduct,
            x if x == ArcFlare_Metric_ARCFLARE_METRIC_HAMMING => Metric::Hamming,
            _ => Metric::L2,
        };
        Ok(Self { ptr, dim, metric })
    }

    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir_str = dir
            .as_ref()
            .to_str()
            .ok_or_else(|| Error::C("dir is not valid UTF-8".into()))?;
        let cdir = CString::new(dir_str).map_err(|_| Error::C("dir contains null byte".into()))?;
        let rc = unsafe { arcflare_save(self.ptr, cdir.as_ptr()) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    #[must_use]
    pub fn size(&self) -> usize {
        unsafe { arcflare_size(self.ptr) }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.size()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn build(&self, data: &[f32]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        if data.len() % self.dim != 0 {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: data.len() % self.dim,
            });
        }
        let n = data.len() / self.dim;
        let rc = unsafe { arcflare_build_f32(self.ptr, data.as_ptr(), n) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn build_u8(&self, data: &[u8]) -> Result<()> {
        if self.metric == Metric::Hamming {
            return Err(Error::C("use build_binary for Metric::Hamming".into()));
        }
        if data.is_empty() {
            return Ok(());
        }
        if data.len() % self.dim != 0 {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: data.len() % self.dim,
            });
        }
        let n = data.len() / self.dim;
        let rc = unsafe { arcflare_build_u8(self.ptr, data.as_ptr(), n) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn build_binary(&self, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let row_bytes = self.dim / 8;
        if row_bytes == 0 || data.len() % row_bytes != 0 {
            return Err(Error::DimensionMismatch {
                expected: row_bytes,
                got: data.len(),
            });
        }
        let n = data.len() / row_bytes;
        let rc = unsafe { arcflare_build_binary(self.ptr, data.as_ptr(), n) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn build_ood(
        &self,
        data: &[f32],
        learn: &[f32],
        learn_nbrs: &[i32],
        k_nbrs: usize,
    ) -> Result<()> {
        if data.len() % self.dim != 0 {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: data.len() % self.dim,
            });
        }
        let n = data.len() / self.dim;
        let n_learn = if !learn.is_empty() && !learn_nbrs.is_empty() && k_nbrs > 0 {
            if learn.len() % self.dim != 0 {
                return Err(Error::DimensionMismatch {
                    expected: self.dim,
                    got: learn.len() % self.dim,
                });
            }
            let nl = learn.len() / self.dim;
            if learn_nbrs.len() < nl * k_nbrs {
                return Err(Error::DimensionMismatch {
                    expected: nl * k_nbrs,
                    got: learn_nbrs.len(),
                });
            }
            nl
        } else {
            0
        };
        let rc = unsafe {
            arcflare_build_ood_f32(
                self.ptr,
                data.as_ptr(),
                n,
                if n_learn > 0 {
                    learn.as_ptr()
                } else {
                    std::ptr::null()
                },
                n_learn,
                if n_learn > 0 {
                    learn_nbrs.as_ptr()
                } else {
                    std::ptr::null()
                },
                k_nbrs as i32,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn build_ood_u8(
        &self,
        data: &[u8],
        learn: &[f32],
        learn_nbrs: &[i32],
        k_nbrs: usize,
    ) -> Result<()> {
        if data.len() % self.dim != 0 {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: data.len() % self.dim,
            });
        }
        let n = data.len() / self.dim;
        let n_learn = if !learn.is_empty() && !learn_nbrs.is_empty() && k_nbrs > 0 {
            if learn.len() % self.dim != 0 {
                return Err(Error::DimensionMismatch {
                    expected: self.dim,
                    got: learn.len() % self.dim,
                });
            }
            let nl = learn.len() / self.dim;
            if learn_nbrs.len() < nl * k_nbrs {
                return Err(Error::DimensionMismatch {
                    expected: nl * k_nbrs,
                    got: learn_nbrs.len(),
                });
            }
            nl
        } else {
            0
        };
        let rc = unsafe {
            arcflare_build_ood_u8(
                self.ptr,
                data.as_ptr(),
                n,
                if n_learn > 0 {
                    learn.as_ptr()
                } else {
                    std::ptr::null()
                },
                n_learn,
                if n_learn > 0 {
                    learn_nbrs.as_ptr()
                } else {
                    std::ptr::null()
                },
                k_nbrs as i32,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn insert(&self, vec: &[f32]) -> Result<u32> {
        if vec.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: vec.len(),
            });
        }
        let mut id = 0u32;
        let rc = unsafe { arcflare_insert(self.ptr, vec.as_ptr(), &mut id) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(id)
    }

    pub fn insert_batch(&self, data: &[f32], n_threads: i32) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        if data.len() % self.dim != 0 {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: data.len() % self.dim,
            });
        }
        let n = data.len() / self.dim;
        let rc = unsafe { arcflare_insert_batch(self.ptr, data.as_ptr(), n, n_threads) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn insert_binary(&self, vec: &[u8]) -> Result<u32> {
        let row_bytes = self.dim / 8;
        if vec.len() < row_bytes {
            return Err(Error::DimensionMismatch {
                expected: row_bytes,
                got: vec.len(),
            });
        }
        let mut id: u32 = 0;
        let rc = unsafe { arcflare_insert_binary(self.ptr, vec.as_ptr(), &mut id) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(id)
    }

    pub fn update(&self, id: u32, vec: &[f32]) -> Result<()> {
        if vec.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: vec.len(),
            });
        }
        let rc = unsafe { arcflare_update(self.ptr, id, vec.as_ptr()) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn update_binary(&self, id: u32, vec: &[u8]) -> Result<()> {
        let row_bytes = self.dim / 8;
        if vec.len() < row_bytes {
            return Err(Error::DimensionMismatch {
                expected: row_bytes,
                got: vec.len(),
            });
        }
        let rc = unsafe { arcflare_update_binary(self.ptr, id, vec.as_ptr()) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn remove(&self, id: u32) -> Result<()> {
        let rc = unsafe { arcflare_remove(self.ptr, id) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn flush(&self) -> Result<()> {
        let rc = unsafe { arcflare_flush(self.ptr) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn flush_to(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir_str = dir
            .as_ref()
            .to_str()
            .ok_or_else(|| Error::C("dir is not valid UTF-8".into()))?;
        let cdir = CString::new(dir_str).map_err(|_| Error::C("dir contains null byte".into()))?;
        let rc = unsafe { arcflare_flush_to(self.ptr, cdir.as_ptr()) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn set_attr_int(&self, id: u32, field: &str, val: i64) -> Result<()> {
        let cfield =
            CString::new(field).map_err(|_| Error::C("field contains null byte".into()))?;
        let rc = unsafe { arcflare_set_attr_int(self.ptr, id, cfield.as_ptr(), val) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn set_attr_double(&self, id: u32, field: &str, val: f64) -> Result<()> {
        let cfield =
            CString::new(field).map_err(|_| Error::C("field contains null byte".into()))?;
        let rc = unsafe { arcflare_set_attr_double(self.ptr, id, cfield.as_ptr(), val) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn set_attr_str(&self, id: u32, field: &str, val: &str) -> Result<()> {
        let cfield =
            CString::new(field).map_err(|_| Error::C("field contains null byte".into()))?;
        let cval = CString::new(val).map_err(|_| Error::C("value contains null byte".into()))?;
        let rc = unsafe { arcflare_set_attr_str(self.ptr, id, cfield.as_ptr(), cval.as_ptr()) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn remove_attrs(&self, id: u32) -> Result<()> {
        let rc = unsafe { arcflare_remove_attrs(self.ptr, id) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn query_with_filter(
        &self,
        q: &[f32],
        filter: &Filter,
        cfg: &SearchConfig,
    ) -> Result<Vec<SearchResult>> {
        if q.len() < self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: q.len(),
            });
        }
        let cf = filter.to_c()?;
        let k = cfg.k.max(1);
        let cs = cfg.to_c();
        let mut out = vec![
            SearchResult {
                id: 0,
                distance: 0.0
            };
            k
        ];
        let got = unsafe {
            arcflare_query_filter(
                self.ptr,
                q.as_ptr(),
                cf.as_ptr(),
                &cs,
                out.as_mut_ptr() as *mut ArcFlare_SearchResult,
            )
        };
        if got < 0 {
            return Err(last_error());
        }
        out.truncate(got as usize);
        Ok(out)
    }

    pub fn query_batch_with_filter(
        &self,
        queries: &[f32],
        nq: usize,
        filter: &Filter,
        cfg: &SearchConfig,
    ) -> Result<Vec<Vec<SearchResult>>> {
        if nq == 0 {
            return Ok(Vec::new());
        }
        let need_q = nq
            .checked_mul(self.dim)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if queries.len() < need_q {
            return Err(Error::DimensionMismatch {
                expected: need_q,
                got: queries.len(),
            });
        }
        let cf = filter.to_c()?;
        let k = cfg.k.max(1);
        let total = nq
            .checked_mul(k)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        let cs = cfg.to_c();
        let mut ids = vec![u32::MAX; total];
        let mut dists = vec![0.0f32; total];
        let rc = unsafe {
            arcflare_query_batch_filter(
                self.ptr,
                queries.as_ptr(),
                nq,
                cf.as_ptr(),
                &cs,
                ids.as_mut_ptr(),
                dists.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok((0..nq)
            .map(|qi| {
                let base = qi * k;
                ids[base..base + k]
                    .iter()
                    .copied()
                    .zip(dists[base..base + k].iter().copied())
                    .take_while(|&(id, _)| id != u32::MAX)
                    .map(|(id, distance)| SearchResult { id, distance })
                    .collect()
            })
            .collect())
    }

    pub fn query_binary_with_filter(
        &self,
        q: &[u8],
        filter: &Filter,
        cfg: &SearchConfig,
    ) -> Result<Vec<SearchResult>> {
        let row_bytes = self.dim / 8;
        if q.len() < row_bytes {
            return Err(Error::DimensionMismatch {
                expected: row_bytes,
                got: q.len(),
            });
        }
        let cf = filter.to_c()?;
        let k = cfg.k.max(1);
        let cs = cfg.to_c();
        let mut out = vec![
            SearchResult {
                id: 0,
                distance: 0.0
            };
            k
        ];
        let got = unsafe {
            arcflare_query_binary_filter(
                self.ptr,
                q.as_ptr(),
                cf.as_ptr(),
                &cs,
                out.as_mut_ptr() as *mut ArcFlare_SearchResult,
            )
        };
        if got < 0 {
            return Err(last_error());
        }
        out.truncate(got as usize);
        Ok(out)
    }

    pub fn query(&self, q: &[f32], cfg: &SearchConfig) -> Result<Vec<SearchResult>> {
        if q.len() < self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: q.len(),
            });
        }
        let k = cfg.k.max(1);
        let cs = cfg.to_c();
        let mut out = vec![
            SearchResult {
                id: 0,
                distance: 0.0
            };
            k
        ];
        let got = unsafe {
            arcflare_query(
                self.ptr,
                q.as_ptr(),
                &cs,
                out.as_mut_ptr() as *mut ArcFlare_SearchResult,
            )
        };
        if got < 0 {
            return Err(last_error());
        }
        out.truncate(got as usize);
        Ok(out)
    }

    pub fn query_into(
        &self,
        q: &[f32],
        cfg: &SearchConfig,
        ids_out: &mut [u32],
        dists_out: &mut [f32],
    ) -> Result<()> {
        if q.len() < self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: q.len(),
            });
        }
        let k = cfg.k.max(1);
        if ids_out.len() < k || dists_out.len() < k {
            return Err(Error::DimensionMismatch {
                expected: k,
                got: ids_out.len().min(dists_out.len()),
            });
        }
        let cs = cfg.to_c();
        let rc = unsafe {
            arcflare_query_flat(
                self.ptr,
                q.as_ptr(),
                &cs,
                ids_out.as_mut_ptr(),
                dists_out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn query_filtered(
        &self,
        q: &[f32],
        filter: &BitsetFilter<'_>,
        cfg: &SearchConfig,
    ) -> Result<Vec<SearchResult>> {
        if q.len() < self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: q.len(),
            });
        }
        let k = cfg.k.max(1);
        let fv = filter.to_c();
        let cs = cfg.to_c();
        let mut ids = vec![u32::MAX; k];
        let mut dists = vec![0.0f32; k];
        let rc = unsafe {
            arcflare_query_filtered_flat(
                self.ptr,
                q.as_ptr(),
                &fv,
                &cs,
                ids.as_mut_ptr(),
                dists.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(ids
            .into_iter()
            .zip(dists)
            .take_while(|&(id, _)| id != u32::MAX)
            .map(|(id, distance)| SearchResult { id, distance })
            .collect())
    }

    pub fn query_batch_filtered(
        &self,
        queries: &[f32],
        nq: usize,
        filter: &BitsetFilter<'_>,
        cfg: &SearchConfig,
    ) -> Result<Vec<Vec<SearchResult>>> {
        if nq == 0 {
            return Ok(Vec::new());
        }
        let need_q = nq
            .checked_mul(self.dim)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if queries.len() < need_q {
            return Err(Error::DimensionMismatch {
                expected: need_q,
                got: queries.len(),
            });
        }
        let k = cfg.k.max(1);
        let total = nq
            .checked_mul(k)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        let fv = filter.to_c();
        let cs = cfg.to_c();
        let mut ids = vec![u32::MAX; total];
        let mut dists = vec![0.0f32; total];
        let rc = unsafe {
            arcflare_query_batch_filtered_flat(
                self.ptr,
                queries.as_ptr(),
                nq,
                &fv,
                1,
                &cs,
                ids.as_mut_ptr(),
                dists.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok((0..nq)
            .map(|qi| {
                let base = qi * k;
                ids[base..base + k]
                    .iter()
                    .copied()
                    .zip(dists[base..base + k].iter().copied())
                    .take_while(|&(id, _)| id != u32::MAX)
                    .map(|(id, distance)| SearchResult { id, distance })
                    .collect()
            })
            .collect())
    }

    pub fn query_filtered_into(
        &self,
        q: &[f32],
        filter: &BitsetFilter<'_>,
        cfg: &SearchConfig,
        ids_out: &mut [u32],
        mut dists_out: Option<&mut [f32]>,
    ) -> Result<()> {
        if q.len() < self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: q.len(),
            });
        }
        let k = cfg.k.max(1);
        if ids_out.len() < k {
            return Err(Error::DimensionMismatch {
                expected: k,
                got: ids_out.len(),
            });
        }
        if let Some(ref d) = dists_out {
            if d.len() < k {
                return Err(Error::DimensionMismatch {
                    expected: k,
                    got: d.len(),
                });
            }
        }
        let fv = filter.to_c();
        let cs = cfg.to_c();
        let dist_ptr = dists_out
            .as_deref_mut()
            .map_or(std::ptr::null_mut(), |d| d.as_mut_ptr());
        let rc = unsafe {
            arcflare_query_filtered_flat(
                self.ptr,
                q.as_ptr(),
                &fv,
                &cs,
                ids_out.as_mut_ptr(),
                dist_ptr,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn query_batch_filtered_into(
        &self,
        queries: &[f32],
        nq: usize,
        filter: &BitsetFilter<'_>,
        cfg: &SearchConfig,
        ids_out: &mut [u32],
        mut dists_out: Option<&mut [f32]>,
    ) -> Result<()> {
        if nq == 0 {
            return Ok(());
        }
        let k = cfg.k.max(1);
        let need_q = nq
            .checked_mul(self.dim)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if queries.len() < need_q {
            return Err(Error::DimensionMismatch {
                expected: need_q,
                got: queries.len(),
            });
        }
        let need_out = nq
            .checked_mul(k)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if ids_out.len() < need_out {
            return Err(Error::DimensionMismatch {
                expected: need_out,
                got: ids_out.len(),
            });
        }
        if let Some(ref d) = dists_out {
            if d.len() < need_out {
                return Err(Error::DimensionMismatch {
                    expected: need_out,
                    got: d.len(),
                });
            }
        }
        let fv = filter.to_c();
        let cs = cfg.to_c();
        let dist_ptr = dists_out
            .as_deref_mut()
            .map_or(std::ptr::null_mut(), |d| d.as_mut_ptr());
        let rc = unsafe {
            arcflare_query_batch_filtered_flat(
                self.ptr,
                queries.as_ptr(),
                nq,
                &fv,
                1,
                &cs,
                ids_out.as_mut_ptr(),
                dist_ptr,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn query_batch_into(
        &self,
        queries: &[f32],
        nq: usize,
        cfg: &SearchConfig,
        ids_out: &mut [u32],
        dists_out: &mut [f32],
    ) -> Result<()> {
        if nq == 0 {
            return Ok(());
        }
        let k = cfg.k.max(1);
        let need_q = nq
            .checked_mul(self.dim)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if queries.len() < need_q {
            return Err(Error::DimensionMismatch {
                expected: need_q,
                got: queries.len(),
            });
        }
        let need_out = nq
            .checked_mul(k)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if ids_out.len() < need_out || dists_out.len() < need_out {
            return Err(Error::DimensionMismatch {
                expected: need_out,
                got: ids_out.len().min(dists_out.len()),
            });
        }
        let cs = cfg.to_c();
        let rc = unsafe {
            arcflare_query_batch_flat(
                self.ptr,
                queries.as_ptr(),
                nq,
                &cs,
                ids_out.as_mut_ptr(),
                dists_out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn query_batch(
        &self,
        queries: &[f32],
        nq: usize,
        cfg: &SearchConfig,
    ) -> Result<Vec<Vec<SearchResult>>> {
        if nq == 0 {
            return Ok(Vec::new());
        }
        let need_q = nq * self.dim;
        if queries.len() < need_q {
            return Err(Error::DimensionMismatch {
                expected: need_q,
                got: queries.len(),
            });
        }
        let k = cfg.k.max(1);
        let cs = cfg.to_c();
        let mut out = vec![
            SearchResult {
                id: 0,
                distance: 0.0
            };
            nq * k
        ];
        let rc = unsafe {
            arcflare_query_batch(
                self.ptr,
                queries.as_ptr(),
                nq,
                &cs,
                out.as_mut_ptr() as *mut ArcFlare_SearchResult,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(out
            .chunks_exact(k)
            .map(|row| row.iter().copied().filter(|r| r.id != u32::MAX).collect())
            .collect())
    }

    pub fn query_binary(&self, q: &[u8], cfg: &SearchConfig) -> Result<Vec<SearchResult>> {
        let row_bytes = self.dim / 8;
        if q.len() < row_bytes {
            return Err(Error::DimensionMismatch {
                expected: row_bytes,
                got: q.len(),
            });
        }
        let k = cfg.k.max(1);
        let cs = cfg.to_c();
        let mut out = vec![
            SearchResult {
                id: 0,
                distance: 0.0
            };
            k
        ];
        let got = unsafe {
            arcflare_query_binary(
                self.ptr,
                q.as_ptr(),
                &cs,
                out.as_mut_ptr() as *mut ArcFlare_SearchResult,
            )
        };
        if got < 0 {
            return Err(last_error());
        }
        out.truncate(got as usize);
        Ok(out)
    }

    pub fn query_binary_filtered(
        &self,
        q: &[u8],
        filter: &BitsetFilter<'_>,
        cfg: &SearchConfig,
    ) -> Result<Vec<SearchResult>> {
        let row_bytes = self.dim / 8;
        if q.len() < row_bytes {
            return Err(Error::DimensionMismatch {
                expected: row_bytes,
                got: q.len(),
            });
        }
        let k = cfg.k.max(1);
        let fv = filter.to_c();
        let cs = cfg.to_c();
        let mut ids = vec![-1i64; k];
        let mut dists = vec![0u32; k];
        let rc = unsafe {
            arcflare_query_binary_filtered_flat(
                self.ptr,
                q.as_ptr(),
                &fv,
                &cs,
                ids.as_mut_ptr(),
                dists.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(ids
            .into_iter()
            .zip(dists)
            .take_while(|&(id, _)| id >= 0)
            .map(|(id, dist)| SearchResult {
                id: id as u32,
                distance: dist as f32,
            })
            .collect())
    }

    pub fn query_binary_batch_filtered(
        &self,
        queries: &[u8],
        nq: usize,
        filter: &BitsetFilter<'_>,
        cfg: &SearchConfig,
    ) -> Result<Vec<Vec<SearchResult>>> {
        if nq == 0 {
            return Ok(Vec::new());
        }
        let row_bytes = self.dim / 8;
        let need_q = nq
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if queries.len() < need_q {
            return Err(Error::DimensionMismatch {
                expected: need_q,
                got: queries.len(),
            });
        }
        let k = cfg.k.max(1);
        let total = nq
            .checked_mul(k)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        let fv = filter.to_c();
        let cs = cfg.to_c();
        let mut ids = vec![-1i64; total];
        let mut dists = vec![0u32; total];
        let rc = unsafe {
            arcflare_query_binary_batch_filtered_flat(
                self.ptr,
                queries.as_ptr(),
                nq,
                &fv,
                1,
                &cs,
                ids.as_mut_ptr(),
                dists.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok((0..nq)
            .map(|qi| {
                let base = qi * k;
                ids[base..base + k]
                    .iter()
                    .copied()
                    .zip(dists[base..base + k].iter().copied())
                    .take_while(|&(id, _)| id >= 0)
                    .map(|(id, dist)| SearchResult {
                        id: id as u32,
                        distance: dist as f32,
                    })
                    .collect()
            })
            .collect())
    }

    pub fn query_binary_batch_with_filter(
        &self,
        queries: &[u8],
        nq: usize,
        filter: &Filter,
        cfg: &SearchConfig,
    ) -> Result<Vec<Vec<SearchResult>>> {
        if nq == 0 {
            return Ok(Vec::new());
        }
        let row_bytes = self.dim / 8;
        let need_q = nq
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if queries.len() < need_q {
            return Err(Error::DimensionMismatch {
                expected: need_q,
                got: queries.len(),
            });
        }
        let cf = filter.to_c()?;
        let k = cfg.k.max(1);
        let total = nq
            .checked_mul(k)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        let cs = cfg.to_c();
        let mut ids = vec![-1i64; total];
        let mut dists = vec![0u32; total];
        let rc = unsafe {
            arcflare_query_binary_batch_filter(
                self.ptr,
                queries.as_ptr(),
                nq,
                cf.as_ptr(),
                &cs,
                ids.as_mut_ptr(),
                dists.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok((0..nq)
            .map(|qi| {
                let base = qi * k;
                ids[base..base + k]
                    .iter()
                    .copied()
                    .zip(dists[base..base + k].iter().copied())
                    .take_while(|&(id, _)| id >= 0)
                    .map(|(id, dist)| SearchResult {
                        id: id as u32,
                        distance: dist as f32,
                    })
                    .collect()
            })
            .collect())
    }

    pub fn query_binary_into(
        &self,
        q: &[u8],
        cfg: &SearchConfig,
        ids_out: &mut [i64],
        dists_out: Option<&mut [u32]>,
    ) -> Result<()> {
        let row_bytes = self.dim / 8;
        if q.len() < row_bytes {
            return Err(Error::DimensionMismatch {
                expected: row_bytes,
                got: q.len(),
            });
        }
        let k = cfg.k.max(1);
        if ids_out.len() < k {
            return Err(Error::DimensionMismatch {
                expected: k,
                got: ids_out.len(),
            });
        }
        let d_ptr = match dists_out {
            Some(d) => {
                if d.len() < k {
                    return Err(Error::DimensionMismatch {
                        expected: k,
                        got: d.len(),
                    });
                }
                d.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        let cs = cfg.to_c();
        let rc = unsafe {
            arcflare_query_binary_flat(self.ptr, q.as_ptr(), &cs, ids_out.as_mut_ptr(), d_ptr)
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn query_binary_batch_into(
        &self,
        queries: &[u8],
        nq: usize,
        cfg: &SearchConfig,
        ids_out: &mut [i64],
        dists_out: Option<&mut [u32]>,
    ) -> Result<()> {
        if nq == 0 {
            return Ok(());
        }
        let k = cfg.k.max(1);
        let row_bytes = self.dim / 8;
        let need_q = nq
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if queries.len() < need_q {
            return Err(Error::DimensionMismatch {
                expected: need_q,
                got: queries.len(),
            });
        }
        let need_out = nq
            .checked_mul(k)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if ids_out.len() < need_out {
            return Err(Error::DimensionMismatch {
                expected: need_out,
                got: ids_out.len(),
            });
        }
        let d_ptr = match dists_out {
            Some(d) => {
                if d.len() < need_out {
                    return Err(Error::DimensionMismatch {
                        expected: need_out,
                        got: d.len(),
                    });
                }
                d.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        let cs = cfg.to_c();
        let rc = unsafe {
            arcflare_query_binary_batch_flat(
                self.ptr,
                queries.as_ptr(),
                nq,
                &cs,
                ids_out.as_mut_ptr(),
                d_ptr,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn query_binary_batch(
        &self,
        queries: &[u8],
        nq: usize,
        cfg: &SearchConfig,
    ) -> Result<Vec<Vec<SearchResult>>> {
        if nq == 0 {
            return Ok(Vec::new());
        }
        let need_q = nq * (self.dim / 8);
        if queries.len() < need_q {
            return Err(Error::DimensionMismatch {
                expected: need_q,
                got: queries.len(),
            });
        }
        let k = cfg.k.max(1);
        let cs = cfg.to_c();
        let mut out = vec![
            SearchResult {
                id: 0,
                distance: 0.0
            };
            nq * k
        ];
        let rc = unsafe {
            arcflare_query_binary_batch(
                self.ptr,
                queries.as_ptr(),
                nq,
                &cs,
                out.as_mut_ptr() as *mut ArcFlare_SearchResult,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(out
            .chunks_exact(k)
            .map(|row| row.iter().copied().filter(|r| r.id != u32::MAX).collect())
            .collect())
    }
}

impl Drop for Index {
    fn drop(&mut self) {
        unsafe { arcflare_free(self.ptr) };
    }
}

#[cfg(test)]
mod unified_tests {
    use super::*;
    use crate::config::{Config, Metric, ReorderMode, SearchConfig};

    #[test]
    fn test_unified_dense_and_save_load() {
        let n = 300usize;
        let d = 32usize;
        let mut data = vec![0.0f32; n * d];
        let mut s: u64 = 42;
        for v in data.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = ((s >> 33) as f32) * 1e-9;
        }
        let cfg = Config::new(d, Metric::L2).m(16).ef_construction(100);
        let idx = Index::new(&cfg).unwrap();
        idx.build(&data).unwrap();
        assert_eq!(idx.len(), n);
        assert!(!idx.is_empty());

        let sc = SearchConfig::new(5, 64);
        let res = idx.query(&data[..d], &sc).unwrap();
        assert!(!res.is_empty() && res[0].id == 0);

        let extra = vec![0.1f32; 8 * d];
        idx.insert_batch(&extra, 2).unwrap();
        assert_eq!(idx.len(), n + 8);

        let dir = std::env::temp_dir().join(format!(
            "af_rust_unified_dense_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        idx.save(&dir).unwrap();
        let loaded = Index::load(&dir).unwrap();
        let res2 = loaded.query(&data[..d], &sc).unwrap();
        assert!(!res2.is_empty() && res2[0].id == 0);

        let mut p_ids = vec![0u32; sc.k];
        let mut p_dists = vec![0.0f32; sc.k];
        loaded
            .query_into(&data[..d], &sc, &mut p_ids, &mut p_dists)
            .unwrap();
        assert_eq!(p_ids[0], 0);

        let mut b_ids = vec![0u32; 2 * sc.k];
        let mut b_dists = vec![0.0f32; 2 * sc.k];
        loaded
            .query_batch_into(&data[..2 * d], 2, &sc, &mut b_ids, &mut b_dists)
            .unwrap();
        assert_eq!(b_ids[0], 0);
        assert_eq!(b_ids[sc.k], 1);

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_unified_hamming() {
        let n = 250usize;
        let bits = 128usize;
        let row_bytes = bits / 8;
        let mut data = vec![0u8; n * row_bytes];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i * 73 + 5) % 251) as u8;
        }
        let cfg = Config::new(bits, Metric::Hamming)
            .m(16)
            .ef_construction(100);
        let idx = Index::new(&cfg).unwrap();
        idx.build_binary(&data).unwrap();
        assert_eq!(idx.size(), n);

        let sc = SearchConfig::new(5, 64);
        let res = idx
            .query_binary(&data[3 * row_bytes..4 * row_bytes], &sc)
            .unwrap();
        assert!(!res.is_empty() && res[0].id == 3 && res[0].distance == 0.0);

        let mut h_ids = vec![0i64; sc.k];
        let mut h_dists = vec![0u32; sc.k];
        idx.query_binary_into(
            &data[3 * row_bytes..4 * row_bytes],
            &sc,
            &mut h_ids,
            Some(&mut h_dists),
        )
        .unwrap();
        assert_eq!(h_ids[0], 3);
        assert_eq!(h_dists[0], 0);

        let mut hb_ids = vec![0i64; 2 * sc.k];
        idx.query_binary_batch_into(&data[..2 * row_bytes], 2, &sc, &mut hb_ids, None)
            .unwrap();
        assert_eq!(hb_ids[0], 0);
        assert_eq!(hb_ids[sc.k], 1);

        let mut words = vec![0u64; (n + 63) / 64];
        for i in (0..n).step_by(2) {
            words[i >> 6] |= 1u64 << (i & 63);
            idx.set_attr_str(i as u32, "tag", "even").unwrap();
        }
        let bf = BitsetFilter::new(&words, n);
        let hf = idx
            .query_binary_filtered(&data[..row_bytes], &bf, &sc)
            .unwrap();
        assert_eq!(hf.len(), sc.k);
        assert!(hf.iter().all(|h| h.id % 2 == 0));

        let hbf = idx
            .query_binary_batch_filtered(&data[..2 * row_bytes], 2, &bf, &sc)
            .unwrap();
        assert_eq!(hbf.len(), 2);
        assert!(hbf.iter().flatten().all(|h| h.id % 2 == 0));

        let expr = Filter::eq("tag", "even");
        let hast = idx
            .query_binary_with_filter(&data[..row_bytes], &expr, &sc)
            .unwrap();
        assert_eq!(hast.len(), sc.k);
        assert!(hast.iter().all(|h| h.id % 2 == 0));

        let hbast = idx
            .query_binary_batch_with_filter(&data[..2 * row_bytes], 2, &expr, &sc)
            .unwrap();
        assert_eq!(hbast.len(), 2);
        assert!(hbast.iter().flatten().all(|h| h.id % 2 == 0));
    }

    #[test]
    fn test_unified_u8_ood_and_reorder_bfs() {
        let n = 250usize;
        let d = 32usize;
        let u8_data: Vec<u8> = (0..n * d).map(|i| (i % 251) as u8).collect();
        let learn: Vec<f32> = u8_data[..20 * d].iter().map(|&v| v as f32).collect();
        let nbrs: Vec<i32> = (0..20 * 4).map(|i| (i % n) as i32).collect();

        let mut cfg = Config::new(d, Metric::L2).m(16).ef_construction(80);
        cfg.advanced.n_threads = 1;
        cfg.advanced.reorder_mode = ReorderMode::Bfs;

        let idx = Index::new(&cfg).unwrap();
        idx.build_ood_u8(&u8_data, &learn, &nbrs, 4).unwrap();
        assert_eq!(idx.size(), n);

        let q0: Vec<f32> = u8_data[..d].iter().map(|&v| v as f32).collect();
        let res = idx.query(&q0, &SearchConfig::new(5, 64)).unwrap();
        assert!(!res.is_empty() && res[0].id == 0);

        let mut words = vec![0u64; (n + 63) / 64];
        for i in (0..n).step_by(2) {
            words[i >> 6] |= 1u64 << (i & 63);
        }
        let bf = BitsetFilter::new(&words, n);
        let fhits = idx
            .query_filtered(&q0, &bf, &SearchConfig::new(5, 64))
            .unwrap();
        assert_eq!(fhits.len(), 5);
        for hit in &fhits {
            assert_eq!(hit.id % 2, 0);
        }
        let mut q2 = Vec::with_capacity(2 * d);
        q2.extend_from_slice(&q0);
        q2.extend_from_slice(&q0);
        let bfhits = idx
            .query_batch_filtered(&q2, 2, &bf, &SearchConfig::new(5, 64))
            .unwrap();
        assert_eq!(bfhits.len(), 2);
        for row in &bfhits {
            for hit in row {
                assert_eq!(hit.id % 2, 0);
            }
        }
        let mut fids = vec![0u32; 5];
        idx.query_filtered_into(&q0, &bf, &SearchConfig::new(5, 64), &mut fids, None)
            .unwrap();
        for id in fids {
            assert_eq!(id % 2, 0);
        }
    }
}
