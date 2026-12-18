use crate::config::{Config, SearchConfig};
use crate::error::{last_error, Error, Result};
use crate::params::SearchParams;
use arcflare_sys::*;
use std::ffi::CString;

/// Same memory layout as `ArcFlare_SearchResult` (`#[repr(C)]`, `{u32, f32}`).
/// Both types are 8 bytes, align 4 — verified by bindgen layout tests.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SearchResult {
    pub id: u32,
    pub distance: f32,
}

pub struct Index {
    ptr: *mut ArcFlare_Index,
    dim: usize,
}

// SAFETY: ArcFlare_Index は内部に std::shared_mutex を持ち、
//   読み取り操作 (search, search_batch) は shared_lock で、
//   書き込み操作 (insert, build, rebuild, remove) は unique_lock で保護されている。
//   (src/Index.cpp 参照)
//   複数スレッドから &Index を共有して呼び出すことは安全。
unsafe impl Send for Index {}
unsafe impl Sync for Index {}

/// Builder for `Index` construction with sensible defaults.
pub struct IndexBuilder {
    dim: usize,
    alpha: f32,
    max_edges: i32,
    angular: bool,
    k_clusters: i32,
    n_entry_points: i32,
    n_cluster_seeds: i32,
}

impl IndexBuilder {
    pub fn dim(mut self, v: usize) -> Self {
        self.dim = v;
        self
    }
    pub fn alpha(mut self, v: f32) -> Self {
        self.alpha = v;
        self
    }
    pub fn max_edges(mut self, v: i32) -> Self {
        self.max_edges = v;
        self
    }
    pub fn angular(mut self, v: bool) -> Self {
        self.angular = v;
        self
    }
    pub fn k_clusters(mut self, v: i32) -> Self {
        self.k_clusters = v;
        self
    }
    pub fn n_entry_points(mut self, v: i32) -> Self {
        self.n_entry_points = v;
        self
    }
    pub fn n_cluster_seeds(mut self, v: i32) -> Self {
        self.n_cluster_seeds = v;
        self
    }

    pub fn build(self) -> Result<Index> {
        if self.dim == 0 || self.dim > i32::MAX as usize {
            return Err(Error::C(format!("invalid dimension: {}", self.dim)));
        }
        Index::new(
            self.dim as i32,
            self.alpha,
            self.max_edges,
            self.angular,
            self.k_clusters,
            self.n_entry_points,
            self.n_cluster_seeds,
        )
    }
}

impl Index {
    /// Returns a builder with sensible defaults.
    pub fn builder() -> IndexBuilder {
        IndexBuilder {
            dim: 128,
            alpha: 1.2,
            max_edges: 64,
            angular: false,
            k_clusters: 256,
            n_entry_points: 1,
            n_cluster_seeds: 4,
        }
    }

    pub fn new(
        dim: i32,
        alpha: f32,
        max_edges: i32,
        angular: bool,
        k_clusters: i32,
        n_entry_points: i32,
        n_cluster_seeds: i32,
    ) -> Result<Self> {
        if dim <= 0 {
            return Err(Error::DimensionMismatch {
                expected: 1,
                got: 0,
            });
        }
        let ptr = unsafe {
            arcflare_new(
                dim,
                alpha,
                max_edges,
                angular as i32,
                k_clusters,
                n_entry_points,
                n_cluster_seeds,
            )
        };
        if ptr.is_null() {
            return Err(last_error());
        }
        Ok(Self {
            ptr,
            dim: dim as usize,
        })
    }

    pub fn build_from_data(
        &self,
        data: &[f32],
        n: i32,
        n_threads: i32,
        batch_size: i32,
    ) -> Result<()> {
        if n < 0 {
            return Err(Error::C("n must be non-negative".into()));
        }
        let expected = (n as usize)
            .checked_mul(self.dim)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if data.len() != expected {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: data.len() / (n as usize).max(1),
            });
        }
        let rc =
            unsafe { arcflare_build_from_data(self.ptr, data.as_ptr(), n, n_threads, batch_size) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn insert_batch(&self, data: &[f32], n: i32, n_threads: i32) -> Result<()> {
        if n < 0 {
            return Err(Error::C("n must be non-negative".into()));
        }
        let expected = (n as usize)
            .checked_mul(self.dim)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if data.len() != expected {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: data.len() / (n as usize).max(1),
            });
        }
        let rc = unsafe { arcflare_insert_batch(self.ptr, data.as_ptr(), n, n_threads) };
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

    pub fn build_multi_tier(&self, routing_pq_m: i32) -> Result<()> {
        let rc = unsafe { arcflare_build_multi_tier(self.ptr, routing_pq_m) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn encode_new_node(&self, new_id: u32) -> Result<()> {
        let rc = unsafe { arcflare_encode_new_node(self.ptr, new_id) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn save(&self, dir: &str) -> Result<()> {
        let cdir = CString::new(dir).map_err(|_| Error::C("path contains null byte".into()))?;
        let rc = unsafe { arcflare_save(self.ptr, cdir.as_ptr()) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn load(dir: &str) -> Result<Self> {
        let cdir = CString::new(dir).map_err(|_| Error::C("path contains null byte".into()))?;
        let mut ptr: *mut ArcFlare_Index = std::ptr::null_mut();
        let rc = unsafe { arcflare_load(&mut ptr, cdir.as_ptr()) };
        if rc != 0 {
            return Err(last_error());
        }
        if ptr.is_null() {
            return Err(Error::NullPointer);
        }
        let dim_i32 = unsafe { arcflare_dim(ptr) };
        if dim_i32 <= 0 {
            unsafe { arcflare_free(ptr) };
            return Err(Error::C("invalid index dimension".into()));
        }
        let dim = dim_i32 as usize;
        Ok(Self { ptr, dim })
    }

    pub fn search(&self, query: &[f32], params: &SearchParams) -> Result<Vec<SearchResult>> {
        if query.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: query.len(),
            });
        }
        if params.0.k < 0 {
            return Err(Error::C("k must be non-negative".into()));
        }
        let k = params.0.k as usize;
        let mut buf = vec![
            ArcFlare_SearchResult {
                id: 0,
                distance: 0.0
            };
            k
        ];
        let rc = unsafe {
            arcflare_search(
                self.ptr,
                query.as_ptr(),
                &params.0,
                buf.as_mut_ptr(),
                k as i32,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(buf
            .into_iter()
            .map(|r| SearchResult {
                id: r.id,
                distance: r.distance,
            })
            .collect())
    }

    pub fn search_batch(
        &self,
        queries: &[f32],
        nq: i32,
        n_threads: i32,
        params: &SearchParams,
    ) -> Result<Vec<SearchResult>> {
        if nq < 0 || params.0.k < 0 {
            return Err(Error::C("nq and k must be non-negative".into()));
        }
        let expected_q = (nq as usize)
            .checked_mul(self.dim)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if queries.len() != expected_q {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: queries.len() / (nq as usize).max(1),
            });
        }
        let k = params.0.k as usize;
        let total = (nq as usize)
            .checked_mul(k)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        let mut out = vec![
            SearchResult {
                id: 0,
                distance: 0.0
            };
            total
        ];
        let rc = unsafe {
            arcflare_search_batch(
                self.ptr,
                queries.as_ptr(),
                nq,
                &params.0,
                // SAFETY: SearchResult and ArcFlare_SearchResult are layout-compatible.
                out.as_mut_ptr() as *mut ArcFlare_SearchResult,
                k as i32,
                n_threads,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(out)
    }

    /// Zero-alloc variant: writes results directly into a caller-provided slice.
    ///
    /// `out` must have length `nq * params.k`. Use `search_batch` for the
    /// allocating convenience variant.
    pub fn search_batch_into(
        &self,
        queries: &[f32],
        nq: i32,
        n_threads: i32,
        params: &SearchParams,
        out: &mut [SearchResult],
    ) -> Result<()> {
        if nq < 0 || params.0.k < 0 {
            return Err(Error::C("nq and k must be non-negative".into()));
        }
        let expected_q = (nq as usize)
            .checked_mul(self.dim)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if queries.len() != expected_q {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: queries.len() / (nq as usize).max(1),
            });
        }
        let k = params.0.k as usize;
        let expected_out = (nq as usize)
            .checked_mul(k)
            .ok_or_else(|| Error::C("size overflow".into()))?;
        if out.len() != expected_out {
            return Err(Error::DimensionMismatch {
                expected: expected_out,
                got: out.len(),
            });
        }
        let rc = unsafe {
            arcflare_search_batch(
                self.ptr,
                queries.as_ptr(),
                nq,
                &params.0,
                // SAFETY: SearchResult and ArcFlare_SearchResult are layout-compatible:
                // both #[repr(C)] with fields (u32 @ offset 0, f32 @ offset 4), size 8, align 4.
                // `out` has the exact length the C function will write.
                out.as_mut_ptr() as *mut ArcFlare_SearchResult,
                k as i32,
                n_threads,
            )
        };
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

    pub fn rebuild(&self) -> Result<()> {
        let rc = unsafe { arcflare_rebuild(self.ptr) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn rebuild_brute_force(
        &self,
        k_neighbors: i32,
        n_threads: i32,
        new_alpha: f32,
        new_max_edges: i32,
        k_cross: i32,
        n_check: i32,
    ) -> Result<()> {
        let rc = unsafe {
            arcflare_rebuild_brute_force(
                self.ptr,
                k_neighbors,
                n_threads,
                new_alpha,
                new_max_edges,
                k_cross,
                n_check,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn rebuild_self(
        &self,
        k_search: i32,
        gamma: f32,
        n_threads: i32,
        new_alpha: f32,
        new_max_edges: i32,
    ) -> Result<()> {
        let rc = unsafe {
            arcflare_rebuild_self(
                self.ptr,
                k_search,
                gamma,
                n_threads,
                new_alpha,
                new_max_edges,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn rebuild_multi_tier(
        &self,
        k_clusters: i32,
        routing_pq_m: i32,
        n_threads: i32,
    ) -> Result<()> {
        let rc =
            unsafe { arcflare_rebuild_multi_tier(self.ptr, k_clusters, routing_pq_m, n_threads) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn rebuild_routing_pq(&self, routing_pq_m: i32) -> Result<()> {
        let rc = unsafe { arcflare_rebuild_routing_pq(self.ptr, routing_pq_m) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn reorder_locality(&self, mode: &str) -> Result<()> {
        let cmode = CString::new(mode).map_err(|_| Error::C("mode contains null byte".into()))?;
        let rc = unsafe { arcflare_reorder_locality(self.ptr, cmode.as_ptr()) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn compact_tombstones(&self) -> Result<()> {
        let rc = unsafe { arcflare_compact_tombstones(self.ptr) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn size(&self) -> usize {
        unsafe { arcflare_size(self.ptr) }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    // ── Unified Public API ────────────────────────────────────────────────────

    pub fn create(cfg: &Config) -> Result<Self> {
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
        })
    }

    pub fn open(dir: &str) -> Result<Self> {
        let cdir = CString::new(dir).map_err(|_| Error::C("dir contains null byte".into()))?;
        let mut ptr: *mut ArcFlare_Index = std::ptr::null_mut();
        let rc = unsafe { arcflare_load_unified(&mut ptr, cdir.as_ptr()) };
        if rc != 0 || ptr.is_null() {
            return Err(last_error());
        }
        let dim = unsafe { arcflare_dim(ptr) } as usize;
        Ok(Self { ptr, dim })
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
            learn.len() / self.dim
        } else {
            0
        };
        let rc = unsafe {
            arcflare_build_ood_f32(
                self.ptr,
                data.as_ptr(),
                n,
                if n_learn > 0 { learn.as_ptr() } else { std::ptr::null() },
                n_learn,
                if n_learn > 0 { learn_nbrs.as_ptr() } else { std::ptr::null() },
                k_nbrs as i32,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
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
        let mut out = vec![SearchResult { id: 0, distance: 0.0 }; k];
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

    pub fn query_batch(
        &self,
        queries: &[f32],
        nq: usize,
        cfg: &SearchConfig,
    ) -> Result<Vec<Vec<SearchResult>>> {
        if nq == 0 {
            return Ok(Vec::new());
        }
        let k = cfg.k.max(1);
        let cs = cfg.to_c();
        let mut out = vec![SearchResult { id: 0, distance: 0.0 }; nq * k];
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
        let mut out = vec![SearchResult { id: 0, distance: 0.0 }; k];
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

    pub fn query_binary_batch(
        &self,
        queries: &[u8],
        nq: usize,
        cfg: &SearchConfig,
    ) -> Result<Vec<Vec<SearchResult>>> {
        if nq == 0 {
            return Ok(Vec::new());
        }
        let k = cfg.k.max(1);
        let cs = cfg.to_c();
        let mut out = vec![SearchResult { id: 0, distance: 0.0 }; nq * k];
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

    pub fn save_unified(&self, dir: &str) -> Result<()> {
        let cdir = CString::new(dir).map_err(|_| Error::C("dir contains null byte".into()))?;
        let rc = unsafe { arcflare_save_unified(self.ptr, cdir.as_ptr()) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }
}

#[cfg(test)]
mod unified_tests {
    use super::*;
    use crate::config::{Config, Metric, SearchConfig};

    #[test]
    fn test_unified_dense_and_save_load() {
        let n = 300usize;
        let d = 32usize;
        let mut data = vec![0.0f32; n * d];
        let mut s: u64 = 42;
        for v in data.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = ((s >> 33) as f32) * 1e-9;
        }
        let cfg = Config::new(d, Metric::L2).m(16).ef_construction(100);
        let idx = Index::create(&cfg).unwrap();
        idx.build(&data).unwrap();
        assert_eq!(idx.size(), n);

        let sc = SearchConfig::new(5, 64);
        let res = idx.query(&data[..d], &sc).unwrap();
        assert!(!res.is_empty() && res[0].id == 0);

        let dir = "/tmp/af_rust_unified_dense";
        let _ = std::fs::remove_dir_all(dir);
        idx.save_unified(dir).unwrap();
        let loaded = Index::open(dir).unwrap();
        let res2 = loaded.query(&data[..d], &sc).unwrap();
        assert!(!res2.is_empty() && res2[0].id == 0);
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
        let cfg = Config::new(bits, Metric::Hamming).m(16).ef_construction(100);
        let idx = Index::create(&cfg).unwrap();
        idx.build_binary(&data).unwrap();
        assert_eq!(idx.size(), n);

        let sc = SearchConfig::new(5, 64);
        let res = idx.query_binary(&data[3 * row_bytes..4 * row_bytes], &sc).unwrap();
        assert!(!res.is_empty() && res[0].id == 3 && res[0].distance == 0.0);
    }
}

impl Drop for Index {
    fn drop(&mut self) {
        unsafe { arcflare_free(self.ptr) };
    }
}
