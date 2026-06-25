use crate::error::{last_error, Error, Result};
use crate::params::SearchParams;
use arcflare_sys::*;
use std::ffi::CString;

#[derive(Debug, Clone, Copy)]
pub struct SearchResult {
    pub id: u32,
    pub distance: f32,
}

pub struct Index {
    ptr: *mut ArcFlare_Index,
    dim: usize,
}

unsafe impl Send for Index {}
unsafe impl Sync for Index {}

impl Index {
    pub fn new(
        dim: i32,
        alpha: f32,
        max_edges: i32,
        angular: bool,
        k_clusters: i32,
        n_entry_points: i32,
        n_cluster_seeds: i32,
    ) -> Result<Self> {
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
        Ok(Self { ptr, dim: dim as usize })
    }

    pub fn build_from_data(
        &self,
        data: &[f32],
        n: i32,
        n_threads: i32,
        batch_size: i32,
    ) -> Result<()> {
        let rc = unsafe {
            arcflare_build_from_data(self.ptr, data.as_ptr(), n, n_threads, batch_size)
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn insert_batch(&self, data: &[f32], n: i32, n_threads: i32) -> Result<()> {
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

    pub fn build_sq4sq2_only(&self) -> Result<()> {
        let rc = unsafe { arcflare_build_sq4sq2_only(self.ptr) };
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
        let cdir = CString::new(dir).unwrap();
        let rc = unsafe { arcflare_save(self.ptr, cdir.as_ptr()) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn load(dir: &str) -> Result<Self> {
        let cdir = CString::new(dir).unwrap();
        let mut ptr: *mut ArcFlare_Index = std::ptr::null_mut();
        let rc = unsafe { arcflare_load(&mut ptr, cdir.as_ptr()) };
        if rc != 0 {
            return Err(last_error());
        }
        if ptr.is_null() {
            return Err(Error::NullPointer);
        }
        let dim = unsafe { arcflare_dim(ptr) } as usize;
        Ok(Self { ptr, dim })
    }

    pub fn search(&self, query: &[f32], params: &SearchParams) -> Result<Vec<SearchResult>> {
        let k = params.0.k as usize;
        let mut buf = vec![ArcFlare_SearchResult { id: 0, distance: 0.0 }; k];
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
            .map(|r| SearchResult { id: r.id, distance: r.distance })
            .collect())
    }

    pub fn search_batch(
        &self,
        queries: &[f32],
        nq: i32,
        n_threads: i32,
        params: &SearchParams,
    ) -> Result<Vec<SearchResult>> {
        let k = params.0.k as usize;
        let mut buf =
            vec![ArcFlare_SearchResult { id: 0, distance: 0.0 }; nq as usize * k];
        let rc = unsafe {
            arcflare_search_batch(
                self.ptr,
                queries.as_ptr(),
                nq,
                &params.0,
                buf.as_mut_ptr(),
                k as i32,
                n_threads,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(buf
            .into_iter()
            .map(|r| SearchResult { id: r.id, distance: r.distance })
            .collect())
    }

    /// Zero-alloc variant: writes into caller-provided buffer.
    pub fn search_batch_into(
        &self,
        queries: &[f32],
        nq: i32,
        n_threads: i32,
        params: &SearchParams,
        out: &mut Vec<SearchResult>,
    ) -> Result<()> {
        let k = params.0.k as usize;
        let mut buf =
            vec![ArcFlare_SearchResult { id: 0, distance: 0.0 }; nq as usize * k];
        let rc = unsafe {
            arcflare_search_batch(
                self.ptr,
                queries.as_ptr(),
                nq,
                &params.0,
                buf.as_mut_ptr(),
                k as i32,
                n_threads,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        out.clear();
        out.extend(buf.into_iter().map(|r| SearchResult { id: r.id, distance: r.distance }));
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
            arcflare_rebuild_self(self.ptr, k_search, gamma, n_threads, new_alpha, new_max_edges)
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
        let rc = unsafe {
            arcflare_rebuild_multi_tier(self.ptr, k_clusters, routing_pq_m, n_threads)
        };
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
        let cmode = CString::new(mode).unwrap();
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
}

impl Drop for Index {
    fn drop(&mut self) {
        unsafe { arcflare_free(self.ptr) };
    }
}
