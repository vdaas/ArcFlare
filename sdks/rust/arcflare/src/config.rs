use arcflare_sys::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Metric {
    L2 = 0,
    Cosine = 1,
    InnerProduct = 2,
    Hamming = 3,
}

/// Navigation quantizer selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Quantization {
    /// SQ4U for dense metrics (PerDimSQ8 for InnerProduct when dim <= 256), packed binary for Hamming.
    Auto = 0,
    /// 4-bit symmetric scalar quantization + fast-scan (peak QPS default).
    Sq4u = 1,
    /// Per-dimension 8-bit quantization (strong on OOD / high-dim IP).
    PerDimSq8 = 2,
    /// Uncompressed FP16 beam (no extra quantization store).
    Fp16 = 3,
    /// Opt-in 1-bit inline RaBitQ (~4x lower quantizer RAM).
    RaBitQ1 = 4,
    /// Opt-in ExRaBitQ (1+3 bit) full-dim quantization (high-intrinsic-D / max recall).
    RaBitQ4 = 5,
    /// Opt-in 7-bit unsigned affine quantization (L2 / Cosine).
    Uint7 = 6,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ReorderMode {
    Auto = 0,
    None = 1,
    Bfs = 2,
    Rcm = 3,
    Gorder = 4,
}

impl ReorderMode {
    fn from_c(v: ArcFlare_ReorderMode) -> Self {
        match v {
            x if x == ArcFlare_ReorderMode_ARCFLARE_REORDER_NONE => Self::None,
            x if x == ArcFlare_ReorderMode_ARCFLARE_REORDER_BFS => Self::Bfs,
            x if x == ArcFlare_ReorderMode_ARCFLARE_REORDER_RCM => Self::Rcm,
            x if x == ArcFlare_ReorderMode_ARCFLARE_REORDER_GORDER => Self::Gorder,
            _ => Self::Auto,
        }
    }
}

/// Rarely tuned build-time parameters.
#[derive(Debug, Clone)]
pub struct AdvancedConfig {
    pub alpha: f32,
    pub m0: i32,
    pub upper_m: i32,
    pub keep_pruned: bool,
    pub pca_dim: i32,
    pub reorder: bool,
    pub reorder_mode: ReorderMode,
    pub seed: u64,
    pub n_threads: i32,
    pub batch_size: i32,
    pub k_clusters: i32,
    pub n_entry_points: i32,
    pub n_cluster_seeds: i32,
    pub ood_k_use: i32,
    pub ood_max_extra_deg: i32,
    pub ood_max_total_deg: i32,
}

impl Default for AdvancedConfig {
    fn default() -> Self {
        let c = unsafe { arcflare_advanced_config_default() };
        Self {
            alpha: c.alpha,
            m0: c.m0,
            upper_m: c.upper_m,
            keep_pruned: c.keep_pruned != 0,
            pca_dim: c.pca_dim,
            reorder: c.reorder != 0,
            reorder_mode: ReorderMode::from_c(c.reorder_mode),
            seed: c.seed,
            n_threads: c.n_threads,
            batch_size: c.batch_size,
            k_clusters: c.k_clusters,
            n_entry_points: c.n_entry_points,
            n_cluster_seeds: c.n_cluster_seeds,
            ood_k_use: c.ood_k_use,
            ood_max_extra_deg: c.ood_max_extra_deg,
            ood_max_total_deg: c.ood_max_total_deg,
        }
    }
}

/// Primary index construction configuration.
/// For `Metric::Hamming`, `dimension` is the number of bits (must be divisible by 8).
#[derive(Debug, Clone)]
pub struct Config {
    pub dimension: usize,
    pub metric: Metric,
    pub m: i32,
    pub ef_construction: i32,
    pub quantization: Quantization,
    pub advanced: AdvancedConfig,
}

impl Config {
    #[must_use]
    pub fn new(dimension: usize, metric: Metric) -> Self {
        Self {
            dimension,
            metric,
            m: 24,
            ef_construction: 200,
            quantization: Quantization::Auto,
            advanced: AdvancedConfig::default(),
        }
    }

    #[must_use]
    pub fn m(mut self, m: i32) -> Self {
        self.m = m;
        self
    }

    #[must_use]
    pub fn ef_construction(mut self, efc: i32) -> Self {
        self.ef_construction = efc;
        self
    }

    #[must_use]
    pub fn quantization(mut self, q: Quantization) -> Self {
        self.quantization = q;
        self
    }

    #[must_use]
    pub fn advanced(mut self, adv: AdvancedConfig) -> Self {
        self.advanced = adv;
        self
    }

    pub(crate) fn to_c(&self) -> ArcFlare_Config {
        ArcFlare_Config {
            dimension: self.dimension as i32,
            metric: self.metric as ArcFlare_Metric,
            m: self.m,
            ef_construction: self.ef_construction,
            quantization: self.quantization as ArcFlare_Quantization,
            advanced: ArcFlare_AdvancedConfig {
                alpha: self.advanced.alpha,
                m0: self.advanced.m0,
                upper_m: self.advanced.upper_m,
                keep_pruned: self.advanced.keep_pruned as i32,
                pca_dim: self.advanced.pca_dim,
                reorder: self.advanced.reorder as i32,
                reorder_mode: self.advanced.reorder_mode as ArcFlare_ReorderMode,
                seed: self.advanced.seed,
                n_threads: self.advanced.n_threads,
                batch_size: self.advanced.batch_size,
                k_clusters: self.advanced.k_clusters,
                n_entry_points: self.advanced.n_entry_points,
                n_cluster_seeds: self.advanced.n_cluster_seeds,
                ood_k_use: self.advanced.ood_k_use,
                ood_max_extra_deg: self.advanced.ood_max_extra_deg,
                ood_max_total_deg: self.advanced.ood_max_total_deg,
            },
        }
    }
}

/// Rarely tuned per-query search parameters.
#[derive(Debug, Clone)]
pub struct AdvancedSearchConfig {
    pub rerank_n: i32,
    pub term_eps: f32,
    pub hnsw_seed: bool,
    pub pf2hop: bool,
    pub n_probe: i32,
    pub max_visits: i32,
    pub rerank_factor: i32,
    pub n_cluster_probe: i32,
    pub n_cluster_seeds: i32,
    pub cap_cluster_members: i32,
    pub adaptive_probe_ratio: f32,
    pub presort_seed_mult: i32,
    pub scan_reorder: i32,
}

impl Default for AdvancedSearchConfig {
    fn default() -> Self {
        let c = unsafe { arcflare_advanced_search_config_default() };
        Self {
            rerank_n: c.rerank_n,
            term_eps: c.term_eps,
            hnsw_seed: c.hnsw_seed != 0,
            pf2hop: c.pf2hop != 0,
            n_probe: c.n_probe,
            max_visits: c.max_visits,
            rerank_factor: c.rerank_factor,
            n_cluster_probe: c.n_cluster_probe,
            n_cluster_seeds: c.n_cluster_seeds,
            cap_cluster_members: c.cap_cluster_members,
            adaptive_probe_ratio: c.adaptive_probe_ratio,
            presort_seed_mult: c.presort_seed_mult,
            scan_reorder: c.scan_reorder,
        }
    }
}

/// Primary per-query search configuration.
#[derive(Debug, Clone)]
pub struct SearchConfig {
    pub k: usize,
    pub ef: i32,
    pub n_threads: i32,
    pub advanced: AdvancedSearchConfig,
}

impl SearchConfig {
    #[must_use]
    pub fn new(k: usize, ef: i32) -> Self {
        Self {
            k,
            ef,
            n_threads: 0,
            advanced: AdvancedSearchConfig::default(),
        }
    }

    #[must_use]
    pub fn n_threads(mut self, n_threads: i32) -> Self {
        self.n_threads = n_threads;
        self
    }

    #[must_use]
    pub fn advanced(mut self, adv: AdvancedSearchConfig) -> Self {
        self.advanced = adv;
        self
    }

    pub(crate) fn to_c(&self) -> ArcFlare_SearchConfig {
        ArcFlare_SearchConfig {
            k: self.k as i32,
            ef: self.ef,
            n_threads: self.n_threads,
            advanced: ArcFlare_AdvancedSearchConfig {
                rerank_n: self.advanced.rerank_n,
                term_eps: self.advanced.term_eps,
                hnsw_seed: self.advanced.hnsw_seed as i32,
                pf2hop: self.advanced.pf2hop as i32,
                n_probe: self.advanced.n_probe,
                max_visits: self.advanced.max_visits,
                rerank_factor: self.advanced.rerank_factor,
                n_cluster_probe: self.advanced.n_cluster_probe,
                n_cluster_seeds: self.advanced.n_cluster_seeds,
                cap_cluster_members: self.advanced.cap_cluster_members,
                adaptive_probe_ratio: self.advanced.adaptive_probe_ratio,
                presort_seed_mult: self.advanced.presort_seed_mult,
                scan_reorder: self.advanced.scan_reorder,
            },
        }
    }
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self::new(10, 0)
    }
}
