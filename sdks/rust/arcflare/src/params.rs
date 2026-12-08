use arcflare_sys::ArcFlare_SearchParams;

pub struct SearchParams(pub(crate) ArcFlare_SearchParams);

pub struct SearchParamsBuilder(ArcFlare_SearchParams);

impl SearchParamsBuilder {
    pub fn new() -> Self {
        let inner = unsafe { arcflare_sys::arcflare_params_default() };
        Self(inner)
    }

    pub fn k(mut self, v: i32) -> Self {
        self.0.k = v;
        self
    }
    pub fn ef(mut self, v: i32) -> Self {
        self.0.ef = v;
        self
    }
    pub fn max_visits(mut self, v: i32) -> Self {
        self.0.max_visits = v;
        self
    }
    pub fn rerank_factor(mut self, v: i32) -> Self {
        self.0.rerank_factor = v;
        self
    }
    pub fn rerank_n(mut self, v: i32) -> Self {
        self.0.rerank_n = v;
        self
    }
    pub fn n_cluster_probe(mut self, v: i32) -> Self {
        self.0.n_cluster_probe = v;
        self
    }
    pub fn n_probe(mut self, v: i32) -> Self {
        self.0.n_probe = v;
        self
    }
    pub fn seeds(mut self, v: i32) -> Self {
        self.0.seeds = v;
        self
    }
    pub fn n_cluster_seeds(mut self, v: i32) -> Self {
        self.0.n_cluster_seeds = v;
        self
    }
    pub fn term_eps(mut self, v: f32) -> Self {
        self.0.term_eps = v;
        self
    }
    pub fn cap_cluster_members(mut self, v: i32) -> Self {
        self.0.cap_cluster_members = v;
        self
    }

    pub fn build(self) -> SearchParams {
        SearchParams(self.0)
    }
}

impl Default for SearchParamsBuilder {
    fn default() -> Self {
        Self::new()
    }
}
