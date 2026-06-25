use arcflare_sys::ArcFlare_SearchParams;

pub struct SearchParams(pub(crate) ArcFlare_SearchParams);

pub struct SearchParamsBuilder(ArcFlare_SearchParams);

impl SearchParamsBuilder {
    pub fn new() -> Self {
        let inner = unsafe { arcflare_sys::arcflare_params_default() };
        Self(inner)
    }

    pub fn k(mut self, v: i32) -> Self                        { self.0.k = v; self }
    pub fn ef(mut self, v: i32) -> Self                       { self.0.ef = v; self }
    pub fn max_visits(mut self, v: i32) -> Self               { self.0.max_visits = v; self }
    pub fn gamma_enq(mut self, v: f32) -> Self                { self.0.gamma_enq = v; self }
    pub fn gamma_term(mut self, v: f32) -> Self               { self.0.gamma_term = v; self }
    pub fn k_prime_factor(mut self, v: f32) -> Self           { self.0.k_prime_factor = v; self }
    pub fn rerank_factor(mut self, v: i32) -> Self            { self.0.rerank_factor = v; self }
    pub fn rerank_n(mut self, v: i32) -> Self                 { self.0.rerank_n = v; self }
    pub fn refine_mult(mut self, v: i32) -> Self              { self.0.refine_mult = v; self }
    pub fn rerank_sq8(mut self, v: i32) -> Self               { self.0.rerank_sq8 = v; self }
    pub fn n_cluster_probe(mut self, v: i32) -> Self          { self.0.n_cluster_probe = v; self }
    pub fn n_probe(mut self, v: i32) -> Self                  { self.0.n_probe = v; self }
    pub fn seeds(mut self, v: i32) -> Self                    { self.0.seeds = v; self }
    pub fn n_cluster_seeds(mut self, v: i32) -> Self          { self.0.n_cluster_seeds = v; self }
    pub fn seeds_per_cluster(mut self, v: i32) -> Self        { self.0.seeds_per_cluster = v; self }
    pub fn seed_cap_topk(mut self, v: bool) -> Self           { self.0.seed_cap_topk = v as i32; self }
    pub fn term_eps(mut self, v: f32) -> Self                 { self.0.term_eps = v; self }
    pub fn term_eps_fp16(mut self, v: f32) -> Self            { self.0.term_eps_fp16 = v; self }
    pub fn cap_cluster_members(mut self, v: i32) -> Self      { self.0.cap_cluster_members = v; self }
    pub fn pool_extra(mut self, v: i32) -> Self               { self.0.pool_extra = v; self }
    pub fn adaptive_ef_threshold(mut self, v: f32) -> Self    { self.0.adaptive_ef_threshold = v; self }
    pub fn adaptive_ef_extended(mut self, v: i32) -> Self     { self.0.adaptive_ef_extended = v; self }
    pub fn angular_expand_n(mut self, v: i32) -> Self         { self.0.angular_expand_n = v; self }

    pub fn build(self) -> SearchParams { SearchParams(self.0) }
}

impl Default for SearchParamsBuilder {
    fn default() -> Self { Self::new() }
}
