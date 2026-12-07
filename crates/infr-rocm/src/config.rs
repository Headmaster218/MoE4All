//! ROCm-local configuration structs (restored from `infr-core` commit `0d7139b6c`).

fn env_presence(name: &str) -> Option<bool> {
    std::env::var_os(name).map(|_| true)
}

fn env_presence_inv(name: &str) -> Option<bool> {
    std::env::var_os(name).map(|_| false)
}

fn env_flag(name: &str) -> Option<bool> {
    std::env::var(name).ok().map(|s| {
        let t = s.trim();
        !t.is_empty() && t != "0" && !t.eq_ignore_ascii_case("false")
    })
}

fn env_text_trimmed(name: &str) -> Option<String> {
    std::env::var(name).ok().and_then(|s| {
        let t = s.trim();
        if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        }
    })
}

fn env_num<T: std::str::FromStr>(name: &str) -> Option<T> {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse::<T>().ok())
}

#[derive(Clone, Debug)]
pub struct RocmCfg {
    pub wmma_tile: Option<String>,
    pub no_wmma: bool,
    pub i8: bool,
    pub pipe: bool,
    pub coop: bool,
    pub coop_tile: Option<String>,
    pub blas: bool,
    pub no_blas: bool,
    pub fuse_add: bool,
    pub fuse_norm: bool,
    pub fuse_kv_write: bool,
    pub module_cache: bool,
    pub moe_id_rows: usize,
    pub moe_bucket: bool,
    pub attn_flash: bool,
    pub attn_pf: bool,
    pub attn_split_flash: bool,
    pub attn_flash_wmma: bool,
    pub a_global: bool,
    pub mmq: bool,
}

impl Default for RocmCfg {
    fn default() -> Self {
        Self {
            wmma_tile: None,
            no_wmma: false,
            i8: true,
            pipe: true,
            coop: false,
            coop_tile: None,
            blas: false,
            no_blas: false,
            fuse_add: true,
            fuse_norm: true,
            fuse_kv_write: true,
            module_cache: true,
            moe_id_rows: 128,
            moe_bucket: true,
            attn_flash: true,
            attn_pf: true,
            attn_split_flash: true,
            attn_flash_wmma: false,
            a_global: false,
            mmq: true,
        }
    }
}

impl RocmCfg {
    pub fn from_env() -> Self {
        let mut r = Self::default();
        if let Some(v) = env_text_trimmed("INFR_ROCM_WMMA_TILE") {
            r.wmma_tile = Some(v);
        }
        if let Some(v) = env_presence("INFR_ROCM_NO_WMMA") {
            r.no_wmma = v;
        }
        if let Some(v) = env_presence_inv("INFR_ROCM_NO_I8") {
            r.i8 = v;
        }
        if let Some(v) = env_presence_inv("INFR_ROCM_NO_PIPE") {
            r.pipe = v;
        }
        if let Some(v) = env_presence("INFR_ROCM_COOP") {
            r.coop = v;
        }
        if let Some(v) = env_text_trimmed("INFR_ROCM_COOP_TILE") {
            r.coop_tile = Some(v);
        }
        if let Some(v) = env_presence("INFR_ROCM_BLAS") {
            r.blas = v;
        }
        if let Some(v) = env_presence("INFR_ROCM_NO_BLAS") {
            r.no_blas = v;
        }
        if let Some(v) = env_presence_inv("INFR_ROCM_NO_FUSE_ADD") {
            r.fuse_add = v;
        }
        if let Some(v) = env_presence_inv("INFR_ROCM_NO_FUSE_NORM") {
            r.fuse_norm = v;
        }
        if let Some(v) = env_presence("INFR_ROCM_MMQ") {
            r.mmq = v;
        }
        if let Some(v) = env_presence("INFR_ROCM_A_GLOBAL") {
            r.a_global = v;
        }
        r
    }
}

#[derive(Clone, Debug, Default)]
pub struct RocmPagingCfg {
    pub rocm_weight_overflow: bool,
    pub rocm_weight_vram_mb: Option<u64>,
    pub rocm_weight_reserve_mb: Option<u64>,
    pub rocm_no_overlap: bool,
    pub rocm_prefetch_slots: Option<usize>,
    pub rocm_prefetch_max_bank_mb: Option<usize>,
    pub rocm_prefetch_off: bool,
    pub rocm_prefetch_stats: bool,
}

impl RocmPagingCfg {
    pub fn from_env() -> Self {
        let mut p = Self::default();
        if let Some(v) = env_flag("INFR_ROCM_WEIGHT_OVERFLOW") {
            p.rocm_weight_overflow = v;
        }
        if let Some(v) = env_num::<u64>("INFR_ROCM_WEIGHT_VRAM_MB") {
            p.rocm_weight_vram_mb = Some(v);
        }
        if let Some(v) = env_num::<u64>("INFR_ROCM_WEIGHT_OVERFLOW_RESERVE_MB") {
            p.rocm_weight_reserve_mb = Some(v);
        }
        if let Some(v) = env_presence("INFR_ROCM_PAGER_NOOVERLAP") {
            p.rocm_no_overlap = v;
        }
        if let Some(v) = env_num::<usize>("INFR_ROCM_WEIGHT_PREFETCH_SLOTS") {
            p.rocm_prefetch_slots = Some(v);
        }
        if let Some(v) = env_num::<usize>("INFR_ROCM_WEIGHT_PREFETCH_MAX_BANK_MB") {
            p.rocm_prefetch_max_bank_mb = Some(v);
        }
        if let Some(v) = env_presence("INFR_ROCM_WEIGHT_PREFETCH_OFF") {
            p.rocm_prefetch_off = v;
        }
        if let Some(v) = env_presence("INFR_ROCM_WEIGHT_PREFETCH_STATS") {
            p.rocm_prefetch_stats = v;
        }
        p
    }
}
