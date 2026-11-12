//! Device-local ownership without renumbering model layers or graph handles.

use std::ops::Range;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LayerScope {
    pub layers: Range<usize>,
    pub total_layers: usize,
}

impl LayerScope {
    pub fn kv_bytes(
        &self,
        cfg: &crate::Config,
        ctx: usize,
        ring: bool,
        ubatch: usize,
        k: infr_core::DType,
        v: infr_core::DType,
    ) -> u64 {
        let mut bytes = super::kv_bytes_estimate_fmt(cfg, ctx, ring, ubatch, k, v);
        for layer in (0..cfg.n_layer).filter(|layer| !self.layers.contains(layer)) {
            let (kb, vb) = super::layer_state_bytes(cfg, layer, ctx, ring, ubatch, k, v);
            let checkpoints = if cfg.is_recurrent_layer(layer) {
                (kb + vb) as u64 * super::TURN_CHECKPOINT_COUNT as u64
            } else {
                0
            };
            bytes = bytes
                .saturating_sub((kb + vb) as u64)
                .saturating_sub(super::qsa_cache_bytes(cfg, layer, ctx) as u64)
                .saturating_sub(checkpoints);
        }
        // A stage always carries HC residuals, but only PLE-owning stages have PLE buffers.
        if cfg.qwen4exp && !self.layers.clone().any(|layer| cfg.is_ple_layer(layer)) {
            let history = cfg.ple_conv_kernel.saturating_sub(1)
                * cfg.ple_ngram_size
                * cfg.hc_mult
                * cfg.n_embd
                * 4;
            let input = cfg.ple_head_dim
                * cfg.ple_ngram_size.saturating_sub(1)
                * cfg.ple_heads_per_ngram
                * 4;
            bytes =
                bytes.saturating_sub((history * (1 + super::TURN_CHECKPOINT_COUNT) + input) as u64);
        }
        bytes
    }

    pub fn owns_weight(&self, name: &str) -> bool {
        if let Some(layer) = name
            .strip_prefix("blk.")
            .and_then(|tail| tail.split('.').next())
            .and_then(|layer| layer.parse::<usize>().ok())
        {
            self.layers.contains(&layer)
        } else if name.starts_with("token_embd") {
            // The last stage may use tied embeddings as its output projection.
            self.layers.start == 0 || self.layers.end == self.total_layers
        } else if name.starts_with("output") {
            self.layers.end == self.total_layers
        } else {
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ownership_preserves_global_layer_numbers_and_boundary_weights() {
        let scopes = [0..7, 7..25, 25..40].map(|layers| LayerScope {
            layers,
            total_layers: 40,
        });
        for layer in 0..40 {
            let name = format!("blk.{layer}.ffn_gate_exps.weight");
            assert_eq!(
                scopes
                    .iter()
                    .filter(|scope| scope.owns_weight(&name))
                    .count(),
                1
            );
        }
        assert!(scopes[0].owns_weight("token_embd.weight"));
        assert!(!scopes[1].owns_weight("token_embd.weight"));
        assert!(scopes[2].owns_weight("token_embd.weight"));
        assert!(!scopes[0].owns_weight("output_norm.weight"));
        assert!(scopes[2].owns_weight("output_norm.weight"));
    }
}
