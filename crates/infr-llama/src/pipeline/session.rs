//! Device-independent admission policy for reusable logical sessions.
//!
//! A plan is committed by every device before its prefix is published. Only idle,
//! completed sessions are sources; active GPU state is never read by admission.

use std::collections::BTreeMap;
use std::sync::Arc;

use super::SessionId;

#[derive(Clone, Debug)]
pub struct SessionPreparation {
    pub session: SessionId,
    pub source: Option<SessionId>,
    pub recycle: Option<SessionId>,
    /// Retain the source for other lanes when another physical slot is available.
    pub copy_source: bool,
    pub prompt: Arc<Vec<u32>>,
    pub checkpoint_boundaries: [Option<usize>; crate::seam::TURN_CHECKPOINT_COUNT],
    pub multimodal: Option<Arc<crate::seam::MropePlan>>,
    /// A failed/mismatched preparation can reset all shards before any forward runs.
    pub reset: bool,
    pub allow_cold: bool,
    pub host_selector: Option<Arc<dyn super::HostTokenSelector>>,
    pub synthetic: bool,
    pub prefill_rows: Option<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct PreparedSession {
    pub prefill_rows: Option<usize>,
    pub cached_tokens: usize,
    pub checkpoint_boundaries: Vec<usize>,
}

struct IdleSession {
    tokens: Arc<Vec<u32>>,
    multimodal_key: Option<[u8; 32]>,
    used: u64,
}

pub(super) struct SessionCatalog {
    slots: usize,
    clock: u64,
    idle: BTreeMap<SessionId, IdleSession>,
    allow_cold: bool,
    pinned: BTreeMap<usize, SessionId>,
}

impl SessionCatalog {
    pub fn new(slots: usize) -> Self {
        Self {
            slots,
            clock: 0,
            idle: BTreeMap::new(),
            allow_cold: true,
            pinned: BTreeMap::new(),
        }
    }

    pub fn clear(&mut self, benchmark: bool) -> Vec<SessionId> {
        self.allow_cold = !benchmark;
        self.pinned.clear();
        std::mem::take(&mut self.idle).into_keys().collect()
    }

    pub fn pin(&mut self, lane: usize, session: SessionId) {
        self.pinned.insert(lane, session);
    }

    /// All devices have completed parking this frontier before it becomes visible.
    #[cfg(test)]
    pub fn park(&mut self, session: SessionId, tokens: Arc<Vec<u32>>) {
        self.park_multimodal(session, tokens, None);
    }

    pub fn park_multimodal(
        &mut self,
        session: SessionId,
        tokens: Arc<Vec<u32>>,
        multimodal: Option<&crate::seam::MropePlan>,
    ) {
        // An empty frontier still owns a physical slot (e.g. one-token Prefill). Keep it
        // recyclable even though it cannot serve as a prefix source.
        self.clock = self.clock.saturating_add(1);
        self.idle.insert(
            session,
            IdleSession {
                tokens,
                used: self.clock,
                multimodal_key: multimodal_key(multimodal),
            },
        );
    }

    /// Only one preparation transaction may be outstanding. This keeps source and
    /// victim ownership identical across devices, including cancellation and errors.
    #[cfg(test)]
    pub fn plan(
        &mut self,
        session: SessionId,
        prompt: Arc<Vec<u32>>,
        active: usize,
        multimodal: Option<Arc<crate::seam::MropePlan>>,
        checkpoints: [Option<usize>; crate::seam::TURN_CHECKPOINT_COUNT],
    ) -> SessionPreparation {
        self.plan_with_lane(session, prompt, active, multimodal, checkpoints, None)
    }

    pub fn plan_with_lane(
        &mut self,
        session: SessionId,
        prompt: Arc<Vec<u32>>,
        active: usize,
        multimodal: Option<Arc<crate::seam::MropePlan>>,
        checkpoints: [Option<usize>; crate::seam::TURN_CHECKPOINT_COUNT],
        lane: Option<usize>,
    ) -> SessionPreparation {
        // Image-pad IDs alone are insufficient. Include the actual projected rows and their
        // positions so a new image cannot reuse an old image's KV, while text extensions can.
        let key = multimodal_key(multimodal.as_deref());
        let pinned = |id| self.pinned.values().any(|&pinned| id == pinned);
        let source = self
            .idle
            .iter()
            .filter(|(_, state)| state.multimodal_key == key)
            .map(|(&id, state)| {
                let score = state
                    .tokens
                    .iter()
                    .zip(prompt.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                (id, score, state.used)
            })
            .filter(|(id, score, _)| {
                *score >= 16 || (*score > 0 && self.idle[id].tokens.len() == *score)
            })
            .max_by_key(|&(id, score, used)| (score, !pinned(id), used, id))
            .map(|(id, _, _)| id);
        let free = self.slots.saturating_sub(active + self.idle.len());
        let own = lane.and_then(|lane| self.pinned.get(&lane)).copied();
        let claim_source = lane.is_none() && source.is_some_and(pinned);
        let victim = own.or_else(|| {
            (free == 0 && !claim_source)
                .then(|| {
                    self.idle
                        .iter()
                        .filter(|(&id, _)| {
                            Some(id) != source
                                && (!pinned(id) || (lane.is_none() && source.is_none()))
                        })
                        .min_by_key(|(&id, state)| (state.used, id))
                        .map(|(&id, _)| id)
                })
                .flatten()
        });
        let copy_source =
            !claim_source && source.is_some() && source != own && (free > 0 || victim.is_some());
        let recycle = if claim_source {
            source
        } else {
            victim.or_else(|| (!copy_source).then_some(source).flatten())
        };
        if let Some(id) = recycle {
            self.idle.remove(&id);
            self.pinned.retain(|_, pinned| *pinned != id);
        }
        SessionPreparation {
            session,
            source,
            recycle,
            copy_source,
            prompt,
            multimodal,
            checkpoint_boundaries: checkpoints,
            reset: false,
            allow_cold: self.allow_cold,
            host_selector: None,
            synthetic: false,
            prefill_rows: None,
        }
    }
}

fn multimodal_key(plan: Option<&crate::seam::MropePlan>) -> Option<[u8; 32]> {
    use sha2::{Digest, Sha256};
    plan.map(|plan| {
        let mut hash = Sha256::new();
        hash.update([u8::from(plan.has_linear_positions())]);
        hash.update((plan.spans.len() as u64).to_le_bytes());
        for span in &plan.spans {
            hash.update((span.start as u64).to_le_bytes());
            hash.update((span.n_tokens as u64).to_le_bytes());
            hash.update(bytemuck::cast_slice(span.embeds.as_slice()));
            if !plan.has_linear_positions() {
                hash.update(bytemuck::cast_slice(
                    &plan.prompt_pos4[span.start * 4..(span.start + span.n_tokens) * 4],
                ));
            }
        }
        hash.finalize().into()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_image_session_key_preserves_prefix_reuse_and_distinguishes_positions() {
        let mut plan = crate::seam::MropePlan {
            spans: vec![crate::seam::ImageSpanEmbeds {
                start: 2,
                n_tokens: 2,
                embeds: Arc::new(vec![1., 2., 3., 4.]),
            }],
            prompt_pos4: vec![],
            decode_base: 6,
        };
        let key = multimodal_key(Some(&plan));
        assert_eq!(key, multimodal_key(Some(&plan.clone())));
        let mut cache = SessionCatalog::new(2);
        cache.park_multimodal(SessionId(0), Arc::new(vec![7; 6]), Some(&plan));
        // Appending text does not change image-prefix positions and must retain cache reuse.
        plan.decode_base = 8;
        assert_eq!(key, multimodal_key(Some(&plan)));
        let preparation = cache.plan(
            SessionId(1),
            Arc::new(vec![7; 8]),
            0,
            Some(Arc::new(plan.clone())),
            [None; 2],
        );
        assert_eq!(preparation.source, Some(SessionId(0)));
        plan.spans[0].embeds = Arc::new(vec![1., 2., 3., 5.]);
        assert_ne!(key, multimodal_key(Some(&plan)));
        plan.spans[0].embeds = Arc::new(vec![1., 2., 3., 4.]);
        plan.prompt_pos4 = (0..6).flat_map(|p| [p, p, p, 0]).collect();
        assert_ne!(key, multimodal_key(Some(&plan)));
    }

    #[test]
    fn prefix_clones_until_the_last_free_slot_then_moves_source() {
        for slots in [1, 2, 4, 8] {
            let mut cache = SessionCatalog::new(slots);
            let base = Arc::new(vec![7; 32]);
            cache.park(SessionId(0), base.clone());
            for active in 0..slots {
                let plan = cache.plan(
                    SessionId(10 + active as u64),
                    base.clone(),
                    active,
                    None,
                    [None; 2],
                );
                assert_eq!(plan.source, Some(SessionId(0)));
                assert_eq!(plan.copy_source, active + 1 < slots);
            }
            assert!(cache.idle.is_empty());
        }
    }

    #[test]
    fn unrelated_request_recycles_oldest_without_treating_it_as_a_source() {
        let mut cache = SessionCatalog::new(2);
        cache.park(SessionId(1), Arc::new(vec![1; 32]));
        cache.park(SessionId(2), Arc::new(vec![2; 32]));
        let plan = cache.plan(SessionId(3), Arc::new(vec![3; 32]), 0, None, [None; 2]);
        assert_eq!(plan.source, None);
        assert_eq!(plan.recycle, Some(SessionId(1)));
        assert!(!plan.copy_source);
    }

    #[test]
    fn prepared_lanes_keep_their_frontiers_and_last_lane_consumes_the_common_source() {
        for slots in [1, 2, 4, 8] {
            let mut cache = SessionCatalog::new(slots);
            let base = Arc::new(vec![7; 32]);
            cache.park(SessionId(0), base.clone());
            for lane in 0..slots {
                let mut prompt = base.as_ref().clone();
                prompt.push(100 + lane as u32);
                let id = SessionId(10 + lane as u64);
                let plan = cache.plan_with_lane(
                    id,
                    Arc::new(prompt.clone()),
                    0,
                    None,
                    [None; 2],
                    Some(lane),
                );
                assert_eq!(plan.source, Some(SessionId(0)));
                assert_eq!(plan.copy_source, lane + 1 < slots);
                cache.park(id, Arc::new(prompt));
                cache.pin(lane, id);
            }
            assert_eq!(cache.idle.len(), slots);
            for active in 0..slots {
                let mut prompt = base.as_ref().clone();
                prompt.extend([100 + active as u32, 200]);
                let plan = cache.plan(
                    SessionId(100 + active as u64),
                    Arc::new(prompt),
                    active,
                    None,
                    [None; 2],
                );
                assert_eq!(plan.source, Some(SessionId(10 + active as u64)));
                assert_eq!(plan.recycle, plan.source);
                assert!(!plan.copy_source);
            }
            assert!(cache.idle.is_empty());
        }
    }

    #[test]
    fn empty_frontier_remains_a_recyclable_physical_slot() {
        let mut cache = SessionCatalog::new(1);
        cache.park(SessionId(0), Arc::new(vec![]));
        let plan = cache.plan(SessionId(1), Arc::new(vec![7; 32]), 0, None, [None; 2]);
        assert_eq!(plan.recycle, Some(SessionId(0)));
        assert_eq!(plan.source, None);
    }
}

#[cfg(test)]
mod phase_tests {
    use super::*;
    #[test]
    fn returning_from_benchmark_restores_ordinary_cold_cache_policy() {
        let mut catalog = SessionCatalog::new(2);
        catalog.clear(true);
        assert!(
            !catalog
                .plan(SessionId(1), Arc::new(vec![1; 32]), 0, None, [None; 2])
                .allow_cold
        );
        catalog.clear(false);
        assert!(
            catalog
                .plan(SessionId(2), Arc::new(vec![1; 32]), 0, None, [None; 2])
                .allow_cold
        );
    }
}
