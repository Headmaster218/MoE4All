//! Grammar stays owned by its request thread; the device worker only requests a token.
use super::service::Reply;
use crate::sampling::{Penalties, RequestCtx, Sampler};
use anyhow::{anyhow, Result};
use std::collections::VecDeque;
use std::sync::mpsc;

#[derive(Debug)]
pub(super) struct ChannelSelector(pub mpsc::Sender<Reply>);

impl super::HostTokenSelector for ChannelSelector {
    fn select(&self, logits: Vec<f32>) -> Result<Option<u32>> {
        let (selected, response) = mpsc::sync_channel(1);
        self.0
            .send(Reply::Sample { logits, selected })
            .map_err(|_| anyhow!("host sampling client disconnected"))?;
        response
            .recv()
            .map_err(|_| anyhow!("host sampling client dropped its selection"))?
    }
}

pub(super) struct ConstrainedSampling<'a> {
    constraint: &'a mut crate::grammar::Constraint,
    sampler: Sampler,
    rng: u64,
    penalties: Option<Penalties>,
    pending: VecDeque<u32>,
    done: bool,
}

impl<'a> ConstrainedSampling<'a> {
    pub fn new(
        constraint: &'a mut crate::grammar::Constraint,
        request: &RequestCtx,
        config: &infr_core::config::SamplingCfg,
    ) -> Self {
        Self {
            constraint,
            sampler: Sampler::resolve(Some(request), config),
            rng: crate::sampling::resolve_seed(Some(request), config),
            penalties: Penalties::resolve(Some(request)),
            pending: VecDeque::new(),
            done: false,
        }
    }

    pub fn select(&mut self, mut logits: Vec<f32>, eos: &[u32]) -> Result<Option<u32>> {
        if self.pending.is_empty() && !self.done {
            if let Some(penalties) = &self.penalties {
                penalties.apply(&mut logits);
            }
            let (tokens, done) = crate::grammar::constrained_step(
                self.constraint,
                &mut logits,
                eos,
                self.sampler,
                &mut self.rng,
            )?;
            self.pending.extend(tokens);
            self.done = done;
        }
        let token = self.pending.pop_front();
        if let (Some(token), Some(penalties)) = (token, self.penalties.as_mut()) {
            penalties.observe(token);
        }
        Ok(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::HostTokenSelector;

    #[test]
    fn request_sampling_transports_tokens_completion_and_errors_without_a_worker_hang() {
        for choice in [Ok(Some(7)), Ok(None), Err(anyhow!("invalid grammar"))] {
            let (tx, rx) = mpsc::channel();
            let worker = std::thread::spawn(move || ChannelSelector(tx).select(vec![0.; 16]));
            let Reply::Sample { logits, selected } =
                rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap()
            else {
                panic!("wrong message")
            };
            assert_eq!(logits.len(), 16);
            let expected = choice.as_ref().ok().copied();
            selected.send(choice).unwrap();
            let result = worker.join().unwrap();
            assert_eq!(result.ok(), expected);
        }
    }

    #[test]
    fn disconnected_sampling_client_or_withdrawn_reply_is_an_error() {
        let (tx, rx) = mpsc::channel();
        drop(rx);
        assert!(ChannelSelector(tx).select(vec![]).is_err());
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::spawn(move || ChannelSelector(tx).select(vec![]));
        let message = rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        drop(message);
        assert!(worker.join().unwrap().is_err());
    }
}
