use rand::Rng;
use serde::{Deserialize, Serialize};
use tabular_rl::{Decision, ProbabilityDecision, StochasticPolicy};

use crate::Action;
use crate::race_env::{RaceCarEnv, StepResult};
use crate::state::CarStateKey;

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct RolloutStepResult {
    pub step_result: StepResult,
    pub action_prob: f64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct RolloutResult {
    pub res: Box<[RolloutStepResult]>,
}

pub struct Rollout {
    m: usize,
}

impl Rollout {
    pub fn new(m: usize) -> Self {
        Rollout { m }
    }

    pub fn rollout<P>(&self, env: &RaceCarEnv, policy: &P, rng: &mut impl Rng) -> RolloutResult
    where
        P: StochasticPolicy<CarStateKey, Action, PolicyCtx = ()>,
        P::DecisionCtx: ProbabilityDecision,
    {
        let mut step_results = Vec::<RolloutStepResult>::with_capacity(self.m);
        let mut state = env.reset();

        for i in 0..self.m {
            let decision = policy.act(&state.into(), rng, &mut ());
            let action = *decision.action();
            let action_prob = decision.prob();
            log::trace!("Rollout{i}: {action:?} action chosen with probability {action_prob}");

            let step_result = env.step(state, action);
            let done = step_result.done;
            state = step_result.post_state;

            step_results.push(RolloutStepResult {
                step_result,
                action_prob,
            });

            if done {
                break;
            }
        }

        RolloutResult {
            res: step_results.into_boxed_slice(),
        }
    }
}
