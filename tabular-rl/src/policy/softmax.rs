use rand::{Rng, RngExt};
use rand_distr::Gumbel;

use crate::core::{
    ActionSpace, Decision, DiscreteDecision, Float, ProbabilityDecision, StochasticPolicy,
};
use crate::table::StateActionTable;

/// Decision returned by [`SoftMax`] (sampled via the Gumbel-Max trick).
#[derive(Clone, Copy, Debug)]
pub struct SoftMaxDecision<A> {
    action: A,
    prob: f64,
    action_space_size: usize,
}

impl<A> Decision for SoftMaxDecision<A> {
    type Action = A;

    fn action(&self) -> &A {
        &self.action
    }
}

impl<A> DiscreteDecision for SoftMaxDecision<A> {
    fn action_space_size(&self) -> usize {
        self.action_space_size
    }
}

impl<A> ProbabilityDecision for SoftMaxDecision<A> {
    fn prob(&self) -> f64 {
        self.prob
    }
}

pub struct SoftMax<Q, Space> {
    q_table: Q,
    tau: f64,
    action_space: Space,
    gumbel: Gumbel<f64>,
}

impl<Q, Space> SoftMax<Q, Space> {
    pub fn new<O, A>(tau: f64, q_table: Q, action_space: Space) -> Self
    where
        Q: StateActionTable<O, A>,
        Space: ActionSpace<O, A>,
    {
        assert!(tau > 0.0, "SoftMax temperature tau must be positive");
        SoftMax {
            q_table,
            tau,
            action_space,
            gumbel: Gumbel::new(0.0, 1.0).expect("safe parameters"),
        }
    }

    pub fn q_table(&self) -> &Q {
        &self.q_table
    }

    pub fn q_table_mut(&mut self) -> &mut Q {
        &mut self.q_table
    }
}

impl<Q, O, A, Space> StochasticPolicy<O, A> for SoftMax<Q, Space>
where
    Q: StateActionTable<O, A>,
    Space: ActionSpace<O, A>,
    Q::Value: Float,
{
    type PolicyCtx = ();
    type DecisionCtx = SoftMaxDecision<A>;

    fn act(
        &self,
        observation: &O,
        rng: &mut impl Rng,
        _ctx: &mut Self::PolicyCtx,
    ) -> Self::DecisionCtx {
        let candidates: Vec<_> = self
            .action_space
            .actions(observation)
            .map(|action| {
                let q = self.q_table.get(observation, &action).to_f64();
                let logit = q / self.tau;
                let noise = rng.sample(self.gumbel);
                let gumbel_val = logit + noise;
                (action, logit, gumbel_val)
            })
            .collect();

        let action_space_size = candidates.len();
        let max_logit = candidates
            .iter()
            .map(|(_, sq, _)| *sq)
            .max_by(|x, y| x.total_cmp(y))
            .expect("action space should not be empty");

        let sum_numerators: f64 = candidates
            .iter()
            .map(|(_, sq, _)| (sq - max_logit).exp())
            .sum();

        let (action, chosen_logit, _) = candidates
            .into_iter()
            .max_by(|(_, _, g1), (_, _, g2)| g1.total_cmp(g2))
            .expect("action space should not be empty");

        let prob = (chosen_logit - max_logit).exp() / sum_numerators;

        SoftMaxDecision {
            action,
            prob,
            action_space_size,
        }
    }
}
