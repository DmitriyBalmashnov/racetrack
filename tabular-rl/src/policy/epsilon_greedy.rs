use rand::{Rng, RngExt};

use crate::core::{
    ActionSpace, Decision, DiscreteDecision, ProbabilityDecision, StochasticPolicy,
};
use crate::table::StateActionTable;

#[derive(Clone, Copy, Debug)]
pub struct EpsilonDecision<A> {
    epsilon: f64,
    chosen_action: A,
    action_space_size: usize,
    is_greedy: bool,
}

impl<A> Decision for EpsilonDecision<A> {
    type Action = A;

    fn action(&self) -> &A {
        &self.chosen_action
    }
}

impl<A> DiscreteDecision for EpsilonDecision<A> {
    fn action_space_size(&self) -> usize {
        self.action_space_size
    }
}

impl<A> ProbabilityDecision for EpsilonDecision<A> {
    fn prob(&self) -> f64 {
        let non_greedy_prob = self.epsilon / (self.action_space_size as f64);

        if self.is_greedy {
            (1.0 - self.epsilon) + non_greedy_prob
        } else {
            non_greedy_prob
        }
    }
}

pub struct FixedEpsilonGreedy<Q, Space> {
    q_table: Q,
    epsilon: f64,
    action_space: Space,
}

impl<Q, Space> FixedEpsilonGreedy<Q, Space> {
    pub fn new<O, A>(epsilon: f64, q_table: Q, action_space: Space) -> Self
    where
        Q: StateActionTable<O, A>,
        Space: ActionSpace<O, A>,
    {
        FixedEpsilonGreedy {
            q_table,
            epsilon,
            action_space,
        }
    }

    pub fn q_table(&self) -> &Q {
        &self.q_table
    }

    pub fn q_table_mut(&mut self) -> &mut Q {
        &mut self.q_table
    }
}

impl<Q, O, A, Space> StochasticPolicy<O, A> for FixedEpsilonGreedy<Q, Space>
where
    Q: StateActionTable<O, A>,
    Space: ActionSpace<O, A> + Send + Sync,
    A: PartialEq,
{
    type PolicyCtx = ();
    type DecisionCtx = EpsilonDecision<A>;

    fn act(
        &self,
        observation: &O,
        rng: &mut impl Rng,
        _ctx: &mut Self::PolicyCtx,
    ) -> Self::DecisionCtx {
        let explore = rng.random_bool(self.epsilon);
        let greedy_action = self.q_table.best_action(observation);
        let action_space_size = self.action_space.action_count(observation);

        let (chosen_action, is_greedy) = if explore {
            let idx = rng.random_range(0..action_space_size);
            let chosen = self
                .action_space
                .nth_action(observation, idx)
                .expect("At least one valid action should exist per state.");
            let is_greedy = chosen == greedy_action;
            (chosen, is_greedy)
        } else {
            (greedy_action, true)
        };

        EpsilonDecision {
            epsilon: self.epsilon,
            chosen_action,
            action_space_size,
            is_greedy,
        }
    }
}
