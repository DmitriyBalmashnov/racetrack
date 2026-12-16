use crate::core::{ActionSpace, Float, Policy, PureDecision};
use crate::table::StateActionTable;

pub struct UpperConfidenceBound<Q, C, Space> {
    q_table: Q,
    c: f64,
    counts: C,
    action_space: Space,
}

impl<Q, C, Space> UpperConfidenceBound<Q, C, Space> {
    pub fn new<O, A>(c: f64, q_table: Q, counts: C, action_space: Space) -> Self
    where
        Q: StateActionTable<O, A>,
        C: StateActionTable<O, A, Value = usize>,
        Space: ActionSpace<O, A>,
    {
        Self {
            q_table,
            c,
            counts,
            action_space,
        }
    }

    pub fn q_table(&self) -> &Q {
        &self.q_table
    }

    pub fn q_table_mut(&mut self) -> &mut Q {
        &mut self.q_table
    }

    pub fn counts(&self) -> &C {
        &self.counts
    }

    pub fn counts_mut(&mut self) -> &mut C {
        &mut self.counts
    }
}

impl<O, A, Q, C, Space> Policy<O, A> for UpperConfidenceBound<Q, C, Space>
where
    Q: StateActionTable<O, A, Value: Float>,
    C: StateActionTable<O, A, Value = usize>,
    Space: ActionSpace<O, A>,
{
    /// Total number of decision steps taken (incremented on each `act` call).
    type PolicyCtx = usize;
    type DecisionCtx = PureDecision<A>;

    fn act(&self, observation: &O, steps: &mut Self::PolicyCtx) -> Self::DecisionCtx {
        *steps = steps.saturating_add(1);
        let log_steps = (*steps as f64).ln();

        let action = self
            .action_space
            .actions(observation)
            .map(|action| {
                let n = self.counts.get(observation, &action);
                let ucb_value = if n > 0 {
                    self.q_table.get(observation, &action).to_f64()
                        + self.c * (log_steps / n as f64).sqrt()
                } else {
                    f64::INFINITY
                };
                (action, ucb_value)
            })
            .max_by(|(_, ucb1), (_, ucb2)| ucb1.total_cmp(ucb2))
            .expect("action space should not be empty")
            .0;

        PureDecision(action)
    }
}
