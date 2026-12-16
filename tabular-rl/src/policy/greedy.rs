use crate::core::{Policy, PureDecision};
use crate::table::StateActionTable;

/// Deterministic greedy policy that always selects `argmax_a Q(s, a)`.
///
/// Requires no RNG and no separate [`ActionSpace`](crate::core::ActionSpace), making it
/// ideal for evaluation rollouts and inference over frozen read-only tables.
#[derive(Clone, Copy, Debug)]
pub struct GreedyPolicy<Q> {
    q_table: Q,
}

impl<Q> GreedyPolicy<Q> {
    pub fn new<O, A>(q_table: Q) -> Self
    where
        Q: StateActionTable<O, A>,
    {
        Self { q_table }
    }

    #[inline(always)]
    pub fn q_table(&self) -> &Q {
        &self.q_table
    }

    #[inline(always)]
    pub fn q_table_mut(&mut self) -> &mut Q {
        &mut self.q_table
    }

    #[inline(always)]
    pub fn into_inner(self) -> Q {
        self.q_table
    }
}

impl<O, A, Q> Policy<O, A> for GreedyPolicy<Q>
where
    Q: StateActionTable<O, A>,
{
    type PolicyCtx = ();
    type DecisionCtx = PureDecision<A>;

    #[inline(always)]
    fn act(&self, observation: &O, _ctx: &mut Self::PolicyCtx) -> Self::DecisionCtx {
        PureDecision(self.q_table.best_action(observation))
    }
}
