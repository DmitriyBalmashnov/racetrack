use crate::core::Float;
use crate::table::StateActionTableMut;

/// Loop-agnostic update rule for tabular Q-value estimation (MC or TD).
pub trait TabularUpdateRule<O, A, T, Q>
where
    Q: StateActionTableMut<O, A, Value = T>,
    T: Float,
{
    /// Updates `Q(observation, action)` toward `target` (e.g. Monte Carlo return `G_t`
    /// or TD target `r + γ Q(s', a')`).
    ///
    /// Returns `false` if importance-sampling updates for the current episode should stop early.
    fn update_q(
        &mut self,
        observation: &O,
        action: &A,
        action_prob: f64,
        q_table: &mut Q,
        target: T,
    ) -> bool;

    #[inline(always)]
    fn apply_q_value(
        &mut self,
        observation: &O,
        action: &A,
        q_table: &mut Q,
        factor: T,
        target: T,
    ) {
        let q_oa = q_table.get_mut(observation, action);
        *q_oa += factor * (target - *q_oa);
    }

    /// Resets per-episode state (e.g. importance-sampling weight `W = 1.0`).
    fn reset_episode(&mut self) {}
}

/// Constant step-size update: `Q(s, a) += alpha * (target - Q(s, a))`.
#[derive(Clone, Copy, Debug)]
pub struct ConstAlphaUpdateRule<T> {
    pub alpha: T,
}

impl<O, A, T, Q> TabularUpdateRule<O, A, T, Q> for ConstAlphaUpdateRule<T>
where
    Q: StateActionTableMut<O, A, Value = T>,
    T: Float,
{
    fn update_q(
        &mut self,
        observation: &O,
        action: &A,
        _action_prob: f64,
        q_table: &mut Q,
        target: T,
    ) -> bool {
        self.apply_q_value(observation, action, q_table, self.alpha, target);
        true
    }
}

/// Incremental sample-average update: `Q(s, a) += (1 / N(s, a)) * (target - Q(s, a))`.
pub struct StateActionAverage<Q> {
    pub counts: Q,
}

impl<O, A, T, Q, C> TabularUpdateRule<O, A, T, Q> for StateActionAverage<C>
where
    C: StateActionTableMut<O, A, Value = usize>,
    Q: StateActionTableMut<O, A, Value = T>,
    T: Float,
{
    fn update_q(
        &mut self,
        observation: &O,
        action: &A,
        _action_prob: f64,
        q_table: &mut Q,
        target: T,
    ) -> bool {
        let c_sa = self.counts.get_mut(observation, action);
        *c_sa += 1;
        let factor = T::from_f64(1.0 / *c_sa as f64);

        self.apply_q_value(observation, action, q_table, factor, target);
        true
    }
}

/// Off-policy Ordinary Importance Sampling (OIS) update rule.
pub struct OISUpdateRule<C> {
    pub counts: C,
    pub w: f64,
}

impl<C> OISUpdateRule<C> {
    pub fn new(counts: C) -> Self {
        Self { counts, w: 1.0 }
    }

    pub fn reset_episode(&mut self) {
        self.w = 1.0;
    }
}

impl<O, A, T, Q, C> TabularUpdateRule<O, A, T, Q> for OISUpdateRule<C>
where
    C: StateActionTableMut<O, A, Value = usize>,
    Q: StateActionTableMut<O, A, Value = T>,
    T: Float,
    A: PartialEq,
{
    fn update_q(
        &mut self,
        observation: &O,
        action: &A,
        action_prob: f64,
        q_table: &mut Q,
        target: T,
    ) -> bool {
        let c_sa = self.counts.get_mut(observation, action);
        *c_sa += 1;
        let factor = T::from_f64(1.0 / *c_sa as f64);
        let weighted_target = T::from_f64(self.w * target.to_f64());

        self.apply_q_value(observation, action, q_table, factor, weighted_target);
        if q_table.best_action(observation) != *action {
            return false;
        }
        self.w *= 1.0 / action_prob;
        true
    }

    fn reset_episode(&mut self) {
        self.w = 1.0;
    }
}

/// Off-policy Weighted Importance Sampling (WIS) update rule.
pub struct WISUpdateRule<C> {
    pub counts: C,
    pub w: f64,
}

impl<C> WISUpdateRule<C> {
    pub fn new(counts: C) -> Self {
        Self { counts, w: 1.0 }
    }

    pub fn reset_episode(&mut self) {
        self.w = 1.0;
    }
}

impl<O, A, T, Q, C> TabularUpdateRule<O, A, T, Q> for WISUpdateRule<C>
where
    C: StateActionTableMut<O, A, Value = T>,
    Q: StateActionTableMut<O, A, Value = T>,
    T: Float,
    A: PartialEq,
{
    fn update_q(
        &mut self,
        observation: &O,
        action: &A,
        action_prob: f64,
        q_table: &mut Q,
        target: T,
    ) -> bool {
        let c_sa = self.counts.get_mut(observation, action);
        *c_sa += T::from_f64(self.w);
        let factor = T::from_f64(self.w / c_sa.to_f64());
        self.apply_q_value(observation, action, q_table, factor, target);
        if q_table.best_action(observation) != *action {
            return false;
        }
        self.w *= 1.0 / action_prob;
        true
    }

    fn reset_episode(&mut self) {
        self.w = 1.0;
    }
}
