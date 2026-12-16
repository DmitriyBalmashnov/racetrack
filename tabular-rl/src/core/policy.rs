use super::decision::Decision;
use rand::Rng;

/// Policy interface separating thread-shared parameters (`&self`) from
/// thread-local mutable state (`PolicyCtx`).
///
/// Policies are intentionally not dyn-compatible by default for zero-cost dispatch.
pub trait Policy<O, A>: Send + Sync {
    /// Thread-local mutable policy context (e.g. step counters, hidden state).
    type PolicyCtx;
    /// Decision returned to the caller / optimizer (may compute probabilities lazily).
    type DecisionCtx: Decision<Action = A>;

    /// Selects an action given an observation and mutable policy context.
    fn act(&self, observation: &O, ctx: &mut Self::PolicyCtx) -> Self::DecisionCtx;
}

/// Stochastic policy generic over its RNG source.
pub trait StochasticPolicy<O, A>: Send + Sync {
    /// Thread-local mutable policy context (e.g. exploration schedule state).
    type PolicyCtx;
    /// Decision returned to the caller / optimizer (may compute probabilities lazily).
    type DecisionCtx: Decision<Action = A>;

    /// Samples an action given an observation, RNG, and mutable policy context.
    fn act(&self, observation: &O, rng: &mut impl Rng, ctx: &mut Self::PolicyCtx) -> Self::DecisionCtx;
}
