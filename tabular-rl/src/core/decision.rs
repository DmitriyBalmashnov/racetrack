/// A decision returned by a [`Policy`](super::Policy) or [`StochasticPolicy`](super::StochasticPolicy).
///
/// Downstream optimizers can require additional traits like [`DiscreteDecision`] or
/// [`ProbabilityDecision`] when they need action-space metadata or sampling probabilities.
pub trait Decision {
    type Action;

    /// The action that was selected.
    fn action(&self) -> &Self::Action;
}

/// A decision sampled from a finite discrete action space.
pub trait DiscreteDecision: Decision {
    /// Number of valid actions available at sample time.
    fn action_space_size(&self) -> usize;
}

/// A decision that can report (lazily or eagerly) its sampling probability.
pub trait ProbabilityDecision: Decision {
    /// Probability of selecting this decision under the policy.
    fn prob(&self) -> f64;
}

/// Minimal [`Decision`] wrapper for deterministic policies that carry no extra metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PureDecision<A>(pub A);

impl<A> PureDecision<A> {
    #[inline(always)]
    pub fn into_inner(self) -> A {
        self.0
    }
}

impl<A> Decision for PureDecision<A> {
    type Action = A;

    #[inline(always)]
    fn action(&self) -> &A {
        &self.0
    }
}
