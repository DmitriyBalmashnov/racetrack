use core::marker::PhantomData;
use stride_index::{DynStrideIndex, StrideIndex};

/// Enumerates the legal actions available from a given observation.
pub trait ActionSpace<O, A>: Send + Sync {
    /// Returns an iterator over all valid actions for `observation`.
    fn actions(&self, observation: &O) -> impl Iterator<Item = A> + '_;

    /// Returns the number of valid actions for `observation`.
    fn action_count(&self, observation: &O) -> usize {
        self.actions(observation).count()
    }

    /// Returns the `index`-th valid action for `observation`, if in bounds.
    #[inline]
    fn nth_action(&self, observation: &O, index: usize) -> Option<A> {
        self.actions(observation).nth(index)
    }
}

/// Default [`ActionSpace`] backed by any [`DynStrideIndex`] (or [`StrideIndex`]) action type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrideActionSpace<A: DynStrideIndex> {
    spec: A::Spec,
    _marker: PhantomData<fn() -> A>,
}

impl<A: DynStrideIndex> StrideActionSpace<A> {
    pub const fn new(spec: A::Spec) -> Self {
        Self {
            spec,
            _marker: PhantomData,
        }
    }

    pub const fn spec(&self) -> &A::Spec {
        &self.spec
    }
}

impl<A: StrideIndex> StrideActionSpace<A> {
    pub const fn static_space() -> Self {
        Self::new(())
    }
}

impl<A: StrideIndex> Default for StrideActionSpace<A> {
    fn default() -> Self {
        Self::static_space()
    }
}

impl<O, A> ActionSpace<O, A> for StrideActionSpace<A>
where
    A: DynStrideIndex,
{
    #[inline]
    fn actions(&self, _observation: &O) -> impl Iterator<Item = A> + '_ {
        A::iter_with(self.spec)
    }

    #[inline(always)]
    fn action_count(&self, _observation: &O) -> usize {
        A::cardinality(&self.spec)
    }

    #[inline(always)]
    fn nth_action(&self, _observation: &O, index: usize) -> Option<A> {
        A::try_from_index_with(index, &self.spec).ok()
    }
}
