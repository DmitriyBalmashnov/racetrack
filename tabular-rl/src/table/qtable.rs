/// Read-only state-action value table.
///
/// Blanket-implemented for `&T` and `&mut T`, so policies can either own a table
/// or borrow `&table` (e.g. for greedy evaluation rollouts) with zero cloning.
pub trait StateActionTable<S, A>: Send + Sync {
    type Value: Send + Sync;

    fn get(&self, state: &S, action: &A) -> Self::Value;
    fn best_action(&self, state: &S) -> A;
}

/// Mutable state-action value table.
pub trait StateActionTableMut<S, A>: StateActionTable<S, A> {
    fn get_mut(&mut self, state: &S, action: &A) -> &mut Self::Value;
}

impl<T, S, A> StateActionTable<S, A> for &T
where
    T: StateActionTable<S, A> + ?Sized,
{
    type Value = T::Value;

    #[inline(always)]
    fn get(&self, state: &S, action: &A) -> Self::Value {
        (**self).get(state, action)
    }

    #[inline(always)]
    fn best_action(&self, state: &S) -> A {
        (**self).best_action(state)
    }
}

impl<T, S, A> StateActionTable<S, A> for &mut T
where
    T: StateActionTable<S, A> + ?Sized,
{
    type Value = T::Value;

    #[inline(always)]
    fn get(&self, state: &S, action: &A) -> Self::Value {
        (**self).get(state, action)
    }

    #[inline(always)]
    fn best_action(&self, state: &S) -> A {
        (**self).best_action(state)
    }
}

impl<T, S, A> StateActionTableMut<S, A> for &mut T
where
    T: StateActionTableMut<S, A> + ?Sized,
{
    #[inline(always)]
    fn get_mut(&mut self, state: &S, action: &A) -> &mut Self::Value {
        (**self).get_mut(state, action)
    }
}

/// Read-only state-value table `V(s)`.
pub trait StateTable<S>: Send + Sync {
    type Value: Send + Sync;

    fn get(&self, state: &S) -> Self::Value;
}

/// Mutable state-value table `V(s)`.
pub trait StateTableMut<S>: StateTable<S> {
    fn get_mut(&mut self, state: &S) -> &mut Self::Value;
}

impl<T, S> StateTable<S> for T
where
    T: StateActionTable<S, ()>,
{
    type Value = T::Value;

    #[inline(always)]
    fn get(&self, state: &S) -> Self::Value {
        StateActionTable::get(self, state, &())
    }
}

impl<T, S> StateTableMut<S> for T
where
    T: StateActionTableMut<S, ()>,
{
    #[inline(always)]
    fn get_mut(&mut self, state: &S) -> &mut Self::Value {
        StateActionTableMut::get_mut(self, state, &())
    }
}
