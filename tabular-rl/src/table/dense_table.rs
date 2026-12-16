use std::marker::PhantomData;

use stride_index::{DynStrideIndex, StrideCursor, StrideIndex, TrailingCursor};

use super::qtable::{StateActionTable, StateActionTableMut};

/// Joint `(state, action)` coordinate key for [`DenseTable`].
///
/// Storing actions as the trailing field guarantees that all actions for a given state occupy
/// a single contiguous slice, enabling [`TrailingCursor::trailing_range`] and
/// [`stride_index::SweepExt::trailing_slices`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, DynStrideIndex)]
pub struct StateAction<O, A> {
    pub state: O,
    pub action: A,
}

/// Contiguous row-major state-action table backed by `S` (defaults to `Box<[T]>`).
///
/// Actions for a given state are stored contiguously, so [`StateActionTable::best_action`]
/// scans a single cache-friendly slice without re-computing state offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseTable<O: DynStrideIndex, A: DynStrideIndex, T, S = Box<[T]>> {
    data: S,
    spec: StateActionSpec<O, A>,
    action_cardinality: usize,
    _marker: PhantomData<fn(&O, &A) -> T>,
}

impl<O, A, T> DenseTable<O, A, T, Box<[T]>>
where
    O: StrideIndex,
    A: StrideIndex,
    T: Clone,
{
    /// Allocates a dense table for static `StrideIndex` state and action spaces.
    pub fn new(default: T) -> Self {
        Self::from_spec((), (), default)
    }
}

impl<O, A, T> DenseTable<O, A, T, Box<[T]>>
where
    O: DynStrideIndex,
    A: DynStrideIndex,
    T: Clone,
{
    /// Allocates a dense table for dynamic (or mixed static/dynamic) state and action specs.
    pub fn from_spec(state_spec: O::Spec, action_spec: A::Spec, default: T) -> Self {
        let spec = StateActionSpec::<O, A> {
            state: state_spec,
            action: action_spec,
            _marker: PhantomData,
        };
        let action_card = A::cardinality(&spec.action);
        let len = StateAction::<O, A>::cardinality(&spec);
        let data = vec![default; len].into_boxed_slice();
        Self {
            data,
            spec,
            action_cardinality: action_card,
            _marker: PhantomData,
        }
    }
}

impl<O, A, T, S> DenseTable<O, A, T, S>
where
    O: DynStrideIndex,
    A: DynStrideIndex,
    S: AsRef<[T]>,
{
    /// Wraps an existing contiguous buffer (e.g. `Vec<T>`, `Box<[T]>`, `[T; N]`, or `&[T]`).
    ///
    /// # Panics
    /// Panics if `data.as_ref().len()` is smaller than `O::cardinality * A::cardinality`.
    pub fn from_storage(data: S, state_spec: O::Spec, action_spec: A::Spec) -> Self {
        let spec = StateActionSpec::<O, A> {
            state: state_spec,
            action: action_spec,
            _marker: PhantomData,
        };
        let action_card = A::cardinality(&spec.action);
        let expected = StateAction::<O, A>::cardinality(&spec);
        let actual = data.as_ref().len();
        assert!(
            actual >= expected,
            "backing storage too small: expected at least {expected}, got {actual}"
        );
        Self {
            data,
            spec,
            action_cardinality: action_card,
            _marker: PhantomData,
        }
    }

    #[inline(always)]
    pub fn spec(&self) -> &StateActionSpec<O, A> {
        &self.spec
    }

    #[inline(always)]
    pub fn state_spec(&self) -> &O::Spec {
        &self.spec.state
    }

    #[inline(always)]
    pub fn action_spec(&self) -> &A::Spec {
        &self.spec.action
    }

    /// Returns a [`StateActionCursor`] positioned at index `0`, or `None` if the table is empty.
    #[inline(always)]
    pub fn head_cursor(&self) -> Option<StateActionCursor<O, A>> {
        StateAction::<O, A>::head_cursor_with(&self.spec)
    }

    /// Returns a [`StateActionCursor`] positioned at `(state, action_0)`, or `None` if empty.
    #[inline(always)]
    pub fn state_cursor(&self, state: &O) -> Option<StateActionCursor<O, A>> {
        let mut cursor = self.head_cursor()?;
        cursor.state.set_item(state);
        Some(cursor)
    }

    /// Gets a reference to the value at `cursor`.
    #[inline(always)]
    pub fn get_cursor(&self, cursor: &StateActionCursor<O, A>) -> &T {
        &self.data.as_ref()[cursor.index()]
    }

    /// Returns the contiguous slice of action values for the state currently pointed to by `cursor`.
    #[inline(always)]
    pub fn trailing_slice(&self, cursor: &StateActionCursor<O, A>) -> &[T] {
        &self.data.as_ref()[cursor.trailing_range()]
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.data.as_ref().len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.data.as_ref().is_empty()
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        self.data.as_ref()
    }

    /// Returns the contiguous slice of action values for `state`.
    #[inline(always)]
    pub fn actions_slice(&self, state: &O) -> &[T] {
        let start = state.index_with(&self.spec.state) * self.action_cardinality;
        &self.data.as_ref()[start..start + self.action_cardinality]
    }

    #[inline(always)]
    fn flat_index(&self, state: &O, action: &A) -> usize {
        state.index_with(&self.spec.state) * self.action_cardinality
            + action.index_with(&self.spec.action)
    }
}

impl<O, A, T, S> DenseTable<O, A, T, S>
where
    O: DynStrideIndex,
    A: DynStrideIndex,
    S: AsRef<[T]> + AsMut<[T]>,
{
    /// Gets a mutable reference to the value at `cursor`.
    #[inline(always)]
    pub fn get_cursor_mut(&mut self, cursor: &StateActionCursor<O, A>) -> &mut T {
        &mut self.data.as_mut()[cursor.index()]
    }

    /// Returns a mutable contiguous slice of action values for the state currently pointed to by `cursor`.
    #[inline(always)]
    pub fn trailing_slice_mut(&mut self, cursor: &StateActionCursor<O, A>) -> &mut [T] {
        &mut self.data.as_mut()[cursor.trailing_range()]
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data.as_mut()
    }

    /// Returns a mutable slice of action values for `state`.
    #[inline(always)]
    pub fn actions_slice_mut(&mut self, state: &O) -> &mut [T] {
        let start = state.index_with(&self.spec.state) * self.action_cardinality;
        &mut self.data.as_mut()[start..start + self.action_cardinality]
    }
}

impl<O, A, T, S> StateActionTable<O, A> for DenseTable<O, A, T, S>
where
    O: DynStrideIndex,
    A: DynStrideIndex,
    T: Copy + PartialOrd + Send + Sync,
    S: AsRef<[T]> + Send + Sync,
{
    type Value = T;

    #[inline(always)]
    fn get(&self, state: &O, action: &A) -> Self::Value {
        self.data.as_ref()[self.flat_index(state, action)]
    }

    fn best_action(&self, state: &O) -> A {
        let slice = self.actions_slice(state);
        assert!(
            !slice.is_empty(),
            "action space must be non-empty to select best_action"
        );

        let mut best_idx = 0;
        let mut best_val = slice[0];
        for (i, &val) in slice.iter().enumerate().skip(1) {
            if val > best_val {
                best_val = val;
                best_idx = i;
            }
        }

        A::from_index_with(best_idx, &self.spec.action)
    }
}

impl<O, A, T, S> StateActionTableMut<O, A> for DenseTable<O, A, T, S>
where
    O: DynStrideIndex,
    A: DynStrideIndex,
    T: Copy + PartialOrd + Send + Sync,
    S: AsRef<[T]> + AsMut<[T]> + Send + Sync,
{
    #[inline(always)]
    fn get_mut(&mut self, state: &O, action: &A) -> &mut Self::Value {
        let idx = self.flat_index(state, action);
        &mut self.data.as_mut()[idx]
    }
}
