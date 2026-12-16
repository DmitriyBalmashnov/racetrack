use std::collections::HashMap;
use std::collections::hash_map::IntoIter as HashMapIntoIter;
use std::hash::Hash;
use std::iter::FusedIterator;

use crate::core::Float;

/// Iterator extension methods for computing Monte Carlo returns over episode trajectories.
///
/// Works on any [`DoubleEndedIterator`] (slices, `Vec`s, boxed slices, etc.) without owning
/// the environment or training loop.
pub trait TrajectoryExt: DoubleEndedIterator + Sized {
    /// Iterates the trajectory in **reverse chronological order** (`t = T-1, ..., 0`),
    /// yielding `(item, G_t)` where `G_t = reward(&item) + gamma * G_{t+1}`.
    ///
    /// Zero-allocation and lazy.
    #[inline]
    fn discounted_returns<T, F>(self, gamma: T, reward_fn: F) -> DiscountedReturns<Self, T, F>
    where
        T: Float,
        F: FnMut(&Self::Item) -> T,
    {
        DiscountedReturns {
            iter: self,
            gamma,
            returns: T::ZERO,
            reward_fn,
        }
    }

    /// Computes discounted returns `G_t` across the trajectory and yields only the **first
    /// (earliest-timestep)** visit for each distinct key `K`, as `(key, item, G_t)`.
    ///
    /// Returns an [`ExactSizeIterator`] whose [`len()`](ExactSizeIterator::len) is the number
    /// of unique visited keys.
    fn first_visit_returns<K, T, FK, FR>(
        self,
        gamma: T,
        mut key_fn: FK,
        reward_fn: FR,
    ) -> FirstVisitReturns<K, Self::Item, T>
    where
        K: Eq + Hash,
        T: Float,
        FK: FnMut(&Self::Item) -> K,
        FR: FnMut(&Self::Item) -> T,
    {
        let mut first_visits = HashMap::new();
        for (item, ret) in self.discounted_returns(gamma, reward_fn) {
            let key = key_fn(&item);
            // Iterating in reverse means later insertions correspond to earlier timesteps,
            // so overwriting ensures the earliest (first) visit wins.
            first_visits.insert(key, (item, ret));
        }
        FirstVisitReturns {
            inner: first_visits.into_iter(),
        }
    }
}

impl<I: DoubleEndedIterator> TrajectoryExt for I {}

/// Iterator returned by [`TrajectoryExt::discounted_returns`].
#[derive(Clone, Debug)]
pub struct DiscountedReturns<I, T, F> {
    iter: I,
    gamma: T,
    returns: T,
    reward_fn: F,
}

impl<I, T, F> Iterator for DiscountedReturns<I, T, F>
where
    I: DoubleEndedIterator,
    T: Float,
    F: FnMut(&I::Item) -> T,
{
    type Item = (I::Item, T);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let item = self.iter.next_back()?;
        let r = (self.reward_fn)(&item);
        self.returns = r + self.gamma * self.returns;
        Some((item, self.returns))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<I, T, F> ExactSizeIterator for DiscountedReturns<I, T, F>
where
    I: DoubleEndedIterator + ExactSizeIterator,
    T: Float,
    F: FnMut(&I::Item) -> T,
{
    #[inline]
    fn len(&self) -> usize {
        self.iter.len()
    }
}

impl<I, T, F> FusedIterator for DiscountedReturns<I, T, F>
where
    I: DoubleEndedIterator + FusedIterator,
    T: Float,
    F: FnMut(&I::Item) -> T,
{
}

/// Iterator returned by [`TrajectoryExt::first_visit_returns`].
pub struct FirstVisitReturns<K, Item, T> {
    inner: HashMapIntoIter<K, (Item, T)>,
}

impl<K, Item, T> Iterator for FirstVisitReturns<K, Item, T> {
    type Item = (K, Item, T);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let (k, (item, ret)) = self.inner.next()?;
        Some((k, item, ret))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K, Item, T> ExactSizeIterator for FirstVisitReturns<K, Item, T> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<K, Item, T> FusedIterator for FirstVisitReturns<K, Item, T> {}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::TrajectoryExt;

    #[test]
    fn discounted_returns_reverse_order_and_math() {
        // Rewards: [1.0, 2.0, 4.0], gamma = 0.5
        // t=2: 4.0
        // t=1: 2.0 + 0.5 * 4.0 = 4.0
        // t=0: 1.0 + 0.5 * 4.0 = 3.0
        let steps = [(0, 1.0_f64), (1, 2.0), (2, 4.0)];
        let iter = steps.iter().discounted_returns(0.5, |s| s.1);
        assert_eq!(iter.len(), 3);

        let out: Vec<(usize, f64)> = iter.map(|(s, g)| (s.0, g)).collect();
        assert_eq!(out, vec![(2, 4.0), (1, 4.0), (0, 3.0)]);
    }

    #[test]
    fn discounted_returns_empty() {
        let steps: [f64; 0] = [];
        let mut iter = steps.iter().discounted_returns(0.9, |&&r| r);
        assert_eq!(iter.len(), 0);
        assert_eq!(iter.next(), None);
    }

    #[test]
    fn first_visit_returns_keeps_earliest_timestep() {
        // Trajectory: (A, r=1), (B, r=2), (A, r=10) with gamma = 0.5
        // G_2 (A) = 10.0
        // G_1 (B) = 2.0 + 0.5 * 10.0 = 7.0
        // G_0 (A) = 1.0 + 0.5 * 7.0 = 4.5  <-- first visit for A!
        let steps = [("A", 0usize, 1.0_f64), ("B", 1, 2.0), ("A", 2, 10.0)];
        let visits = steps.iter().first_visit_returns(0.5, |s| s.0, |s| s.2);
        assert_eq!(visits.len(), 2);

        let map: HashMap<&str, (usize, f64)> = visits.map(|(k, item, g)| (k, (item.1, g))).collect();
        assert_eq!(map["A"], (0, 4.5));
        assert_eq!(map["B"], (1, 7.0));
    }
}
