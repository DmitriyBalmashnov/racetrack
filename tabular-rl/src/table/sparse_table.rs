use std::{collections::HashMap, hash::Hash};

use crate::core::ActionSpace;
use super::qtable::{StateActionTable, StateActionTableMut};

pub struct SparseTable<S, A, T, Space>
where
    Space: ActionSpace<S, A>,
{
    data: HashMap<(S, A), T>,
    default: T,
    action_space: Space,
}

impl<S, A, T, Space> SparseTable<S, A, T, Space>
where
    Space: ActionSpace<S, A>,
{
    pub fn new(default: T, action_space: Space) -> Self {
        SparseTable {
            data: HashMap::new(),
            default,
            action_space,
        }
    }
}

impl<S, A, T, Space> StateActionTable<S, A> for SparseTable<S, A, T, Space>
where
    S: Hash + Eq + Copy + Send + Sync,
    A: Hash + Eq + Copy + Send + Sync,
    T: Copy + PartialOrd + Send + Sync,
    Space: ActionSpace<S, A> + Send + Sync,
{
    type Value = T;

    fn get(&self, state: &S, action: &A) -> T {
        *self.data.get(&(*state, *action)).unwrap_or(&self.default)
    }

    fn best_action(&self, state: &S) -> A {
        let mut actions_iter = self.action_space.actions(state);

        let mut best_action = actions_iter
            .next()
            .expect("Action space must contain at least one action");
        let mut best_value = self.get(state, &best_action);

        for action in actions_iter {
            let q_sa = self.get(state, &action);
            if q_sa > best_value {
                best_action = action;
                best_value = q_sa;
            }
        }
        best_action
    }
}

impl<S, A, T, Space> StateActionTableMut<S, A> for SparseTable<S, A, T, Space>
where
    S: Hash + Eq + Copy + Send + Sync,
    A: Hash + Eq + Copy + Send + Sync,
    T: Copy + PartialOrd + Send + Sync,
    Space: ActionSpace<S, A> + Send + Sync,
{
    fn get_mut(&mut self, state: &S, action: &A) -> &mut T {
        self.data.entry((*state, *action)).or_insert(self.default)
    }
}
