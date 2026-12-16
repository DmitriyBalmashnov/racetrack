pub mod dense_table;
pub mod qtable;
pub mod sparse_table;

pub use dense_table::{DenseTable, StateAction, StateActionCursor, StateActionSpec};
pub use qtable::{StateActionTable, StateActionTableMut, StateTable, StateTableMut};
pub use sparse_table::SparseTable;
