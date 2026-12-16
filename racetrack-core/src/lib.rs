pub mod action;
pub mod line;
pub mod optimizer;
pub mod race_env;
pub mod rollout;
pub mod state;

pub use action::{Accel, Action};
pub use line::{LineSegment, ThickBresenham, ThinBresenham};
pub use race_env::{RaceCarEnv, StepResult};
pub use rollout::{Rollout, RolloutResult};
pub use state::{
    CarState, CarStateKey, CarStateKeyCursor, CarStateKeySpec, GridCell, MapBuilder, Position,
    RaceCarGrid, Velocity,
};
pub use stride_index;
pub use tabular_rl;

/// Dense state-action value table for the racetrack domain, backed by [`tabular_rl::DenseTable`].
pub type RaceStateTable<T> = tabular_rl::DenseTable<CarStateKey, Action, T>;

/// Constructs a zero-initialized [`RaceStateTable`] for a grid of `width x height` and velocity
/// range `[-max_vel, max_vel]`.
pub fn new_race_table<T: tabular_rl::Float>(
    width: usize,
    height: usize,
    max_vel: i32,
) -> RaceStateTable<T> {
    tabular_rl::DenseTable::from_spec(CarStateKeySpec::new(width, height, max_vel), (), T::ZERO)
}
