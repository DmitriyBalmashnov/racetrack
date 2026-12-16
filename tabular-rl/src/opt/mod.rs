pub mod trajectory;
pub mod update_rule;

pub use trajectory::{DiscountedReturns, FirstVisitReturns, TrajectoryExt};
pub use update_rule::{
    ConstAlphaUpdateRule, OISUpdateRule, StateActionAverage, TabularUpdateRule, WISUpdateRule,
};
