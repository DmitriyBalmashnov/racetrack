pub mod epsilon_greedy;
pub mod greedy;
pub mod softmax;
pub mod upper_confidence;

pub use epsilon_greedy::{EpsilonDecision, FixedEpsilonGreedy};
pub use greedy::GreedyPolicy;
pub use softmax::{SoftMax, SoftMaxDecision};
pub use upper_confidence::UpperConfidenceBound;
