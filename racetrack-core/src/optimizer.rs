use tabular_rl::opt::{ConstAlphaUpdateRule, TabularUpdateRule, WISUpdateRule};
use tabular_rl::policy::FixedEpsilonGreedy;
use tabular_rl::{Float, StateActionTableMut, StrideActionSpace, TrajectoryExt};

use crate::{CarStateKey, RaceCarEnv, RaceStateTable, Rollout, RolloutResult};

pub fn off_policy_wis_optimizer<T: Float>(
    env: &RaceCarEnv,
    gamma: T,
    episodes: i32,
    q_values: &mut RaceStateTable<T>,
    cs: &mut RaceStateTable<T>,
    soft_eps: f64,
    rollout: Rollout,
) -> usize {
    let mut rng = rand::rng();
    let mut total_steps = 0usize;
    for _ in 0..episodes {
        let rollout_result = {
            let soft_policy =
                FixedEpsilonGreedy::new(soft_eps, &*q_values, StrideActionSpace::static_space());
            rollout.rollout(env, &soft_policy, &mut rng)
        };
        total_steps += rollout_result.res.len();
        if let Some(res) = rollout_result.res.last() {
            if !res.step_result.done {
                continue;
            }
        }

        let mut rule = WISUpdateRule::new(&mut *cs);
        for (result, returns) in rollout_result
            .res
            .iter()
            .discounted_returns(gamma, |r| T::from_f64(r.step_result.reward as f64))
        {
            let step = result.step_result;
            if !rule.update_q(
                &step.pre_state.into(),
                &step.action,
                result.action_prob,
                q_values,
                returns,
            ) {
                break;
            }
        }
    }
    total_steps
}

pub fn on_policy_first_visit_mc_optimizer<T: Float>(
    env: &RaceCarEnv,
    gamma: T,
    episodes: i32,
    q_values: &mut RaceStateTable<T>,
    cs: &mut RaceStateTable<T>,
    eps: f64,
    rollout: Rollout,
) -> usize {
    let mut rng = rand::rng();
    let mut total_steps = 0usize;
    for _ in 0..episodes {
        let result = {
            let policy =
                FixedEpsilonGreedy::new(eps, &*q_values, StrideActionSpace::static_space());
            rollout.rollout(env, &policy, &mut rng)
        };
        total_steps += result.res.len();

        if let Some(k) = result.res.last() {
            if !k.step_result.done {
                continue;
            }
        }

        let first_visits = result.res.iter().first_visit_returns(
            gamma,
            |s| (CarStateKey::from(s.step_result.pre_state), s.step_result.action),
            |s| T::from_f64(s.step_result.reward as f64),
        );

        log::trace!(
            "Optimizer: Updating: {} first visits out of {} steps",
            first_visits.len(),
            result.res.len()
        );

        for ((car_state, action), _, ret) in first_visits {
            let count = cs.get_mut(&car_state, &action);
            let q_curr = q_values.get_mut(&car_state, &action);

            *count += T::ONE;
            *q_curr += (ret - *q_curr) / *count;
        }
    }
    total_steps
}

pub fn on_policy_mc_optimizer<T: Float>(
    env: &RaceCarEnv,
    gamma: T,
    episodes: i32,
    q_values: &mut RaceStateTable<T>,
    _cs: &mut RaceStateTable<T>,
    eps: f64,
    rollout: Rollout,
) -> usize {
    let mut rng = rand::rng();
    let mut total_steps = 0usize;
    let mut rule = ConstAlphaUpdateRule {
        alpha: T::from_f64(0.1),
    };
    for _ in 0..episodes {
        let rollout_result = {
            let policy =
                FixedEpsilonGreedy::new(eps, &*q_values, StrideActionSpace::static_space());
            rollout.rollout(env, &policy, &mut rng)
        };
        total_steps += rollout_result.res.len();

        if let Some(res) = rollout_result.res.last() {
            if !res.step_result.done {
                continue;
            }
        }

        for (result, returns) in rollout_result
            .res
            .iter()
            .discounted_returns(gamma, |r| T::from_f64(r.step_result.reward as f64))
        {
            let step = result.step_result;
            rule.update_q(
                &step.pre_state.into(),
                &step.action,
                result.action_prob,
                q_values,
                returns,
            );
        }
    }
    total_steps
}

pub fn on_policy_opt<T: Float>(
    q_values: &mut RaceStateTable<T>,
    _cs: &mut RaceStateTable<T>,
    rollout_result: RolloutResult,
    _step_weight: T,
    gamma: T,
) {
    let mut rule = ConstAlphaUpdateRule {
        alpha: T::from_f64(0.01),
    };
    for (result, returns) in rollout_result
        .res
        .iter()
        .discounted_returns(gamma, |r| T::from_f64(r.step_result.reward as f64))
    {
        let step = result.step_result;
        rule.update_q(
            &step.pre_state.into(),
            &step.action,
            result.action_prob,
            q_values,
            returns,
        );
    }
}
