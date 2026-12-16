use rand::SeedableRng;
use rand::rngs::StdRng;
use stride_index::primitives::{BoundedI32, DynBoundedI32, DynBoundedI32Spec};
use stride_index::{DynStrideIndex, StrideIndex};
use tabular_rl::opt::{
    ConstAlphaUpdateRule, OISUpdateRule, StateActionAverage, TabularUpdateRule, WISUpdateRule,
};
use tabular_rl::policy::{FixedEpsilonGreedy, SoftMax, UpperConfidenceBound};
use tabular_rl::{
    Decision, DenseTable, Policy, ProbabilityDecision, SparseTable, StateActionTable,
    StateActionTableMut, StochasticPolicy, StrideActionSpace,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, StrideIndex)]
struct CoordState {
    pub x: BoundedI32<-3, 3>,
    pub y: BoundedI32<-3, 3>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, DynStrideIndex)]
struct DynamicCoordState {
    pub x: DynBoundedI32,
    pub y: DynBoundedI32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, StrideIndex)]
enum GridAction {
    Up,
    Down,
}

#[test]
fn test_dense_q_table_static() {
    let mut table: DenseTable<CoordState, GridAction, f64> = DenseTable::new(0.0);

    let state = CoordState {
        x: BoundedI32::new(1),
        y: BoundedI32::new(1),
    };
    let action = GridAction::Up;

    assert_eq!(table.get(&state, &action), 0.0);

    *table.get_mut(&state, &action) = 1.5;
    assert_eq!(table.get(&state, &action), 1.5);
    assert_eq!(table.best_action(&state), GridAction::Up);

    *table.get_mut(&state, &GridAction::Down) = 2.5;
    assert_eq!(table.best_action(&state), GridAction::Down);
    assert_eq!(table.actions_slice(&state), &[1.5, 2.5]);
}

#[test]
fn test_dense_q_table_dynamic() {
    let state_spec = DynamicCoordStateSpec {
        x: DynBoundedI32Spec::new(-3, 3),
        y: DynBoundedI32Spec::new(-3, 3),
    };
    let mut table: DenseTable<DynamicCoordState, GridAction, f64> =
        DenseTable::from_spec(state_spec, (), -1.0);

    let state = DynamicCoordState {
        x: DynBoundedI32::new(2, &state_spec.x),
        y: DynBoundedI32::new(0, &state_spec.y),
    };
    let action = GridAction::Down;

    assert_eq!(table.get(&state, &action), -1.0);

    *table.get_mut(&state, &action) = 4.2;
    assert_eq!(table.get(&state, &action), 4.2);
    assert_eq!(table.best_action(&state), GridAction::Down);
}

#[test]
fn test_dense_q_table_stack_storage() {
    const N: usize = CoordState::CARDINALITY * GridAction::CARDINALITY;
    let mut table: DenseTable<CoordState, GridAction, f64, [f64; N]> =
        DenseTable::from_storage([0.0; N], (), ());

    let state = CoordState {
        x: BoundedI32::new(0),
        y: BoundedI32::new(0),
    };
    *table.get_mut(&state, &GridAction::Down) = 3.0;
    assert_eq!(table.best_action(&state), GridAction::Down);
}

#[test]
fn test_sparse_table() {
    let mut table = SparseTable::new(0.0_f64, StrideActionSpace::static_space());

    let state = CoordState {
        x: BoundedI32::new(1),
        y: BoundedI32::new(2),
    };

    assert_eq!(table.get(&state, &GridAction::Up), 0.0);
    assert_eq!(table.get(&state, &GridAction::Down), 0.0);

    *table.get_mut(&state, &GridAction::Up) = -5.0;
    assert_eq!(table.get(&state, &GridAction::Up), -5.0);
    assert_eq!(table.get(&state, &GridAction::Down), 0.0);
    assert_eq!(table.best_action(&state), GridAction::Down);
}

#[test]
fn test_consistent_argmax_tie_breaking() {
    let sparse_table = SparseTable::new(0.0_f64, StrideActionSpace::static_space());
    let dense_table: DenseTable<CoordState, GridAction, f64> = DenseTable::new(0.0);

    let state = CoordState {
        x: BoundedI32::new(1),
        y: BoundedI32::new(2),
    };

    assert_eq!(
        sparse_table.get(&state, &GridAction::Up),
        dense_table.get(&state, &GridAction::Up)
    );
    assert_eq!(
        sparse_table.get(&state, &GridAction::Down),
        dense_table.get(&state, &GridAction::Down)
    );
    // Both use strict `>`, so ties pick the first action in index order (`Up`).
    assert_eq!(
        sparse_table.best_action(&state),
        dense_table.best_action(&state)
    );
    assert_eq!(dense_table.best_action(&state), GridAction::Up);
}

#[test]
fn test_epsilon_greedy_policy_and_prob() {
    let mut table: DenseTable<CoordState, GridAction, f64> = DenseTable::new(0.0);
    let state = CoordState {
        x: BoundedI32::new(0),
        y: BoundedI32::new(0),
    };
    *table.get_mut(&state, &GridAction::Down) = 10.0;

    let policy = FixedEpsilonGreedy::new(0.2, table, StrideActionSpace::static_space());
    let mut rng = StdRng::seed_from_u64(42);

    let mut greedy_count = 0;
    for _ in 0..100 {
        let decision = policy.act(&state, &mut rng, &mut ());
        let p = decision.prob();
        if *decision.action() == GridAction::Down {
            greedy_count += 1;
            assert!((p - 0.9).abs() < 1e-12);
        } else {
            assert!((p - 0.1).abs() < 1e-12);
        }
    }
    assert!(greedy_count > 70);
}

#[test]
fn test_softmax_policy_and_prob() {
    let mut table: DenseTable<CoordState, GridAction, f64> = DenseTable::new(0.0);
    let state = CoordState {
        x: BoundedI32::new(0),
        y: BoundedI32::new(0),
    };
    *table.get_mut(&state, &GridAction::Up) = 1.0;
    *table.get_mut(&state, &GridAction::Down) = 3.0;

    let policy = SoftMax::new(1.0, table, StrideActionSpace::static_space());
    let mut rng = StdRng::seed_from_u64(7);

    let expected_up = 1.0 / (1.0 + (2.0_f64).exp());
    let expected_down = 1.0 - expected_up;

    for _ in 0..50 {
        let decision = policy.act(&state, &mut rng, &mut ());
        let p = decision.prob();
        match decision.action() {
            GridAction::Up => assert!((p - expected_up).abs() < 1e-12),
            GridAction::Down => assert!((p - expected_down).abs() < 1e-12),
        }
    }
}

#[test]
fn test_ucb_policy() {
    let q_table: DenseTable<CoordState, GridAction, f64> = DenseTable::new(0.0);
    let counts: DenseTable<CoordState, GridAction, usize> = DenseTable::new(0);
    let mut ucb =
        UpperConfidenceBound::new(2.0, q_table, counts, StrideActionSpace::static_space());

    let state = CoordState {
        x: BoundedI32::new(0),
        y: BoundedI32::new(0),
    };
    let mut steps = 0;

    // Both unvisited -> picks first action with +inf UCB score, then mark visited.
    let a1 = ucb.act(&state, &mut steps).into_inner();
    assert_eq!(steps, 1);
    *ucb.counts_mut().get_mut(&state, &a1) += 1;
    *ucb.q_table_mut().get_mut(&state, &a1) = 1.0;

    // Other action is still unvisited (+inf), so UCB must pick it next.
    let a2 = ucb.act(&state, &mut steps).into_inner();
    assert_eq!(steps, 2);
    assert_ne!(a1, a2);
    *ucb.counts_mut().get_mut(&state, &a2) += 1;
    *ucb.q_table_mut().get_mut(&state, &a2) = 10.0;

    // Both visited equally; higher Q-value (`a2`) wins.
    let a3 = ucb.act(&state, &mut steps).into_inner();
    assert_eq!(a3, a2);
}

#[test]
fn test_update_rules() {
    let state = CoordState {
        x: BoundedI32::new(0),
        y: BoundedI32::new(0),
    };

    // 1. Constant alpha
    let mut q: DenseTable<CoordState, GridAction, f64> = DenseTable::new(0.0);
    let mut const_alpha = ConstAlphaUpdateRule { alpha: 0.5 };
    assert!(const_alpha.update_q(&state, &GridAction::Up, 1.0, &mut q, 10.0));
    assert!((q.get(&state, &GridAction::Up) - 5.0).abs() < 1e-12);

    // 2. Sample average
    let mut q_avg: DenseTable<CoordState, GridAction, f64> = DenseTable::new(0.0);
    let counts: DenseTable<CoordState, GridAction, usize> = DenseTable::new(0);
    let mut avg = StateActionAverage { counts };
    assert!(avg.update_q(&state, &GridAction::Up, 1.0, &mut q_avg, 2.0));
    assert!(avg.update_q(&state, &GridAction::Up, 1.0, &mut q_avg, 4.0));
    assert!((q_avg.get(&state, &GridAction::Up) - 3.0).abs() < 1e-12);

    // 3. OIS early-stops when action != greedy
    let mut q_ois: DenseTable<CoordState, GridAction, f64> = DenseTable::new(0.0);
    *q_ois.get_mut(&state, &GridAction::Down) = 10.0;
    let ois_counts: DenseTable<CoordState, GridAction, usize> = DenseTable::new(0);
    let mut ois = OISUpdateRule::new(ois_counts);
    assert!(!ois.update_q(&state, &GridAction::Up, 0.5, &mut q_ois, 2.0));
    ois.reset_episode();
    assert!((ois.w - 1.0).abs() < 1e-12);

    // 4. WIS continues when action == greedy and updates weight W
    let mut q_wis: DenseTable<CoordState, GridAction, f64> = DenseTable::new(0.0);
    *q_wis.get_mut(&state, &GridAction::Down) = 10.0;
    let wis_counts: DenseTable<CoordState, GridAction, f64> = DenseTable::new(0.0);
    let mut wis = WISUpdateRule::new(wis_counts);
    assert!(wis.update_q(&state, &GridAction::Down, 0.5, &mut q_wis, 6.0));
    assert!((q_wis.get(&state, &GridAction::Down) - 6.0).abs() < 1e-12);
    assert!((wis.w - 2.0).abs() < 1e-12);
}

#[test]
fn test_dense_table_cursor_sweep_and_trailing_slices() {
    use stride_index::{StrideCursor, SweepExt};

    let state_spec = DynamicCoordStateSpec {
        x: DynBoundedI32Spec::new(0, 2),
        y: DynBoundedI32Spec::new(0, 1),
    };
    let mut table: DenseTable<DynamicCoordState, GridAction, f64> =
        DenseTable::from_spec(state_spec, (), 0.0);

    let target_state = DynamicCoordState {
        x: DynBoundedI32::new(1, &state_spec.x),
        y: DynBoundedI32::new(1, &state_spec.y),
    };
    *table.get_mut(&target_state, &GridAction::Up) = 3.5;
    *table.get_mut(&target_state, &GridAction::Down) = 7.25;

    let mut cursor = table.head_cursor().unwrap();
    cursor.state.x.set_item(&DynBoundedI32::new(1, &state_spec.x));

    // Sweep y at x = 1 and inspect contiguous action slices via TrailingCursor
    let slices: Vec<&[f64]> = cursor
        .sweep(|c| &mut c.state.y)
        .trailing_slices(table.as_slice())
        .collect();
    assert_eq!(slices, vec![&[0.0, 0.0][..], &[3.5, 7.25][..]]);
}

#[test]
fn test_greedy_policy_with_frozen_slice_table() {
    use tabular_rl::policy::GreedyPolicy;

    let mut owned: DenseTable<CoordState, GridAction, f64> = DenseTable::new(0.0);
    let state = CoordState {
        x: BoundedI32::new(1),
        y: BoundedI32::new(-1),
    };
    *owned.get_mut(&state, &GridAction::Down) = 9.0;

    // Wrap the raw &[f64] slice as a frozen read-only DenseTable for inference
    let frozen: DenseTable<CoordState, GridAction, f64, &[f64]> =
        DenseTable::from_storage(owned.as_slice(), (), ());
    let policy = GreedyPolicy::new(frozen);

    assert_eq!(policy.act(&state, &mut ()).into_inner(), GridAction::Down);
}
