use racetrack_core::tabular_rl::StrideActionSpace;
use racetrack_core::tabular_rl::policy::FixedEpsilonGreedy;
use racetrack_core::{GridCell, MapBuilder, Position, RaceCarEnv, Rollout, new_race_table};

fn main() {
    println!("--- Building a 10x10 Racetrack ---");

    let grid = MapBuilder::new(10, 10)
        .setline(Position::new(0, 0), Position::new(9, 0), GridCell::Wall)
        .setline(Position::new(0, 0), Position::new(0, 9), GridCell::Wall)
        .setline(Position::new(9, 0), Position::new(9, 9), GridCell::Wall)
        .setline(Position::new(0, 9), Position::new(9, 9), GridCell::Wall)
        // Create a start line at y=1, and finish line at y=8
        .setline(Position::new(1, 1), Position::new(4, 1), GridCell::Start)
        .setline(Position::new(1, 8), Position::new(8, 8), GridCell::Finish)
        .bake();

    let env = RaceCarEnv { grid: &grid };
    let q_table = new_race_table::<f32>(grid.width, grid.height, 3);
    let policy = FixedEpsilonGreedy::new(1.0, &q_table, StrideActionSpace::static_space());

    let runner = Rollout::new(30);
    let mut rng = rand::rng();
    let rollout_result = runner.rollout(&env, &policy, &mut rng);

    println!("\n--- Rollout Results ---");
    for (step_idx, rollout_step) in rollout_result.res.iter().enumerate() {
        let step = rollout_step.step_result;
        println!(
            "Step {:02}: Pos({:2}, {:2}) | Vel({:2}, {:2}) | Action({:2}, {:2}) | Done: {}",
            step_idx + 1,
            step.post_state.pos.x,
            step.post_state.pos.y,
            step.post_state.vel.x,
            step.post_state.vel.y,
            step.action.x as i8,
            step.action.y as i8,
            step.done
        );
    }
}
