use crate::{
        line::LineSegment, 
        state::{CarState, GridCell, ManhattanLength, RaceCarGrid, Velocity},
        action::Action,
};
use serde::{Deserialize, Serialize};


#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepResult {
    pub pre_state: CarState,
    pub post_state: CarState,
    pub reward: i32,
    pub action: Action,
    pub done: bool,
}

pub struct RaceCarEnv<'a> {
    pub grid: &'a RaceCarGrid,
}

impl<'a> RaceCarEnv<'a> {
    pub fn reset(&self) -> CarState {
        let new_car_pos = self.grid.random_start_pos().expect("map should have start.");
        let new_vel = Velocity::new(0, 0);
        CarState {
            pos: new_car_pos,
            vel: new_vel
        }
    }

    pub fn step(&self, state:CarState, action: Action) -> StepResult {
        let car_state = state;
        let accel = action.to_accel();
        let mut new_vel = car_state.vel + accel;

        new_vel.x = new_vel.x.clamp(0, 3);
        new_vel.y = new_vel.y.clamp(0, 3);

        if new_vel.manhattan_length() == 0 {
            new_vel = car_state.vel;
        }

        let new_pos = car_state.pos + new_vel;
        let car_path = LineSegment { start: car_state.pos, end: new_pos };
        
        let mut new_state = CarState{pos: new_pos, vel: new_vel};

        for (pos, cell) in car_path.thin_iter().map(|pos| (pos, self.grid.get(pos))) {
            match cell {
                GridCell::Wall => {
                    return StepResult {
                        pre_state: car_state,
                        post_state: self.reset(),
                        reward: -1,
                        action,
                        done: false,
                    };
                }
                GridCell::Finish => {
                    new_state.pos = pos;
                    return StepResult {
                        pre_state: car_state,
                        post_state: new_state,
                        reward: -1,
                        action,
                        done: true,
                    };
                }
                _ => {}
            }
        }
        StepResult {
            pre_state: car_state,
            post_state: new_state,
            reward: -1,
            action,
            done: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::MapBuilder;
    use crate::Position;
    use crate::Accel;

    use super::*;

    fn simple_grid() -> RaceCarGrid {
        MapBuilder::new(5, 5)
            .set(Position::new(4, 2), GridCell::Finish)
            .set(Position::new(4, 3), GridCell::Wall)
            .set(Position::new(0, 0), GridCell::Start)
            .set(Position::new(2, 2), GridCell::Wall)
            .bake()
    } 

    #[test]
    fn test_collide_wall_diag() {
        let grid = simple_grid();
        let env = RaceCarEnv { grid: &grid };
        let state = CarState { pos: Position::new(0, 0), vel: Velocity::new(3, 3) };
        let result = env.step(state, Action{ x: Accel::NONE, y: Accel::NONE });
        assert_eq!(result.post_state.pos, Position::new(0, 0));
        assert_eq!(result.post_state.vel, Velocity::new(0, 0));
        assert_eq!(result.done, false);
    }

    #[test]
    fn test_collide_wall_straight() {
        let grid = simple_grid();
        let env = RaceCarEnv { grid: &grid };
        let state = CarState { pos: Position::new(2, 0), vel: Velocity::new(0, 3) };
        let result = env.step(state, Action{ x: Accel::NONE, y: Accel::NONE });
        assert_eq!(result.post_state.pos, Position::new(0, 0));
        assert_eq!(result.post_state.vel, Velocity::new(0, 0));
        assert_eq!(result.done, false);
    }

    #[test]
    fn test_collide_finish() {
        let grid = simple_grid();
        let env = RaceCarEnv { grid: &grid };
        let state = CarState { pos: Position::new(4, 0), vel: Velocity::new(0, 3) };
        let result = env.step(state, Action{ x: Accel::NONE, y: Accel::NONE });
        assert_eq!(result.post_state.pos.x, 4);
        assert_eq!(result.post_state.pos.y, 2);
        assert_eq!(result.done, true);
    }

    #[test]
    fn test_race_table_cursor_sweep() {
        use crate::{Action, CarStateKey, new_race_table};
        use stride_index::{StrideCursor, StrideIndex, SweepExt};
        use tabular_rl::StateActionTableMut;

        let mut q = new_race_table::<f32>(5, 5, 3);
        let target = CarState {
            pos: Position::new(2, 1),
            vel: Velocity::new(1, 0),
        };
        let target_key = CarStateKey::from(target);
        let accel = Action {
            x: Accel::ACC,
            y: Accel::NONE,
        };
        *q.get_mut(&target_key, &accel) = 42.0;

        let mut cursor = q.head_cursor().unwrap();
        cursor.state.set_item(&target_key);
        assert_eq!(CarState::from(cursor.state.item()), target);
        assert_eq!(q.trailing_slice(&cursor)[accel.index()], 42.0);

        // Sweep velocity axes at pos = (2, 1) and check trailing action slices
        let max_q = cursor
            .sweep(|c| &mut c.state.vx)
            .sweep(|c| &mut c.state.vy)
            .trailing_slices(q.as_slice())
            .flat_map(|slice| slice.iter().copied())
            .fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(max_q, 42.0);
    }
}
