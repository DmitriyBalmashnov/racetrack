pub mod maps;

use racetrack_core::optimizer::{
    off_policy_wis_optimizer, on_policy_first_visit_mc_optimizer, on_policy_mc_optimizer,
    on_policy_opt,
};
use racetrack_core::rollout::RolloutStepResult;
use racetrack_core::stride_index::primitives::DynBoundedI32;
use racetrack_core::stride_index::{StrideCursor, SweepExt};
use racetrack_core::tabular_rl::Policy;
use racetrack_core::tabular_rl::policy::GreedyPolicy;
use racetrack_core::{
    Accel, GridCell, Position, RaceCarEnv, RaceCarGrid, RaceStateTable, Rollout, RolloutResult,
    new_race_table,
};
use serde::{Deserialize, Serialize};

const MAX_VEL: i32 = 3;

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct MapSnapshot {
    pub width: usize,
    pub height: usize,
    /// Row-major (`y * width + x`): 0 = Empty, 1 = Wall, 2 = Start, 3 = Finish.
    pub cells: Vec<u8>,
}

impl MapSnapshot {
    pub fn from_grid(grid: &RaceCarGrid) -> Self {
        let mut cells = Vec::with_capacity(grid.width * grid.height);
        for y in 0..grid.height as i32 {
            for x in 0..grid.width as i32 {
                let code = match grid.get(Position::new(x, y)) {
                    GridCell::Empty => 0,
                    GridCell::Wall => 1,
                    GridCell::Start => 2,
                    GridCell::Finish => 3,
                };
                cells.push(code);
            }
        }
        Self {
            width: grid.width,
            height: grid.height,
            cells,
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum OptimizerKind {
    #[default]
    OnPolicyFirstVisitMc,
    OnPolicyEveryVisitMc,
    OffPolicyWis,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct TrainConfig {
    #[serde(default)]
    pub optimizer: OptimizerKind,
    pub soft_eps: f64,
    pub gamma: f32,
    pub episodes: usize,
    pub rollout_length: usize,
    pub episodes_per_eval: usize,
    pub eval_count: usize,
}

#[derive(Debug, Clone)]
pub struct HeatmapSnapshot {
    pub width: usize,
    pub height: usize,
    /// Row-major (`y * width + x`) pre-standardized color bins:
    /// `0` = wall/unvisited, `1..=255` = `1 + round(254 * sigmoid((q - mean) / std))`.
    pub bins: Vec<u8>,
    pub visited: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub std: f32,
}

#[derive(Debug, Clone)]
pub struct EvalCheckpoint {
    pub iterations: usize,
    pub batch_done: usize,
    pub batch_total: usize,
    pub chunk_steps: usize,
    pub finish_rate: f32,
    pub mean_steps: f32,
    pub rollout_finished: bool,
    pub rollout_len: usize,
    /// Packed stride-9 `i16` per step:
    /// `[pre_x, pre_y, post_x, post_y, post_vx, post_vy, ax, ay, flags]`,
    /// where `flags` bit 0 = `done`, bit 1 = `crashed`.
    pub rollout_steps: Vec<i16>,
    pub heatmap: Option<HeatmapSnapshot>,
}

fn accel_to_i16(a: Accel) -> i16 {
    match a {
        Accel::DEC => -1,
        Accel::NONE => 0,
        Accel::ACC => 1,
    }
}

pub fn pack_rollout_steps(rollout: &RolloutResult) -> Vec<i16> {
    let mut out = Vec::with_capacity(rollout.res.len() * 9);
    for s in rollout.res.iter() {
        let st = s.step_result;
        let pre_speed = st.pre_state.vel.x.abs() + st.pre_state.vel.y.abs();
        let post_speed = st.post_state.vel.x.abs() + st.post_state.vel.y.abs();
        let crashed = !st.done && pre_speed > 0 && post_speed == 0;
        let flags = (st.done as i16) | ((crashed as i16) << 1);
        out.extend_from_slice(&[
            st.pre_state.pos.x as i16,
            st.pre_state.pos.y as i16,
            st.post_state.pos.x as i16,
            st.post_state.pos.y as i16,
            st.post_state.vel.x as i16,
            st.post_state.vel.y as i16,
            accel_to_i16(st.action.x),
            accel_to_i16(st.action.y),
            flags,
        ]);
    }
    out
}

/// Evaluates `q_table` deterministically with [`GreedyPolicy`] (zero RNG).
pub fn eval_greedy_rollout(
    env: &RaceCarEnv,
    q_table: &RaceStateTable<f32>,
    max_steps: usize,
) -> RolloutResult {
    let policy = GreedyPolicy::new(q_table);
    let mut steps = Vec::with_capacity(max_steps);
    let mut state = env.reset();

    for _ in 0..max_steps {
        let action = policy.act(&state.into(), &mut ()).into_inner();
        let step_result = env.step(state, action);
        let done = step_result.done;
        state = step_result.post_state;
        steps.push(RolloutStepResult {
            step_result,
            action_prob: 1.0,
        });
        if done {
            break;
        }
    }

    RolloutResult {
        res: steps.into_boxed_slice(),
    }
}

/// Computes per-cell `max_{vx, vy, a} Q(x, y, vx, vy, a)` using `stride-index` cursors & sweeps,
/// along with `mean` and `std` over visited cells for standardized heatmap scaling.
pub fn compute_q_heatmap(
    q_table: &RaceStateTable<f32>,
    counts: &RaceStateTable<f32>,
    grid: &RaceCarGrid,
    base_q: f32,
) -> HeatmapSnapshot {
    let mut values = vec![f32::NAN; grid.width * grid.height];
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut visited_count = 0usize;
    let mut sum = 0.0f64;

    let Some(mut cursor) = q_table.head_cursor() else {
        return HeatmapSnapshot {
            width: grid.width,
            height: grid.height,
            bins: vec![0u8; grid.width * grid.height],
            visited: 0,
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            std: 0.0,
        };
    };

    let q_slice = q_table.as_slice();
    let c_slice = counts.as_slice();
    let x_spec = q_table.state_spec().x;
    let y_spec = q_table.state_spec().y;

    for y in 0..grid.height as i32 {
        cursor.state.y.set_item(&DynBoundedI32::new(y, &y_spec));
        for x in 0..grid.width as i32 {
            if grid.get(Position::new(x, y)) == GridCell::Wall {
                continue;
            }
            cursor.state.x.set_item(&DynBoundedI32::new(x, &x_spec));

            let mut best = f32::NEG_INFINITY;
            let mut visited = false;
            for range in cursor
                .sweep(|c| &mut c.state.vx)
                .sweep(|c| &mut c.state.vy)
                .trailing_ranges()
            {
                let qs = &q_slice[range.clone()];
                let cs = &c_slice[range];
                for (&qv, &cv) in qs.iter().zip(cs.iter()) {
                    if cv > 0.0 || qv != base_q {
                        visited = true;
                        if qv > best {
                            best = qv;
                        }
                    }
                }
            }

            if visited && best.is_finite() {
                values[y as usize * grid.width + x as usize] = best;
                visited_count += 1;
                sum += best as f64;
                if best < min_v {
                    min_v = best;
                }
                if best > max_v {
                    max_v = best;
                }
            }
        }
    }

    let (mean, std) = if visited_count > 0 {
        let mean_f64 = sum / visited_count as f64;
        let var = values
            .iter()
            .filter(|v| v.is_finite())
            .map(|&v| {
                let d = v as f64 - mean_f64;
                d * d
            })
            .sum::<f64>()
            / visited_count as f64;
        (mean_f64 as f32, var.sqrt() as f32)
    } else {
        min_v = 0.0;
        max_v = 0.0;
        (0.0, 0.0)
    };

    let mut bins = vec![0u8; grid.width * grid.height];
    if visited_count > 0 {
        for (slot, &v) in bins.iter_mut().zip(values.iter()) {
            if v.is_finite() {
                let norm = if std > 1e-6 {
                    1.0 / (1.0 + (-(v - mean) / std).exp())
                } else {
                    0.5
                };
                *slot = 1 + (norm.clamp(0.0, 1.0) * 254.0).round() as u8;
            }
        }
    }

    HeatmapSnapshot {
        width: grid.width,
        height: grid.height,
        bins,
        visited: visited_count,
        min: min_v,
        max: max_v,
        mean,
        std,
    }
}

pub struct TrainerState {
    grid: Box<RaceCarGrid>,
    q_table: RaceStateTable<f32>,
    cumulative_weights: RaceStateTable<f32>,
    base_q: f32,
    total_episodes: usize,
}

impl TrainerState {
    pub fn new(map_name: &str) -> Self {
        let grid = Box::new(maps::build_map(map_name));
        let q_table = new_race_table::<f32>(grid.width, grid.height, MAX_VEL);
        let cumulative_weights = new_race_table::<f32>(grid.width, grid.height, MAX_VEL);
        Self {
            grid,
            q_table,
            cumulative_weights,
            base_q: 0.0,
            total_episodes: 0,
        }
    }

    pub fn reset(&mut self) {
        self.q_table.as_mut_slice().fill(0.0);
        self.cumulative_weights.as_mut_slice().fill(0.0);
        self.base_q = 0.0;
        self.total_episodes = 0;
    }

    pub fn seed_demonstrations(&mut self, rollouts: Vec<RolloutResult>) -> HeatmapSnapshot {
        self.reset();
        self.base_q = -100.0;
        self.q_table.as_mut_slice().fill(self.base_q);
        for rollout in rollouts {
            on_policy_opt(
                &mut self.q_table,
                &mut self.cumulative_weights,
                rollout,
                1.0,
                0.9,
            );
        }
        compute_q_heatmap(
            &self.q_table,
            &self.cumulative_weights,
            &self.grid,
            self.base_q,
        )
    }

    pub fn train(&mut self, config: &TrainConfig, mut on_checkpoint: impl FnMut(EvalCheckpoint)) {
        let env = RaceCarEnv { grid: &self.grid };
        let step = config.episodes_per_eval.max(1);
        let eval_count = config.eval_count.max(1);

        let total_evals = config.episodes.div_ceil(step);
        let heatmap_every = total_evals.div_ceil(20).max(1);
        let mut eval_idx = 0usize;
        let mut done = 0usize;
        while done < config.episodes {
            let chunk = step.min(config.episodes - done);
            let rollout = Rollout::new(config.rollout_length);
            let train_steps = match config.optimizer {
                OptimizerKind::OnPolicyFirstVisitMc => on_policy_first_visit_mc_optimizer(
                    &env,
                    config.gamma,
                    chunk as i32,
                    &mut self.q_table,
                    &mut self.cumulative_weights,
                    config.soft_eps,
                    rollout,
                ),
                OptimizerKind::OnPolicyEveryVisitMc => on_policy_mc_optimizer(
                    &env,
                    config.gamma,
                    chunk as i32,
                    &mut self.q_table,
                    &mut self.cumulative_weights,
                    config.soft_eps,
                    rollout,
                ),
                OptimizerKind::OffPolicyWis => off_policy_wis_optimizer(
                    &env,
                    config.gamma,
                    chunk as i32,
                    &mut self.q_table,
                    &mut self.cumulative_weights,
                    config.soft_eps,
                    rollout,
                ),
            };
            done += chunk;
            self.total_episodes += chunk;

            let mut finished = 0usize;
            let mut total_steps = 0usize;
            let mut best_rollout: Option<RolloutResult> = None;

            for _ in 0..eval_count {
                let r = eval_greedy_rollout(&env, &self.q_table, 60);
                let is_done = r.res.last().is_some_and(|s| s.step_result.done);
                if is_done {
                    finished += 1;
                }
                total_steps += r.res.len();
                let replace = match &best_rollout {
                    None => true,
                    Some(prev) => {
                        let prev_done = prev.res.last().is_some_and(|s| s.step_result.done);
                        (is_done && !prev_done)
                            || (is_done == prev_done && r.res.len() < prev.res.len())
                    }
                };
                if replace {
                    best_rollout = Some(r);
                }
            }

            eval_idx += 1;
            let best = best_rollout.expect("eval_count >= 1");
            let rollout_finished = best.res.last().is_some_and(|s| s.step_result.done);
            let rollout_len = best.res.len();
            let rollout_steps = pack_rollout_steps(&best);

            let want_heatmap =
                eval_idx == 1 || done >= config.episodes || eval_idx.is_multiple_of(heatmap_every);
            let heatmap = want_heatmap.then(|| {
                compute_q_heatmap(
                    &self.q_table,
                    &self.cumulative_weights,
                    &self.grid,
                    self.base_q,
                )
            });

            on_checkpoint(EvalCheckpoint {
                iterations: self.total_episodes,
                batch_done: done,
                batch_total: config.episodes,
                chunk_steps: train_steps + total_steps,
                finish_rate: finished as f32 / eval_count as f32,
                mean_steps: total_steps as f32 / eval_count as f32,
                rollout_finished,
                rollout_len,
                rollout_steps,
                heatmap,
            });
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm_api {
    use super::*;
    use racetrack_core::{Action, CarState, StepResult};
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen(start)]
    pub fn init_panic_hook() {
        console_error_panic_hook::set_once();
    }

    #[wasm_bindgen]
    pub struct EnvHandle {
        grid: Box<RaceCarGrid>,
    }

    #[wasm_bindgen]
    impl EnvHandle {
        #[wasm_bindgen(constructor)]
        pub fn new(map_name: &str) -> Self {
            Self {
                grid: Box::new(maps::build_map(map_name)),
            }
        }

        pub fn map_snapshot(&self) -> Result<JsValue, JsValue> {
            serde_wasm_bindgen::to_value(&MapSnapshot::from_grid(&self.grid))
                .map_err(|e| JsValue::from_str(&e.to_string()))
        }

        pub fn reset(&self) -> Result<JsValue, JsValue> {
            let env = RaceCarEnv { grid: &self.grid };
            serde_wasm_bindgen::to_value(&env.reset())
                .map_err(|e| JsValue::from_str(&e.to_string()))
        }

        pub fn step(&self, state: JsValue, action: JsValue) -> Result<JsValue, JsValue> {
            let state: CarState = serde_wasm_bindgen::from_value(state)
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            let action: Action = serde_wasm_bindgen::from_value(action)
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            let env = RaceCarEnv { grid: &self.grid };
            let res: StepResult = env.step(state, action);
            serde_wasm_bindgen::to_value(&res).map_err(|e| JsValue::from_str(&e.to_string()))
        }
    }

    fn set_prop(obj: &js_sys::Object, key: &str, val: &JsValue) {
        let _ = js_sys::Reflect::set(obj, &JsValue::from_str(key), val);
    }

    fn heatmap_to_js(h: &HeatmapSnapshot) -> JsValue {
        let obj = js_sys::Object::new();
        set_prop(&obj, "width", &JsValue::from_f64(h.width as f64));
        set_prop(&obj, "height", &JsValue::from_f64(h.height as f64));
        set_prop(&obj, "bins", &js_sys::Uint8Array::from(h.bins.as_slice()));
        set_prop(&obj, "visited", &JsValue::from_f64(h.visited as f64));
        set_prop(&obj, "min", &JsValue::from_f64(h.min as f64));
        set_prop(&obj, "max", &JsValue::from_f64(h.max as f64));
        set_prop(&obj, "mean", &JsValue::from_f64(h.mean as f64));
        set_prop(&obj, "std", &JsValue::from_f64(h.std as f64));
        obj.into()
    }

    fn checkpoint_to_js(cp: &EvalCheckpoint) -> JsValue {
        let obj = js_sys::Object::new();
        set_prop(&obj, "iterations", &JsValue::from_f64(cp.iterations as f64));
        set_prop(&obj, "batch_done", &JsValue::from_f64(cp.batch_done as f64));
        set_prop(
            &obj,
            "batch_total",
            &JsValue::from_f64(cp.batch_total as f64),
        );
        set_prop(
            &obj,
            "chunk_steps",
            &JsValue::from_f64(cp.chunk_steps as f64),
        );
        set_prop(
            &obj,
            "finish_rate",
            &JsValue::from_f64(cp.finish_rate as f64),
        );
        set_prop(&obj, "mean_steps", &JsValue::from_f64(cp.mean_steps as f64));
        set_prop(
            &obj,
            "rollout_finished",
            &JsValue::from_bool(cp.rollout_finished),
        );
        set_prop(
            &obj,
            "rollout_len",
            &JsValue::from_f64(cp.rollout_len as f64),
        );
        set_prop(
            &obj,
            "steps",
            &js_sys::Int16Array::from(cp.rollout_steps.as_slice()),
        );
        let hm = match &cp.heatmap {
            Some(h) => heatmap_to_js(h),
            None => JsValue::NULL,
        };
        set_prop(&obj, "heatmap", &hm);
        obj.into()
    }

    #[wasm_bindgen]
    pub struct TrainerHandle {
        inner: TrainerState,
    }

    #[wasm_bindgen]
    impl TrainerHandle {
        #[wasm_bindgen(constructor)]
        pub fn new(map_name: &str) -> Self {
            Self {
                inner: TrainerState::new(map_name),
            }
        }

        pub fn reset(&mut self) {
            self.inner.reset();
        }

        pub fn seed_demonstrations(&mut self, rollouts: JsValue) -> Result<JsValue, JsValue> {
            let rollouts: Vec<RolloutResult> = serde_wasm_bindgen::from_value(rollouts)
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            let heatmap = self.inner.seed_demonstrations(rollouts);
            Ok(heatmap_to_js(&heatmap))
        }

        pub fn train(
            &mut self,
            config: JsValue,
            on_progress: &js_sys::Function,
        ) -> Result<(), JsValue> {
            let config: TrainConfig = serde_wasm_bindgen::from_value(config)
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            self.inner.train(&config, |checkpoint| {
                let val = checkpoint_to_js(&checkpoint);
                let _ = on_progress.call1(&JsValue::NULL, &val);
            });
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heatmap_and_greedy_eval_smoke() {
        for optimizer in [
            OptimizerKind::OnPolicyFirstVisitMc,
            OptimizerKind::OnPolicyEveryVisitMc,
            OptimizerKind::OffPolicyWis,
        ] {
            let mut trainer = TrainerState::new("small");
            let mut checkpoints = 0;
            trainer.train(
                &TrainConfig {
                    optimizer,
                    soft_eps: 0.2,
                    gamma: 0.9,
                    episodes: 20,
                    rollout_length: 30,
                    episodes_per_eval: 10,
                    eval_count: 3,
                },
                |cp| {
                    checkpoints += 1;
                    let hm = cp.heatmap.as_ref().expect("first & last eval emit heatmap");
                    assert_eq!(hm.bins.len(), 9 * 9);
                    assert_eq!(cp.rollout_steps.len(), cp.rollout_len * 9);
                    assert!((0.0..=1.0).contains(&cp.finish_rate));
                },
            );
            assert_eq!(checkpoints, 2);
        }
    }
}
