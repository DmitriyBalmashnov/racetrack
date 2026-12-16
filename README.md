# Racetrack RL

Tabular reinforcement learning on the Sutton & Barto racetrack environment, written in Rust with [`stride-index`](https://crates.io/crates/stride-index) and compiled to WebAssembly for a browser dashboard.

## Workspace Crates

- **`tabular-rl`** — Generic tabular RL primitives (`DenseTable`, `SparseTable`, `FixedEpsilonGreedy`, `GreedyPolicy`, `TrajectoryExt`, update rules).
- **`racetrack-core`** — Racetrack grid environment, collision/physics, `CarStateKey` stride indexing, rollout engine, and Monte Carlo optimizers (on-policy first-visit, on-policy every-visit, off-policy weighted importance sampling).
- **`racetrack-js`** — Vanilla JS + Canvas2D browser demo backed by Rust/WASM (main-thread env + Web Worker trainer).

## Running Locally

```bash
# Run workspace tests
cargo test --workspace

# Serve the browser demo (requires trunk & wasm32-unknown-unknown)
cd racetrack-js
trunk serve
```
