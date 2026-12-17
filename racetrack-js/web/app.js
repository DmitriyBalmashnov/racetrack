import init, { EnvHandle } from "../racetrack-js.js";

// --- DOM Elements ---
const canvas = document.getElementById("track-canvas");
const ctx = canvas.getContext("2d");
const viewport = document.querySelector(".viewport");

const mapSelect = document.getElementById("map-select");
const modeSelect = document.getElementById("mode-select");
const speedSlider = document.getElementById("speed-slider");
const speedVal = document.getElementById("speed-val");
const heatmapToggle = document.getElementById("heatmap-toggle");

const playerCard = document.getElementById("player-card");
const demoControls = document.getElementById("demo-controls");
const demoStepsEl = document.getElementById("demo-steps");
const demoCountEl = document.getElementById("demo-count");
const submitDemoBtn = document.getElementById("submit-demo-btn");

const playbackCard = document.getElementById("playback-card");
const rolloutBadge = document.getElementById("rollout-badge");
const genSlider = document.getElementById("gen-slider");
const genVal = document.getElementById("gen-val");
const frameSlider = document.getElementById("frame-slider");
const frameVal = document.getElementById("frame-val");
const playBtn = document.getElementById("play-btn");
const prevFrameBtn = document.getElementById("prev-frame-btn");
const nextFrameBtn = document.getElementById("next-frame-btn");

const trainStatus = document.getElementById("train-status");
const progressFill = document.getElementById("progress-fill");
const metricEpisodes = document.getElementById("metric-episodes");
const metricEpsSec = document.getElementById("metric-eps-sec");
const metricFinish = document.getElementById("metric-finish");
const metricSteps = document.getElementById("metric-steps");
const sparkFinish = document.getElementById("spark-finish");
const sparkSteps = document.getElementById("spark-steps");

const optimizerSelect = document.getElementById("optimizer-select");
const gammaSlider = document.getElementById("gamma-slider");
const gammaVal = document.getElementById("gamma-val");
const epsSlider = document.getElementById("eps-slider");
const epsVal = document.getElementById("eps-val");
const episodesSlider = document.getElementById("episodes-slider");
const episodesVal = document.getElementById("episodes-val");
const rolloutLenSlider = document.getElementById("rollout-len-slider");
const rolloutLenVal = document.getElementById("rollout-len-val");
const evalEverySlider = document.getElementById("eval-every-slider");
const evalEveryVal = document.getElementById("eval-every-val");
const budgetLockBtn = document.getElementById("budget-lock-btn");
const memoryEstimateEl = document.getElementById("memory-estimate");
const trainBtn = document.getElementById("train-btn");
const resetBtn = document.getElementById("reset-btn");

const hudPos = document.getElementById("hud-pos");
const hudVel = document.getElementById("hud-vel");
const hudAction = document.getElementById("hud-action");
const hudQRange = document.getElementById("hud-qrange");

const touchDpad = document.getElementById("touch-dpad");
const touchControlButtons = document.querySelectorAll("[data-code]");

// --- Application State ---
let env = null;
let mapData = null; // { width, height, cells }
let worker = null;

const SAFE_MAX_CHECKPOINTS = 150;

const state = {
  mode: "player", // "player" | "demo" | "ai"
  tps: 6,
  showHeatmap: true,
  isTraining: false,
  budgetUnlocked: false,

  // Player / Demo
  car: null,
  playerTrail: [],
  playerActive: false,
  timeoutUntil: 0,
  heldKeys: new Set(),
  bufferedAction: { x: "NONE", y: "NONE" },
  currDemo: [],
  allDemos: [],

  // AI Playback & Metrics
  checkpoints: [], // EvalCheckpoint[]
  heatmap: null,
  genIdx: 0,
  frameIdx: 0,
  playing: false,
};

// --- Helpers ---
function episodesFromSlider() {
  return Math.round(Math.pow(10, parseFloat(episodesSlider.value)));
}

function formatBytes(bytes) {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 ** 3)).toFixed(2)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 ** 2)).toFixed(1)} MB`;
  return `${Math.round(bytes / 1024)} KB`;
}

function syncBudgetConstraints() {
  const episodes = episodesFromSlider();
  const minSafeEval = Math.max(10, Math.ceil(episodes / SAFE_MAX_CHECKPOINTS / 10) * 10);

  if (!state.budgetUnlocked) {
    evalEverySlider.min = String(minSafeEval);
    if (parseInt(evalEverySlider.value, 10) < minSafeEval) {
      evalEverySlider.value = String(minSafeEval);
    }
    evalEverySlider.max = String(Math.max(1000, minSafeEval * 5));
  } else {
    evalEverySlider.min = "1";
    evalEverySlider.max = String(Math.max(1000, minSafeEval * 5));
  }
  evalEveryVal.textContent = parseInt(evalEverySlider.value, 10).toLocaleString();

  budgetLockBtn.textContent = state.budgetUnlocked
    ? "🔓 Unlocked (No Memory Cap)"
    : `🔒 Safe Memory Budget (≤${SAFE_MAX_CHECKPOINTS} ckpts)`;
  budgetLockBtn.classList.toggle("unlocked", state.budgetUnlocked);

  if (state.budgetUnlocked && mapData) {
    // Q-table + cumulative weights: 2 * width * height * 4 * 4 * 9 * 4 bytes (f32)
    const cells = mapData.width * mapData.height;
    const qTableBytes = 2 * cells * 4 * 4 * 9 * 4;
    const evalEvery = Math.max(1, parseInt(evalEverySlider.value, 10));
    const plannedNew = Math.ceil(episodes / evalEvery);
    const totalCkpts = state.checkpoints.length + plannedNew;
    // Per checkpoint: packed Int16Array rollout (~1.1KB) + shared Uint8Array heatmap every ~N evals (~1.7KB)
    const bytesPerCkpt = 1100 + Math.ceil(cells / 10);
    const historyBytes = totalCkpts * bytesPerCkpt;
    const totalBytes = qTableBytes + historyBytes;

    memoryEstimateEl.classList.remove("hidden", "warn", "danger");
    if (totalBytes > 250 * 1024 * 1024) {
      memoryEstimateEl.classList.add("danger");
    } else if (totalBytes > 80 * 1024 * 1024) {
      memoryEstimateEl.classList.add("warn");
    }
    memoryEstimateEl.textContent =
      `Est. RAM: ${formatBytes(qTableBytes)} Q-tables + ` +
      `${formatBytes(historyBytes)} (${totalCkpts.toLocaleString()} ckpts) ≈ ${formatBytes(totalBytes)}`;
  } else {
    memoryEstimateEl.classList.add("hidden");
  }
}

function decimateCheckpointsIfNeeded() {
  if (state.budgetUnlocked || state.checkpoints.length <= SAFE_MAX_CHECKPOINTS) return;
  const kept = [];
  const last = state.checkpoints.length - 1;
  for (let i = 0; i < last; i += 2) {
    kept.push(state.checkpoints[i]);
  }
  kept.push(state.checkpoints[last]);
  state.checkpoints = kept;
  state.genIdx = Math.min(state.genIdx, state.checkpoints.length - 1);
}

function accelToInt(a) {
  return a === "ACC" ? 1 : a === "DEC" ? -1 : 0;
}

function intToAccel(v) {
  return v > 0 ? "ACC" : v < 0 ? "DEC" : "NONE";
}

function heatColor(t) {
  // Smooth navy -> teal -> amber ramp
  const clamped = Math.max(0, Math.min(1, t));
  let r, g, b;
  if (clamped < 0.5) {
    const u = clamped * 2;
    r = Math.round(18 + u * (20 - 18));
    g = Math.round(38 + u * (145 - 38));
    b = Math.round(82 + u * (150 - 82));
  } else {
    const u = (clamped - 0.5) * 2;
    r = Math.round(20 + u * (245 - 20));
    g = Math.round(145 + u * (190 - 145));
    b = Math.round(150 + u * (45 - 150));
  }
  return `rgba(${r}, ${g}, ${b}, 0.62)`;
}

// Precomputed 256-entry color LUT (0 = unvisited/empty, 1..255 = standardized ramp)
const HEAT_LUT = Array.from({ length: 256 }, (_, i) =>
  i === 0 ? null : heatColor((i - 1) / 254)
);

// --- Canvas Rendering ---
function resizeCanvas() {
  if (!mapData) return;
  const compact = window.innerWidth <= 820;
  const padX = compact ? 20 : 40;
  const padY = compact ? 52 : 40;
  const availW = Math.max(140, viewport.clientWidth - padX);
  const availH = Math.max(140, viewport.clientHeight - padY);
  const cell = Math.max(2, Math.floor(Math.min(availW / mapData.width, availH / mapData.height)));
  const dpr = window.devicePixelRatio || 1;
  const cssW = cell * mapData.width;
  const cssH = cell * mapData.height;

  canvas.style.width = `${cssW}px`;
  canvas.style.height = `${cssH}px`;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  render();
}

function cellToCanvas(x, y, cell) {
  return {
    cx: x * cell,
    cy: (mapData.height - 1 - y) * cell,
  };
}

function currentRenderData() {
  if (state.mode === "ai" && state.checkpoints.length > 0) {
    const cp = state.checkpoints[state.genIdx];
    const len = cp.rollout_len;
    if (len > 0) {
      const idx = Math.min(state.frameIdx, len - 1);
      const base = idx * 9;
      const s = cp.steps;
      return {
        car: { pos: [s[base + 2], s[base + 3]], vel: [s[base + 4], s[base + 5]] },
        action: { x: intToAccel(s[base + 6]), y: intToAccel(s[base + 7]) },
        packedTrail: s,
        packedTrailLen: idx + 1,
        trail: null,
        heatmap: cp.heatmap,
      };
    }
  }
  return {
    car: state.car,
    action: state.bufferedAction,
    packedTrail: null,
    packedTrailLen: 0,
    trail: state.playerTrail,
    heatmap: state.heatmap,
  };
}

function render() {
  if (!mapData) return;
  const cssW = parseFloat(canvas.style.width) || canvas.width;
  const cell = cssW / mapData.width;
  const { car, action, packedTrail, packedTrailLen, trail, heatmap } = currentRenderData();

  ctx.clearRect(0, 0, cssW, cell * mapData.height);

  // 1. Track cells + optional Q-value heatmap (pre-standardized Uint8Array bins + LUT)
  const hasHeat = state.showHeatmap && heatmap && heatmap.visited > 0;
  const bins = hasHeat ? heatmap.bins : null;

  for (let y = 0; y < mapData.height; y++) {
    for (let x = 0; x < mapData.width; x++) {
      const idx = y * mapData.width + x;
      const code = mapData.cells[idx];
      const { cx, cy } = cellToCanvas(x, y, cell);

      if (code === 1) {
        ctx.fillStyle = "#2b3344";
      } else if (code === 2) {
        ctx.fillStyle = "#d97706";
      } else if (code === 3) {
        // Checkered finish line
        ctx.fillStyle = (x + y) % 2 === 0 ? "#10b981" : "#065f46";
      } else {
        ctx.fillStyle = "#12161f";
      }
      ctx.fillRect(cx, cy, cell - 0.6, cell - 0.6);

      if (bins && code !== 1) {
        const bin = bins[idx];
        if (bin !== 0) {
          ctx.fillStyle = HEAT_LUT[bin];
          ctx.fillRect(cx, cy, cell - 0.6, cell - 0.6);
        }
      }
    }
  }

  // 2. Trajectory trail (fading alpha + centerline)
  if (packedTrail && packedTrailLen > 0) {
    const n = packedTrailLen;
    ctx.lineWidth = Math.max(1.5, cell * 0.18);
    ctx.lineCap = "round";
    for (let i = 0; i < n; i++) {
      const b = i * 9;
      const alpha = 0.2 + 0.75 * ((i + 1) / n);
      const p0 = cellToCanvas(packedTrail[b], packedTrail[b + 1], cell);
      const p1 = cellToCanvas(packedTrail[b + 2], packedTrail[b + 3], cell);
      const crashed = (packedTrail[b + 8] & 2) !== 0;

      ctx.strokeStyle = crashed
        ? `rgba(248, 113, 113, ${alpha})`
        : `rgba(56, 189, 248, ${alpha})`;
      ctx.beginPath();
      ctx.moveTo(p0.cx + cell * 0.5, p0.cy + cell * 0.5);
      ctx.lineTo(p1.cx + cell * 0.5, p1.cy + cell * 0.5);
      ctx.stroke();
    }
  } else if (trail && trail.length > 0) {
    const n = trail.length;
    ctx.lineWidth = Math.max(1.5, cell * 0.18);
    ctx.lineCap = "round";
    for (let i = 0; i < n; i++) {
      const s = trail[i];
      const alpha = 0.2 + 0.75 * ((i + 1) / n);
      const a = cellToCanvas(s.pre_state.pos[0], s.pre_state.pos[1], cell);
      const b = cellToCanvas(s.post_state.pos[0], s.post_state.pos[1], cell);
      const crashed =
        !s.done &&
        (Math.abs(s.pre_state.vel[0]) + Math.abs(s.pre_state.vel[1]) > 0) &&
        (Math.abs(s.post_state.vel[0]) + Math.abs(s.post_state.vel[1]) === 0);

      ctx.strokeStyle = crashed
        ? `rgba(248, 113, 113, ${alpha})`
        : `rgba(56, 189, 248, ${alpha})`;
      ctx.beginPath();
      ctx.moveTo(a.cx + cell * 0.5, a.cy + cell * 0.5);
      ctx.lineTo(b.cx + cell * 0.5, b.cy + cell * 0.5);
      ctx.stroke();
    }
  }

  // 3. Car + Velocity Vector Arrow
  if (car) {
    const { cx, cy } = cellToCanvas(car.pos[0], car.pos[1], cell);
    const pad = Math.max(1, cell * 0.12);
    const radius = Math.max(2, cell * 0.22);

    ctx.fillStyle = "#fb7185";
    ctx.beginPath();
    ctx.roundRect(cx + pad, cy + pad, cell - pad * 2, cell - pad * 2, radius);
    ctx.fill();

    // Velocity arrow
    const vx = car.vel[0];
    const vy = car.vel[1];
    if (vx !== 0 || vy !== 0) {
      const sx = cx + cell * 0.5;
      const sy = cy + cell * 0.5;
      const ex = sx + vx * cell;
      const ey = sy - vy * cell; // y-axis flipped

      ctx.strokeStyle = "#fde047";
      ctx.fillStyle = "#fde047";
      ctx.lineWidth = Math.max(1.5, cell * 0.14);
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(ex, ey);
      ctx.stroke();

      const angle = Math.atan2(ey - sy, ex - sx);
      const head = Math.max(4, cell * 0.35);
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - head * Math.cos(angle - 0.5), ey - head * Math.sin(angle - 0.5));
      ctx.lineTo(ex - head * Math.cos(angle + 0.5), ey - head * Math.sin(angle + 0.5));
      ctx.closePath();
      ctx.fill();
    }

    hudPos.textContent = `Pos (${car.pos[0]}, ${car.pos[1]})`;
    hudVel.textContent = `Vel (${vx}, ${vy})`;
  }

  if (action) {
    hudAction.textContent = `Accel (${accelToInt(action.x)}, ${accelToInt(action.y)})`;
    const activeMap = {
      KeyW: action.y === "ACC",
      KeyS: action.y === "DEC",
      KeyA: action.x === "DEC",
      KeyD: action.x === "ACC",
    };
    touchControlButtons.forEach((btn) => {
      btn.classList.toggle("active", Boolean(activeMap[btn.dataset.code]));
    });
  }

  if (hasHeat) {
    hudQRange.classList.remove("hidden");
    hudQRange.textContent = `Q μ=${heatmap.mean.toFixed(1)} σ=${heatmap.std.toFixed(1)} [${heatmap.min.toFixed(1)}, ${heatmap.max.toFixed(1)}]`;
  } else {
    hudQRange.classList.add("hidden");
  }
}

function drawSparkline(canvasEl, values, color, minOverride = null, maxOverride = null) {
  const sctx = canvasEl.getContext("2d");
  const w = canvasEl.width;
  const h = canvasEl.height;
  sctx.clearRect(0, 0, w, h);
  if (values.length === 0) return;

  const minV = minOverride !== null ? minOverride : Math.min(...values);
  const maxV = maxOverride !== null ? maxOverride : Math.max(...values);
  const span = Math.max(maxV - minV, 1e-4);
  const padY = 5;

  sctx.strokeStyle = color;
  sctx.lineWidth = 1.8;
  sctx.beginPath();
  values.forEach((v, i) => {
    const x = values.length === 1 ? w / 2 : (i / (values.length - 1)) * (w - 8) + 4;
    const y = h - padY - ((v - minV) / span) * (h - padY * 2);
    if (i === 0) sctx.moveTo(x, y);
    else sctx.lineTo(x, y);
  });
  sctx.stroke();

  // Fill subtly under curve
  sctx.lineTo(w - 4, h - padY);
  sctx.lineTo(4, h - padY);
  sctx.closePath();
  sctx.fillStyle = color.replace("1)", "0.14)");
  sctx.fill();
}

// --- UI Sync ---
function syncPlaybackUi() {
  const count = state.checkpoints.length;
  const hasData = count > 0;
  genSlider.disabled = !hasData;
  frameSlider.disabled = !hasData;
  playBtn.disabled = !hasData;
  prevFrameBtn.disabled = !hasData;
  nextFrameBtn.disabled = !hasData;

  if (!hasData) {
    genVal.textContent = "0 / 0";
    frameVal.textContent = "0 / 0";
    rolloutBadge.textContent = "No data";
    rolloutBadge.className = "badge badge-muted";
    return;
  }

  state.genIdx = Math.min(state.genIdx, count - 1);
  genSlider.max = String(count - 1);
  genSlider.value = String(state.genIdx);
  genVal.textContent = `${state.genIdx + 1} / ${count}`;

  const cp = state.checkpoints[state.genIdx];
  const len = cp.rollout_len;
  state.frameIdx = Math.min(state.frameIdx, Math.max(0, len - 1));
  frameSlider.max = String(Math.max(0, len - 1));
  frameSlider.value = String(state.frameIdx);
  frameVal.textContent = `${state.frameIdx + 1} / ${len}`;

  const finished = len > 0 && cp.rollout_finished;
  if (finished) {
    rolloutBadge.textContent = `✓ Finished (${len} steps)`;
    rolloutBadge.className = "badge badge-ok";
  } else {
    rolloutBadge.textContent = `✗ Timed out (${len} steps)`;
    rolloutBadge.className = "badge badge-warn";
  }
  playBtn.textContent = state.playing ? "⏸ Pause" : "▶ Play";
}

function syncModeUi() {
  const isAi = state.mode === "ai";
  const isDemo = state.mode === "demo";
  playerCard.classList.toggle("hidden", isAi);
  demoControls.classList.toggle("hidden", !isDemo);
  playbackCard.classList.toggle("hidden", !isAi);
  touchDpad.classList.toggle("hidden", isAi);
  syncPlaybackUi();
  render();
}

function resetMetricsUi() {
  state.checkpoints = [];
  state.heatmap = null;
  state.genIdx = 0;
  state.frameIdx = 0;
  state.playing = false;
  progressFill.style.width = "0%";
  metricEpisodes.textContent = "0";
  metricEpsSec.textContent = "—";
  metricFinish.textContent = "—";
  metricSteps.textContent = "—";
  drawSparkline(sparkFinish, [], "rgba(52, 211, 153, 1)");
  drawSparkline(sparkSteps, [], "rgba(56, 189, 248, 1)");
  syncPlaybackUi();
  render();
}

// --- Simulation Tick ---
function readBufferedAction() {
  let x = "NONE";
  let y = "NONE";
  if (state.heldKeys.has("ArrowRight") || state.heldKeys.has("KeyD")) x = "ACC";
  else if (state.heldKeys.has("ArrowLeft") || state.heldKeys.has("KeyA")) x = "DEC";
  if (state.heldKeys.has("ArrowUp") || state.heldKeys.has("KeyW")) y = "ACC";
  else if (state.heldKeys.has("ArrowDown") || state.heldKeys.has("KeyS")) y = "DEC";
  return { x, y };
}

function tick(now) {
  if (state.mode === "ai") {
    if (state.playing && state.checkpoints.length > 0) {
      const len = state.checkpoints[state.genIdx].rollout_len;
      if (len > 0) {
        state.frameIdx += 1;
        if (state.frameIdx >= len) {
          state.frameIdx = 0;
        }
        syncPlaybackUi();
        render();
      }
    }
    return;
  }

  if (!env || !state.car) return;
  if (now < state.timeoutUntil) return;
  if (!state.playerActive) return;

  const action = state.bufferedAction;
  const step = env.step(state.car, action);
  state.car = step.post_state;
  state.playerTrail.push(step);
  if (state.playerTrail.length > 80) state.playerTrail.shift();
  state.bufferedAction = readBufferedAction();

  if (state.mode === "demo") {
    state.currDemo.push({ step_result: step, action_prob: 1.0 });
    demoStepsEl.textContent = String(state.currDemo.length);
  }

  const crashed =
    !step.done &&
    Math.abs(step.pre_state.vel[0]) + Math.abs(step.pre_state.vel[1]) > 0 &&
    Math.abs(step.post_state.vel[0]) + Math.abs(step.post_state.vel[1]) === 0;

  if (step.done) {
    if (state.mode === "demo" && state.currDemo.length > 0) {
      state.allDemos.push({ res: state.currDemo });
      state.currDemo = [];
      demoStepsEl.textContent = "0";
      demoCountEl.textContent = String(state.allDemos.length);
      submitDemoBtn.disabled = false;
    }
    state.car = env.reset();
    state.playerTrail = [];
    state.playerActive = false;
    state.timeoutUntil = now + 450;
  } else if (crashed) {
    state.playerActive = false;
    state.timeoutUntil = now + 450;
  }

  render();
}

let lastTick = performance.now();
function loop(now) {
  const interval = 1000 / state.tps;
  if (now - lastTick >= interval) {
    lastTick = now;
    tick(now);
  }
  requestAnimationFrame(loop);
}

// --- Map & Worker Setup ---
function loadMap(mapName) {
  if (env) env.free();
  env = new EnvHandle(mapName);
  mapData = env.map_snapshot();
  state.car = env.reset();
  state.playerTrail = [];
  state.playerActive = false;
  state.currDemo = [];
  state.allDemos = [];
  demoStepsEl.textContent = "0";
  demoCountEl.textContent = "0";
  submitDemoBtn.disabled = true;
  resetMetricsUi();
  worker.postMessage({ type: "init", map: mapName });
  syncBudgetConstraints();
  resizeCanvas();
}

function setupWorker() {
  worker = new Worker("web/worker.js", { type: "module" });
  worker.onmessage = (e) => {
    const msg = e.data;
    if (msg.type === "progress") {
      const cp = msg.checkpoint;
      if (cp.heatmap) {
        state.heatmap = cp.heatmap;
      } else {
        cp.heatmap = state.heatmap;
      }
      state.checkpoints.push(cp);
      decimateCheckpointsIfNeeded();
      syncBudgetConstraints();
      // Follow latest generation automatically while training
      if (state.isTraining) {
        state.genIdx = state.checkpoints.length - 1;
        state.frameIdx = Math.max(0, cp.rollout_len - 1);
      }

      const pct = Math.min(100, (cp.batch_done / Math.max(1, cp.batch_total)) * 100);
      progressFill.style.width = `${pct.toFixed(1)}%`;
      metricEpisodes.textContent = cp.iterations.toLocaleString();
      const sps = msg.stepsPerSec || 0;
      const spsText =
        sps >= 1e6
          ? `${(sps / 1e6).toFixed(2)}M /s`
          : sps >= 1e3
          ? `${(sps / 1e3).toFixed(1)}k /s`
          : `${Math.round(sps)} /s`;
      metricEpsSec.textContent = spsText;
      metricFinish.textContent = `${Math.round(cp.finish_rate * 100)}%`;
      metricSteps.textContent = cp.mean_steps.toFixed(1);

      drawSparkline(
        sparkFinish,
        state.checkpoints.map((c) => c.finish_rate * 100),
        "rgba(52, 211, 153, 1)",
        0,
        100
      );
      drawSparkline(
        sparkSteps,
        state.checkpoints.map((c) => c.mean_steps),
        "rgba(56, 189, 248, 1)"
      );
      syncPlaybackUi();
      render();
    } else if (msg.type === "finished") {
      state.isTraining = false;
      trainBtn.disabled = false;
      mapSelect.disabled = false;
      optimizerSelect.disabled = false;
      trainStatus.textContent = "Done";
      trainStatus.className = "badge badge-ok";
      progressFill.style.width = "100%";
      if (state.mode !== "ai" && state.checkpoints.length > 0) {
        state.mode = "ai";
        modeSelect.value = "ai";
        state.playing = true;
        state.frameIdx = 0;
        syncModeUi();
      }
    } else if (msg.type === "seeded") {
      state.heatmap = msg.heatmap;
      trainStatus.textContent = "Seeded";
      trainStatus.className = "badge badge-ok";
      render();
    } else if (msg.type === "reset") {
      resetMetricsUi();
      trainStatus.textContent = "Idle";
      trainStatus.className = "badge badge-muted";
    } else if (msg.type === "error") {
      console.error("Worker error:", msg.message);
      state.isTraining = false;
      trainBtn.disabled = false;
      mapSelect.disabled = false;
      optimizerSelect.disabled = false;
      trainStatus.textContent = "Error";
      trainStatus.className = "badge badge-warn";
    }
  };
}

// --- Event Listeners ---
mapSelect.addEventListener("change", () => loadMap(mapSelect.value));
modeSelect.addEventListener("change", () => {
  state.mode = modeSelect.value;
  syncModeUi();
});
speedSlider.addEventListener("input", () => {
  state.tps = parseInt(speedSlider.value, 10);
  speedVal.textContent = `${state.tps} tps`;
});
heatmapToggle.addEventListener("change", () => {
  state.showHeatmap = heatmapToggle.checked;
  render();
});

gammaSlider.addEventListener("input", () => {
  gammaVal.textContent = parseFloat(gammaSlider.value).toFixed(2);
});
epsSlider.addEventListener("input", () => {
  epsVal.textContent = parseFloat(epsSlider.value).toFixed(2);
});
episodesSlider.addEventListener("input", () => {
  episodesVal.textContent = episodesFromSlider().toLocaleString();
  syncBudgetConstraints();
});
rolloutLenSlider.addEventListener("input", () => {
  rolloutLenVal.textContent = rolloutLenSlider.value;
});
evalEverySlider.addEventListener("input", () => {
  evalEveryVal.textContent = parseInt(evalEverySlider.value, 10).toLocaleString();
  syncBudgetConstraints();
});
budgetLockBtn.addEventListener("click", () => {
  if (!state.budgetUnlocked) {
    const ok = window.confirm(
      "THIS MIGHT CRASH THE BROWSER TAB ON LOW RAM DEVICES.\n\nUnlock full checkpoint history limits?"
    );
    if (!ok) return;
    state.budgetUnlocked = true;
  } else {
    state.budgetUnlocked = false;
    decimateCheckpointsIfNeeded();
    syncPlaybackUi();
  }
  syncBudgetConstraints();
});

genSlider.addEventListener("input", () => {
  state.genIdx = parseInt(genSlider.value, 10);
  state.frameIdx = 0;
  syncPlaybackUi();
  render();
});
frameSlider.addEventListener("input", () => {
  state.frameIdx = parseInt(frameSlider.value, 10);
  syncPlaybackUi();
  render();
});
playBtn.addEventListener("click", () => {
  state.playing = !state.playing;
  syncPlaybackUi();
});
prevFrameBtn.addEventListener("click", () => {
  state.playing = false;
  state.frameIdx = Math.max(0, state.frameIdx - 1);
  syncPlaybackUi();
  render();
});
nextFrameBtn.addEventListener("click", () => {
  if (state.checkpoints.length === 0) return;
  state.playing = false;
  const maxF = Math.max(0, state.checkpoints[state.genIdx].rollout_len - 1);
  state.frameIdx = Math.min(maxF, state.frameIdx + 1);
  syncPlaybackUi();
  render();
});

trainBtn.addEventListener("click", () => {
  if (state.isTraining) return;
  state.isTraining = true;
  trainBtn.disabled = true;
  mapSelect.disabled = true;
  optimizerSelect.disabled = true;
  trainStatus.textContent = "Training…";
  trainStatus.className = "badge badge-running";
  progressFill.style.width = "0%";

  worker.postMessage({
    type: "train",
    config: {
      optimizer: optimizerSelect.value,
      gamma: parseFloat(gammaSlider.value),
      soft_eps: parseFloat(epsSlider.value),
      episodes: episodesFromSlider(),
      rollout_length: parseInt(rolloutLenSlider.value, 10),
      episodes_per_eval: parseInt(evalEverySlider.value, 10),
      eval_count: 10,
    },
  });
});

resetBtn.addEventListener("click", () => {
  if (state.isTraining) return;
  worker.postMessage({ type: "reset" });
});

submitDemoBtn.addEventListener("click", () => {
  if (state.allDemos.length === 0 || state.isTraining) return;
  worker.postMessage({ type: "seed", rollouts: state.allDemos });
  state.allDemos = [];
  demoCountEl.textContent = "0";
  submitDemoBtn.disabled = true;
});

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (state.mode === "ai") {
    if (e.code === "Space") {
      e.preventDefault();
      if (state.checkpoints.length > 0) {
        state.playing = !state.playing;
        syncPlaybackUi();
      }
    } else if (e.code === "ArrowLeft") {
      prevFrameBtn.click();
    } else if (e.code === "ArrowRight") {
      nextFrameBtn.click();
    }
    return;
  }

  if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "KeyW", "KeyA", "KeyS", "KeyD"].includes(e.code)) {
    e.preventDefault();
    state.heldKeys.add(e.code);
    state.bufferedAction = readBufferedAction();
    if (performance.now() >= state.timeoutUntil) {
      state.playerActive = true;
    }
    render();
  }
});

window.addEventListener("keyup", (e) => {
  state.heldKeys.delete(e.code);
});

// Touch / pointer driving controls (both sidebar WASD buttons and mobile overlay D-pad)
function pressControl(code) {
  if (state.mode === "ai") return;
  state.heldKeys.add(code);
  state.bufferedAction = readBufferedAction();
  if (performance.now() >= state.timeoutUntil) {
    state.playerActive = true;
  }
  render();
}

function releaseControl(code) {
  state.heldKeys.delete(code);
}

touchControlButtons.forEach((btn) => {
  const code = btn.dataset.code;
  btn.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    btn.setPointerCapture?.(e.pointerId);
    pressControl(code);
  });
  btn.addEventListener("pointerup", () => releaseControl(code));
  btn.addEventListener("pointercancel", () => releaseControl(code));
  btn.addEventListener("lostpointercapture", () => releaseControl(code));
});

window.addEventListener("resize", resizeCanvas);

// --- Boot ---
async function main() {
  await init();
  setupWorker();
  loadMap(mapSelect.value);
  syncModeUi();
  requestAnimationFrame(loop);
}

main();
