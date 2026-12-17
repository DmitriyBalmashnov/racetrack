import init, { TrainerHandle } from "../racetrack-js.js";

let trainer = null;
let ready = false;

async function ensureInit(mapName = "large") {
  if (!ready) {
    await init();
    ready = true;
  }
  if (trainer) {
    trainer.free();
  }
  trainer = new TrainerHandle(mapName);
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    if (msg.type === "init") {
      await ensureInit(msg.map);
      self.postMessage({ type: "ready" });
    } else if (msg.type === "reset") {
      if (trainer) trainer.reset();
      self.postMessage({ type: "reset" });
    } else if (msg.type === "seed") {
      if (!trainer) await ensureInit("large");
      const heatmap = trainer.seed_demonstrations(msg.rollouts);
      const transfer = heatmap && heatmap.bins ? [heatmap.bins.buffer] : [];
      self.postMessage({ type: "seeded", heatmap }, transfer);
    } else if (msg.type === "train") {
      if (!trainer) await ensureInit("large");
      const startedAt = performance.now();
      let windowStart = startedAt;
      let windowSteps = 0;
      let totalSteps = 0;
      let stepsPerSec = 0;

      trainer.train(msg.config, (checkpoint) => {
        const now = performance.now();
        windowSteps += checkpoint.chunk_steps;
        totalSteps += checkpoint.chunk_steps;
        const windowDt = (now - windowStart) / 1000;
        if (windowDt >= 0.2) {
          stepsPerSec = windowSteps / windowDt;
          windowStart = now;
          windowSteps = 0;
        } else {
          const totalDt = Math.max((now - startedAt) / 1000, 1e-4);
          stepsPerSec = totalSteps / totalDt;
        }

        const transfer = [checkpoint.steps.buffer];
        if (checkpoint.heatmap && checkpoint.heatmap.bins) {
          transfer.push(checkpoint.heatmap.bins.buffer);
        }

        self.postMessage(
          {
            type: "progress",
            checkpoint,
            stepsPerSec,
          },
          transfer
        );
      });

      self.postMessage({ type: "finished" });
    }
  } catch (err) {
    self.postMessage({ type: "error", message: String(err) });
  }
};
