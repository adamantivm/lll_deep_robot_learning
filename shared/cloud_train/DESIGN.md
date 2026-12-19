# Cloud training: design

Status: draft · 2026-12-19

## Goal

Train any LeRobot policy (ACT, SmolVLA, …) for any of our tasks on a rented GPU with one command,
at the lowest cost (roughly $1 per ACT run). Nothing runs or bills when not training.

## What we considered

| Option | Cost | Notes |
|---|---|---|
| **Modal** (serverless functions) | ~$2.50/h A100, ~$1.95/h L40S, per second; **$30/month free credits** per workspace | No machine to manage or forget; image and data cached between runs. |
| **Hyperstack** (VM via API) | ~$1.35/h A100, ~$0.70–1.00/h L40, per minute | Cheapest per hour; we have $30 of credits. Needs VM create/delete, ~5–8 min setup per run. |
| Hugging Face Jobs | $0.80/h L4, $1.80/h L40S, $2.50/h A100, per minute (`hf jobs hardware`) | Built into LeRobot 0.7 (`lerobot-train --job.target=<flavor>`), no launcher code; paid from HF credits, no free tier. |
| RunPod / Vast.ai | cheapest (RTX 4090 ~$0.34–0.69/h) | Marketplace hosts, less reliable. |
| Local GPU (4 GB) | free | ACT only, slow; SmolVLA doesn't fit well. |

Expected cost per run: ACT ≈ $1–2 on Modal (≈ $0.50–1.50 on Hyperstack); SmolVLA ≈ $3–10
depending on steps (20k steps ≈ 3–4 h on an A100). To be measured with a short probe run.

## Decision

Both **Modal** and **Hyperstack** get a launcher; **Modal first**, Hyperstack later.

- Modal: free credits cover our early runs, and there is no VM that can be left running.
  Each person uses their own Modal workspace (own $30/month). Shared state lives on the Hugging
  Face Hub (`lazy-learners-lair`), not on Modal.
- Hyperstack: for bigger runs when credits run out or GPUs are scarce. Same run files, different
  launcher.

## Design

`shared/cloud_train/`, independent of any task:

- **One run file per training run** (TOML, kept in git, e.g. `playground/<you>/train_runs/<name>.toml`):
  `[run]` holds the launcher settings (GPU, CPUs, time limit, output repo); `[train]` is passed
  key by key to `lerobot-train` (`policy.type = "act"` → `--policy.type=act`). New LeRobot
  options need no code changes, and the command line stays short:
  `modal run --detach shared/cloud_train/modal_train.py --run <file> [--probe]`
- **Model** is pushed to `lazy-learners-lair/<run name>` on the Hub, with the run file in it.
- **Tracking:** Trackio, LeRobot 0.7's built-in tracker (it replaced wandb): metrics, config and
  console output, no weights (`trackio.disable_artifact`). **Open:** where the dashboard lives.
  A free HF organization can't host Trackio's (Gradio) dashboard Space (`402 Payment Required`),
  so the first run's metrics were lost; see TODO.
- **`--probe`:** trains ~5 minutes, prints steps/s and the estimated cost of the full run.
- **Modal pieces:** an image with LeRobot and PyTorch at the versions locked in `uv.lock` (same as
  local); a Volume for the HF cache (datasets, base models); a secret for the HF token.
- **Updating:** a change to the lockfile rebuilds the image on the next run; our own code is copied
  in at each run, so editing scripts needs no rebuild. The image can also pin a LeRobot git commit
  when we need a fix that isn't released.

## First results (2026-12-19)

ACT on `lazy-learners-lair/lego_box_julian_desk_smoke2` (9 episodes), Modal L40S + 8 CPUs, batch 8:

- 0.072 s/step (~13.6 steps/s); data loading 0.001 s/step, so 8 CPUs are enough; 3.7 GB of GPU memory.
- Startup ~30 s with the image cached (first image build: a few minutes, once).
- 5k steps: ~7 min ≈ $0.35 → `lazy-learners-lair/act_lego_box_smoke2`. 20k steps ≈ 25 min ≈ $1.05.
- The L40S is oversized for ACT; a cheaper GPU (L4) is worth a probe for longer runs.

## TODO

- [x] Modal launcher + first ACT run (above).
- [ ] Trackio dashboard: per-person private Space, public static Space in the org, or no dashboard.
- [ ] Hyperstack launcher: same run files; VM via API with cloud-init, always deleted at the end
      (plus a self-delete timer and a `--cleanup` command).
