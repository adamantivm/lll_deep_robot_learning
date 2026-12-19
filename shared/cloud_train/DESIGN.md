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
| Hugging Face Jobs | per minute; GPU prices unconfirmed | Needs a paid HF plan. |
| RunPod / Vast.ai | cheapest (RTX 4090 ~$0.34–0.69/h) | Marketplace hosts, less reliable. |
| Local GPU (4 GB) | free | ACT only, slow; SmolVLA doesn't fit well. |

Expected cost per run: ACT ≈ $1–2 on Modal (≈ $0.50–1.50 on Hyperstack); SmolVLA ≈ $3–10
depending on steps (20k steps ≈ 3–4 h on an A100). To be measured with a short probe run.

## Decision

Both **Modal** and **Hyperstack** get a launcher; **Modal first**, Hyperstack later.

- Modal: free credits cover our early runs, and there is no VM that can be left running.
  Each person uses their own Modal workspace (own $30/month). Shared state lives on the Hugging
  Face Hub (`lazy-learners-lair`) and in Weights & Biases, not on Modal.
- Hyperstack: for bigger runs when credits run out or GPUs are scarce. Same run files, different
  launcher.

## Design

`shared/cloud_train/`, independent of any task:

- **One run file per training run** (TOML, kept in git, e.g. `playground/<you>/runs/<name>.toml`):
  `[run]` holds the launcher settings (GPU, CPUs, time limit, output repo); `[train]` is passed
  key by key to `lerobot-train` (`policy.type = "act"` → `--policy.type=act`). New LeRobot
  options need no code changes, and the command line stays short:
  `modal run --detach shared/cloud_train/modal_train.py --run <file> [--probe]`
- **Model** is pushed to `lazy-learners-lair/<run name>` on the Hub, with the run file in it.
- **Tracking:** Weights & Biases, metrics and config only (`wandb.disable_artifact`, no weights).
  The run file is logged with each run.
- **`--probe`:** trains ~5 minutes, prints steps/s and the estimated cost of the full run.
- **Modal pieces:** an image built from the repo's `pyproject.toml` / `uv.lock` (same versions as
  local); a Volume for the HF cache (datasets, base models); secrets for the HF and W&B tokens.
- **Updating:** a change to the lockfile rebuilds the image on the next run; our own code is copied
  in at each run, so editing scripts needs no rebuild. The image can also pin a LeRobot git commit
  when we need a fix that isn't released.

## TODO

- [ ] Modal launcher + first ACT run on `lazy-learners-lair/lego_box_julian_desk_smoke2`; record the
      real cost here.
- [ ] Hyperstack launcher: same run files; VM via API with cloud-init, always deleted at the end
      (plus a self-delete timer and a `--cleanup` command).
- [ ] W&B: one shared team (entity) or one per person?
