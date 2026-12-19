# cloud_train

Train any LeRobot policy on a cloud GPU from a run file. Design and reasoning: [DESIGN.md](DESIGN.md).

## One-time setup (Modal)

1. Create a Modal account at https://modal.com (free Starter plan: $30/month of credits).
2. `modal setup` — opens the browser and saves a token in `~/.modal.toml`.
   In the devcontainer that file is lost on rebuild: run `modal setup` again.
3. Store your Hugging Face token as a Modal secret (it needs write access to `lazy-learners-lair`,
   to push models and the Trackio dashboard):

   ```bash
   modal secret create huggingface HF_TOKEN="$(python -c 'from huggingface_hub import get_token; print(get_token())')"
   ```

## Run

1. Write a run file, e.g. `playground/<you>/train_runs/<name>.toml`
   (example: [playground/julian/train_runs/act_lego_box_smoke2.toml](../../playground/julian/train_runs/act_lego_box_smoke2.toml)).
   `[run]` = launcher settings (see `runfile.py`), `[train]` = `lerobot-train` options.
2. Probe first (~5–10 min, a few cents): measures speed and estimates the full run's time and cost.

   ```bash
   modal run shared/cloud_train/modal_train.py --run playground/<you>/train_runs/<name>.toml --probe
   ```

3. Train. `--detach` keeps it running if your laptop disconnects:

   ```bash
   modal run --detach shared/cloud_train/modal_train.py --run playground/<you>/train_runs/<name>.toml
   ```

The model ends up at `lazy-learners-lair/<name>` on the Hub (with `run.toml`), and metrics on the
Trackio dashboard: https://huggingface.co/spaces/lazy-learners-lair/trackio.
Follow or stop runs at https://modal.com/apps (or `modal app list` / `modal app stop <id>`).

The first run builds the image (a few minutes); later runs reuse it until `uv.lock` changes.
Datasets and base models are cached in the Modal Volume `lerobot-cache`.
