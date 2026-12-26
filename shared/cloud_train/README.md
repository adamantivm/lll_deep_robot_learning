# cloud_train

Train any LeRobot policy on a cloud GPU from a run file. Design and reasoning: [DESIGN.md](DESIGN.md).

## One-time setup (Modal)

1. Create a Modal account at https://modal.com and **add a credit card** in your workspace settings.
   The free Starter plan gives only $1/month of credits until a card is on file, then $30/month.
2. `modal setup` — opens the browser and saves a token in `~/.modal.toml`.
   In the devcontainer it goes to the `lll-modal-config` volume (`MODAL_CONFIG_PATH`), so it
   survives rebuilds; run `modal setup` once per machine.
3. Store your Hugging Face token as a Modal secret (it needs write access to `lazy-learners-lair`,
   to push models and the Trackio dashboard):

   ```bash
   modal secret create huggingface HF_TOKEN="$(python -c 'from huggingface_hub import get_token; print(get_token())')"
   ```

## Run

1. Write a run file, `training_runs/<task>_<model>_<data>.toml`
   (example: [training_runs/act_lego_box_smoke2.toml](../../training_runs/act_lego_box_smoke2.toml)).
   `[run]` = launcher settings (see `runfile.py`), `[train]` = `lerobot-train` options.
   `[train]` needs `dataset.repo_id` and either `policy.type` (train from scratch, e.g. `"act"`) or
   `policy.path` (fine-tune a pretrained model, e.g. `"lerobot/smolvla_base"`).
   Also say exactly which data, copying from the dataset's file in [`recordings/`](../../recordings/):

   ```toml
   dataset.revision = "<revision>"          # this version of the dataset
   dataset.exclude_episodes = [3, 11]       # its bad episodes, if any
   ```

2. Probe first (~5–10 min, a few cents): measures speed and estimates the full run's time and cost.

   ```bash
   modal run shared/cloud_train/modal_train.py --run training_runs/<name>.toml --probe
   ```

3. Train. With `--detach` the run keeps going if you close the terminal or your laptop disconnects
   (without it, closing the terminal stops the run):

   ```bash
   modal run --detach shared/cloud_train/modal_train.py --run training_runs/<name>.toml
   ```

The model ends up at `lazy-learners-lair/<name>` on the Hub (with `run.toml`). Names are never reused:
a run whose model already exists stops before training. Commit the run file, and don't edit it after
training: copy it under a new name.
Follow or stop runs at https://modal.com/apps (or `modal app list` / `modal app stop <app-id>`).

## Metrics (Trackio)

- **Live, while the run is alive:** the logs print
  `Live dashboard (public link, while this run is alive): https://….modal.host` at the start and
  every 10 minutes. Open it if you want; nothing needs to be set up. After disconnecting from a
  detached run, find the link again on the run's page at https://modal.com/apps, or with:

  ```bash
  modal app logs <app-id> --tail 1000 | grep "Live dashboard"
  ```

  (`<app-id>` is the `ap-…` in the "View app at" line, or in `modal app list`.)
- **After the run:** all your runs, on your public static dashboard
  https://huggingface.co/spaces/lazy-learners-lair/trackio-<your HF user>, updated when each run ends.

This is an interim setup with known limitations (one dashboard per person, nothing published for
a run that is stopped or times out, two of your runs at once overwrite each other's history);
see [DESIGN.md](DESIGN.md#tracking-interim). Set `trackio_space = ""` in `[run]` to turn it off.

The first run builds the image (a few minutes); later runs reuse it until `uv.lock` changes.
Datasets and base models are cached in the Modal Volume `lerobot-cache`.
