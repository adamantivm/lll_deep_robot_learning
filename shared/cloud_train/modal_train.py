"""Train a LeRobot policy on Modal from a run file (see DESIGN.md and README.md).

    modal run --detach shared/cloud_train/modal_train.py --run training_runs/<name>.toml
    modal run shared/cloud_train/modal_train.py --run <file> --probe    # ~5 min: speed + cost estimate

The model is pushed to the Hub (<hub_org>/<run name>, with run.toml next to it). Metrics go to
Trackio: a live dashboard while the run is alive (its URL is printed in the logs), then a public
static dashboard per person (DESIGN.md, "Tracking").
"""

from __future__ import annotations

import contextlib
import datetime as dt
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# In the container this file is /root/modal_train.py: only local code may look at the repo.
REPO_ROOT = HERE.parents[1] if modal.is_local() else HERE
CACHE = "/cache"  # Modal Volume: HF cache (datasets, base models) and training outputs
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"  # Modal hosts: driver 580, CUDA 13.0

# Approximate Modal prices in $/h (modal.com/pricing, 2026-12); only used for the --probe estimate.
GPU_PRICE = {
    "T4": 0.59,
    "L4": 0.80,
    "A10G": 1.10,
    "L40S": 1.95,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "H100": 3.95,
}
CPU_CORE_PRICE = 0.047
MEMORY_GB_PRICE = 0.008

# Trackio: history on the Volume (Trackio's default dir there, $HF_HOME/trackio), worked on from
# local disk because SQLite doesn't do well on a network volume.
TRACKIO_HISTORY = f"{CACHE}/hf/trackio"
TRACKIO_LOCAL = "/tmp/trackio"
DASHBOARD_PORT = 7860
LIVE_URL_EVERY_S = 600

PROBE_LOG_LINES = 6  # step_s readings to collect after the first one (warm-up)
PROBE_MAX_S = 15 * 60


def locked_versions(*names: str) -> dict[str, str]:
    """Versions pinned in uv.lock, preferring the CUDA builds (e.g. torch 2.14.1+cu130)."""
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    found: dict[str, str] = {}
    for package in lock["package"]:
        name, version = package["name"], package["version"]
        if name in names and (name not in found or "+cu" in version):
            found[name] = version
    missing = set(names) - set(found)
    if missing:
        raise SystemExit(f"uv.lock has no {sorted(missing)}")
    return found


if modal.is_local():
    sys.path.insert(0, str(HERE))
    from runfile import TRACKIO_PROJECT, Run, RunFileError, load_run

    _v = locked_versions("lerobot", "torch", "torchvision", "torchcodec")
    _torch = [f"{name}=={_v[name]}" for name in ("torch", "torchvision", "torchcodec")]
    _lerobot = f"lerobot[training,smolvla]=={_v['lerobot']}"
else:  # in the container: the image is already built, these are never used
    _torch, _lerobot = ["torch"], "lerobot"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
    .uv_pip_install(*_torch, index_url=TORCH_INDEX)
    .uv_pip_install(_lerobot)
    .env({"HF_HOME": f"{CACHE}/hf", "HF_HUB_DISABLE_TELEMETRY": "1"})
)
cache = modal.Volume.from_name("lerobot-cache", create_if_missing=True)
app = modal.App("lerobot-train", image=image)


@app.function(
    volumes={CACHE: cache}, secrets=[modal.Secret.from_name("huggingface")], timeout=24 * 3600
)
def train(
    name: str,
    args: list[str],
    run_text: str,
    model_repo: str,
    probe: bool,
    trackio_space: str = "",
    trackio_project: str = "lerobot",
) -> dict:
    """Run lerobot-train in the container; returns timing for --probe."""
    if not probe:
        _refuse_existing_model(model_repo)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M%S")
    output_dir = f"{CACHE}/outputs/{name}/{stamp}{'_probe' if probe else ''}"
    command = ["lerobot-train", f"--output_dir={output_dir}", *args]
    print("$ " + " ".join(command), flush=True)

    tracking = bool(trackio_space) and not probe
    # One progress-bar line a minute instead of several a second; LeRobot's step: lines are unchanged.
    env = {**os.environ, "TQDM_MININTERVAL": "60", "TRACKIO_DIR": TRACKIO_LOCAL}
    if tracking and Path(TRACKIO_HISTORY).exists():
        shutil.copytree(TRACKIO_HISTORY, TRACKIO_LOCAL, dirs_exist_ok=True)

    started = time.monotonic()
    first_step_at = None
    step_s: list[float] = []
    with contextlib.ExitStack() as stack:
        live_url = _start_live_dashboard(stack, env, trackio_project) if tracking else None
        url_shown_at = -LIVE_URL_EVERY_S
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                if live_url and time.monotonic() - url_shown_at >= LIVE_URL_EVERY_S:
                    print(f"Live dashboard (public link, while this run is alive): {live_url}")
                    url_shown_at = time.monotonic()
                match = re.search(r"\bstep_s:([0-9.]+)", line)
                if match:
                    first_step_at = first_step_at or time.monotonic()
                    step_s.append(float(match.group(1)))
                if probe and (
                    len(step_s) > PROBE_LOG_LINES or time.monotonic() - started > PROBE_MAX_S
                ):
                    process.terminate()
                    break
            process.wait()
        finally:
            if process.poll() is None:
                process.kill()
            cache.commit()  # keep downloaded datasets/models for the next run
    if tracking:
        _publish_tracking(trackio_space, trackio_project)

    result = {
        "returncode": process.returncode,
        "startup_s": (first_step_at or time.monotonic()) - started,
        "step_s": sum(step_s[1:]) / len(step_s[1:]) if len(step_s) > 1 else None,
    }
    if probe:
        return result
    if process.returncode != 0:
        raise RuntimeError(f"lerobot-train failed with exit code {process.returncode}")

    from huggingface_hub import HfApi

    HfApi().upload_file(
        path_or_fileobj=run_text.encode(),
        path_in_repo="run.toml",
        repo_id=model_repo,
        commit_message="Add the run file",
    )
    print(f"Model: https://huggingface.co/{model_repo}", flush=True)
    return result


def _refuse_existing_model(model_repo: str) -> None:
    """Stop before training if the run name is taken, instead of overwriting that model."""
    from huggingface_hub import HfApi

    # config.json: a finished model. A repo without it is left over from a run that failed.
    if HfApi().file_exists(model_repo, "config.json"):
        raise RuntimeError(
            f"https://huggingface.co/{model_repo} already exists: use another [run] name"
        )


def _start_live_dashboard(stack: contextlib.ExitStack, env: dict, project: str) -> str | None:
    """Serve Trackio's dashboard from the container through a Modal tunnel; returns its URL."""
    try:
        server = subprocess.Popen(
            ["trackio", "show", "--project", project, "--host", "0.0.0.0", "--no-footer"],
            env={**env, "GRADIO_SERVER_PORT": str(DASHBOARD_PORT)},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        stack.callback(server.terminate)
        tunnel = stack.enter_context(modal.forward(DASHBOARD_PORT))
        return tunnel.url
    except Exception as exc:  # noqa: BLE001 - the live view is optional, never fail training
        print(f"note: no live dashboard ({exc!r})", flush=True)
        return None


def _publish_tracking(space_template: str, project: str) -> None:
    """Save the Trackio history to the Volume and publish it as the person's static dashboard."""
    try:
        os.environ["TRACKIO_DIR"] = TRACKIO_LOCAL  # before importing trackio, which reads it once
        import trackio
        from huggingface_hub import HfApi
        from trackio.sqlite_storage import SQLiteStorage

        _drop_empty_config_dicts(SQLiteStorage.get_project_db_path(project))
        shutil.copytree(
            TRACKIO_LOCAL,
            TRACKIO_HISTORY,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("*.lock"),
        )
        cache.commit()
        space_id = space_template.format(user=HfApi().whoami()["name"])
        trackio.sync(project=project, space_id=space_id, sdk="static", force=True)
        print(f"Dashboard: https://huggingface.co/spaces/{space_id}", flush=True)
    except Exception as exc:  # noqa: BLE001 - metrics are optional, never fail the run
        print(f"warning: tracking not published ({exc!r})", flush=True)


def _drop_empty_config_dicts(db_path: Path) -> None:
    """The static export writes run configs to Parquet, which can't store an empty dict, and
    LeRobot's config has some (policy.input_features before the dataset fills it, rename_map).
    Store them as null instead: same information, and the export works."""
    import json
    import sqlite3

    def clean(value):
        if isinstance(value, dict):
            return {key: None if item == {} else clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    with contextlib.closing(sqlite3.connect(db_path)) as con, con:
        for row_id, config in con.execute("SELECT id, config FROM configs").fetchall():
            cleaned = json.dumps(clean(json.loads(config)))
            con.execute("UPDATE configs SET config = ? WHERE id = ?", (cleaned, row_id))


@app.local_entrypoint()
def main(run: str, probe: bool = False) -> None:
    try:
        spec: Run = load_run(run)
    except (OSError, RunFileError) as exc:
        raise SystemExit(str(exc)) from exc
    if spec.gpu not in GPU_PRICE:
        print(f"note: no price for GPU {spec.gpu!r}; the --probe estimate will skip it")

    print(
        f"run {spec.name}: {spec.policy} on {spec.train['dataset.repo_id']}, "
        f"{spec.steps} steps, {spec.gpu} + {spec.cpu} CPUs{' (probe)' if probe else ''}"
    )
    function = train.with_options(
        gpu=spec.gpu,
        cpu=spec.cpu,
        memory=spec.memory_gb * 1024,
        timeout=int(PROBE_MAX_S + 600 if probe else spec.timeout_h * 3600),
    )
    # spawn, not remote: a call made with .remote() is cancelled when this client dies (terminal closed,
    # container stopped), even with --detach. A spawned call belongs to the app and keeps running.
    call = function.spawn(
        spec.name,
        spec.lerobot_args(probe=probe),
        spec.text,
        spec.model_repo,
        probe,
        trackio_space=spec.trackio_space,
        trackio_project=TRACKIO_PROJECT,
    )
    if not probe:
        print(
            "Training runs on Modal now. With --detach it survives closing this terminal; "
            "follow it at https://modal.com/apps"
        )
    result = call.get()

    if not probe:
        print(f"done: https://huggingface.co/{spec.model_repo}")
        return
    if not result["step_s"]:
        raise SystemExit(f"probe: no training steps measured (exit code {result['returncode']})")
    hours = (result["startup_s"] + spec.steps * result["step_s"]) / 3600
    price = (
        GPU_PRICE.get(spec.gpu, 0) + spec.cpu * CPU_CORE_PRICE + spec.memory_gb * MEMORY_GB_PRICE
    )
    print(
        f"probe: {result['step_s']:.3f} s/step, startup {result['startup_s']:.0f} s → "
        f"{spec.steps} steps ≈ {hours:.1f} h ≈ ${hours * price:.2f} (at ~${price:.2f}/h)"
    )
