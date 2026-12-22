# Lego box: learned pick-and-place on the SO-101

**Status: plan, nothing built yet.** Feedback welcome on the draft PR, especially on the
[settings everyone must share](#settings-everyone-must-share).

## Goal

Train a policy that runs locally and makes an SO-101 **pick a Lego block and drop it in a small
box**:

- at least **50 % success** over different Lego positions (different box positions are a bonus);
- the **same policy running on a second arm** with a slightly different setup: same robot, wrist
  and overhead cameras, but a different table and overhead camera position.

The tooling lives here in `shared/lego_box/`, so anyone can record and train with only a personal
config file.

## Approach in one paragraph

Record teleoperated demonstrations, either with the Meta Quest ([`shared/vr_teleop`](../vr_teleop/))
or with a leader arm. Fine-tune **SmolVLA** from `lerobot/smolvla_base` on a cloud GPU (Hyperstack),
and train **ACT** on the same data as a cheap baseline. Run the checkpoints locally on the arm.
SmolVLA is the main bet because it was pretrained on many community SO-100/101 setups, which
should help when moving to a different table and camera. ACT trains quickly and tells us whether a
problem comes from the data or from the model.

## Settings everyone must share

LeRobot's dataset `merge` checks that datasets have the same structure, but **not what the numbers
mean**. If these differ, datasets merge without any error and the model learns nonsense. So they
are fixed in the shared code, not in personal configs:

| Setting | Value | Why |
|---|---|---|
| Joint units | `use_degrees=True` | The default for the SO-101 follower and leader in LeRobot 0.7, and hard-coded in the VR recorder. Older LeRobot versions or `--robot.use_degrees=false` record in a −100…100 range instead, which merges without error but means something else. Our wrappers pin it. |
| Camera names | `top`, `wrist` | They become the dataset's feature names. |
| Camera format | 640×480, 30 fps | Same for every camera and every setup. |
| Task text | "Pick up the Lego block and put it in the box" | SmolVLA reads it. |
| Rest pose | Fully folded, wrist up, gripper open (`REST_POSE` in `common.py`) | Agreed by the team. Every episode starts and ends there; the gripper opens and closes only to grasp. Mixed habits would give the policy two answers for the same scene. |

**Calibration** doesn't need a team procedure. When we first move a policy to a second arm, we put
both arms in 2–3 reproducible poses (rest pose, arm straight up, gripper fully open and fully closed)
and compare the joint readings. Under about 3° per joint we ignore it; above that we add a software
offset or recalibrate. The gripper range is the most likely problem. Demos recorded on the second
arm absorb its calibration anyway.

## Datasets: no deleting, only fast merges

- **One dataset per recording session.** A training set is a merge of chosen sessions.
  `lerobot-edit-dataset` merges by stream-copying the video (no re-encoding), so it's fast.
- **Don't delete episodes.** LeRobot packs many episodes into one video file, and
  `delete_episodes` may have to re-encode the whole file, which takes minutes. Instead:
  1. discard bad takes **while recording** (Y in VR, ← on the keyboard), so they are never written;
  2. *mark* any that slip through in a personal registry. Training skips them with
     `--dataset.exclude_episodes`, and the merge script shifts their indices to the merged
     numbering.
- Retrain from `smolvla_base` on the merged dataset rather than chaining fine-tunes (A, then B,
  then C), which tends to forget earlier data.
- Datasets and checkpoints go to **private Hugging Face Hub repos** named
  `<hf_user>/lego_box_<setup>_<session>`, never into git.

## Planned layout

```
shared/lego_box/
  PLAN.md                 # this file
  README.md               # how to start: describe your setup, check, teleop, record
  common.py               # loads the setup file, holds the shared settings above
  check_setup.py          # port, calibration file, cameras open at 640×480/30, units
  teleop.py               # drive the arm without recording (practice): VR or leader
  record.py               # record one session: VR (record_so101.py) or leader (lerobot-record)
  review.py               # grade episodes (so101_dataset_report), mark bad ones in the registry
  push_dataset.py         # merge chosen sessions (excludes remapped), push to the Hub
  cloud_setup.sh          # once per fresh cloud GPU VM
  cloud_train.sh          # lerobot-train SmolVLA or ACT, push the checkpoint to the Hub
  run_policy.py           # pull a checkpoint, run it on the arm, record the evaluation episodes

setups/<setup>/setup.toml                # physical setup: robot, cameras, teleop (see setups/README.md)
playground/<you>/lego_box_datasets.toml  # registry: your sessions + episodes marked bad
```

The **setup file** holds the setup name, robot port / id / calibration dir, teleop type (`vr`
or `leader` + leader port / id), camera device paths (`/dev/v4l/by-id/...`), Hugging Face user and
notes about the environment (lighting, table, camera pose).

## Steps

1. **Setup**: LeRobot 0.7 with the SmolVLA extras; config template + `check_setup.py`. Check early
   that SmolVLA runs fast enough on a local GPU (fall back to asynchronous inference or ACT if not).
2. **Teleop + smoke test**: `teleop.py`, `record.py`, `review.py`. Record about 10 episodes with
   the Lego at one spot and run them through the whole pipeline. The goal is that it works end to
   end, not success.
3. **Cloud training**: `push_dataset.py`, `cloud_setup.sh`, `cloud_train.sh`, `run_policy.py`.
   A training round is then: push, train on the VM, run locally.
4. **Main dataset + baseline**: 8–10 taped Lego spots over the reachable area, box fixed, about
   50–80 episodes (5–10 per spot), one consistent strategy and smooth motions. Train SmolVLA and
   ACT, then evaluate both.
5. **Evaluation protocol** (same for every model and every arm): 20 trials, about 15 on taped
   training spots and about 5 on held-out spots in between, 30 s limit. Score each trial in stages
   (reached / grasped / lifted / in the box). Note: 10/20 = 50 % ± about 22 %, so differences under
   about 20 points are noise.
6. **Improve**: record 10–20 demos that start from the situations where the policy fails; add
   variety sessions (box positions, lighting, distractors, overhead camera nudged between sessions).
7. **Transfer to a second arm**: personal config + `check_setup.py` + calibration comparison.
   Test zero-shot, then add 20–40 episodes recorded on that arm, retrain on the merge and test
   again.

## Done when

- One full loop works for at least two people: teleop, record, review, push, cloud train,
  `run_policy.py`.
- At least 50 % on held-out Lego spots on the first arm, and a measured success rate on the second
  arm with **only a config change, no code change**.

## Open questions for the team

- Is anyone else interested in recording demos (more people and setups = more variety)?
- Any objections to the shared settings above, especially `use_degrees=True`?
- Shared Hugging Face org for the datasets, or personal accounts?
