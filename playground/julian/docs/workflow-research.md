# Workflow research: tools, similar projects and today's cycle

Background for the proposal in [workflow-design.md](workflow-design.md). Written 2026-12-25; it describes the
repo before any change, so names like `sessions` and "mix" here predate the proposal.

How sure we are: **[checked]** means tested or read in the installed LeRobot 0.7.0 code, or seen in our
Hub org. **[docs]** means read in the official documentation. **[claimed]** means the project says so and
we didn't check. **[unverified]** means we don't know yet.

---

## 1. Research: what exists

### 1.1 LeRobot's own tools

| Tool | What it solves for us | Would replace | Cost to adopt |
|---|---|---|---|
| [Online dataset visualizer](https://huggingface.co/docs/lerobot/main/using_dataset_tools) | Watch any episode in the browser, share a link to one episode, filter to find problem episodes. Private datasets work after signing in. [docs] | Most of the planned `review.py` | None |
| `lerobot-dataset-viz` | The same on your machine, before pushing | – | None, already used |
| `lerobot-edit-dataset`, merge | Joins sessions into one training set | The planned merge script (mostly) | None |
| `lerobot-edit-dataset`, delete | Removes episodes, sometimes re-encoding video | – | Not needed, see next row |
| `--dataset.exclude_episodes` | Skips bad episodes at training time, dataset untouched [checked] | – | None: one line in a run file |
| `--dataset.revision` | Trains on one exact version of a dataset [checked] | – | None: one line in a run file |
| [`lerobot-rollout`](https://huggingface.co/docs/lerobot/main/inference) `episodic` | Runs a policy for N trials and records each one as an episode | Repeated `run_policy.py` calls, one per trial | Small: our script uses the non-recording `base` strategy |
| `lerobot-rollout` `dagger` | You take over when the policy is about to fail, and the correction is saved as training data | Recording failure cases by hand | Medium: needs a teleop LeRobot knows; not tried with our VR |

**What we verified about merging.** We merged `lego_box_julian_desk_01` (24 episodes) and `_02` (10)
in a temporary folder:

- It took 1.5 s, so merging on demand is practical.
- The result has **no field saying which dataset an episode came from**. That has to be written down
  somewhere else, or it's lost.
- Merging `_02` with `lego_box_20261211_120906` **fails**: that dataset calls its cameras `claw` and
  `top_view`, not `wrist` and `top`. `lerobot-edit-dataset` has no rename operation.
- LeRobot's merge checks frame rate, robot type and feature names. It doesn't check what the numbers
  mean (units, calibration), so our fixed settings in `common.py` still matter.

**Other limits, all [checked]:**

- `lerobot-train` takes **one** dataset. The code for a list of datasets exists but is switched off, so
  a mix has to be merged first.
- LeRobot has no place for "episode 7 is bad" or for a trial's score.
- Datasets recorded by `lerobot-rollout` must have a name starting with `rollout_`.
- Every push rewrites the dataset card, but `push_to_hub` accepts a description and tags, so a card can
  be generated from a file we keep.

### 1.2 Hugging Face Hub

| Feature | What it solves for us | Limits |
|---|---|---|
| [Model card metadata](https://huggingface.co/docs/hub/model-cards) | The model page links to its dataset and base model. **LeRobot already fills this in**; both our models have it [checked] | It names the dataset, not its version or excluded episodes. For a merged dataset, it links only the merge |
| Commits | Every push has a permanent id, which can be used as `dataset.revision` | You have to write the id down |
| Tags | – | LeRobot's `v3.0` tag means "format version 3.0", **not** "version of our data", and it moves on each push |
| [Collections](https://huggingface.co/docs/hub/collections) | One page grouping all Lego box datasets and models, with a note on each | Plain-text notes, edited by hand. Good as a shop window, not as a source of truth |
| [Evaluation results](https://huggingface.co/docs/hub/eval-results) | Scores on the model page | Work in progress, and made for public benchmarks. Doesn't fit us |

**A trap with the tag:** LeRobot loads the version the `v3.0` tag points to, not the latest one. In
`lego_box_20261211_120906` the two already differ, so the files shown on the Hub may not be the
ones LeRobot loads. [checked]

### 1.3 Experiment and lineage tracking

"Lineage" means being able to answer "which data made this model?"

| Tool | Solves for us | Cost and fit |
|---|---|---|
| **Trackio** (today) | Training curves. Also has [artifacts with lineage](https://huggingface.co/docs/trackio/artifacts) | Built into LeRobot 0.7. A shared live dashboard needs a Gradio Space, and [creating one needs a paid plan](https://huggingface.co/docs/hub/spaces-overview) (PRO for a person, Team for an org). Free static dashboards are public and not live |
| **W&B** | Live shared curves, run comparison, artifacts and lineage | [Free plan](https://wandb.ai/site/pricing/): up to 5 seats, 5 GB/month. The page lists "unlimited teams" only under Pro (from $60/month), so whether we three can share one project for free is [unverified]. LeRobot 0.7 removed its W&B support, so we'd write a wrapper |
| **[MLflow](https://mlflow.org/docs/latest/ml/dataset/)** | Curves, and which dataset each run used | Someone has to host a server, or everyone's runs stay local. Too much for us |
| **[ClearML](https://clear.ml/pricing)** | Curves, dataset versions, job launching | Free tier with 100 GB. Overlaps with both the Hub and our Modal launcher, so two systems to keep in sync |
| **[DVC](https://dvc.org/doc/start)** | Versions big files alongside git | The Hub already versions our datasets. It would add a second way to do the same thing |

A tracker is good at training curves. It doesn't remove the need to decide which episodes are bad or
to score trials on the arm. So **choosing a tracker is a separate decision** from where our records live.

LeRobot 0.7.1 (10 December) [turns Trackio on by default](https://github.com/huggingface/lerobot/releases/tag/v0.7.1)
and syncs to a private Space in the user's account. We're on 0.7.0. How that behaves on a free account
is [unverified].

### 1.4 What similar projects do

| Project | How they organize it | What to copy |
|---|---|---|
| [ECE371 student team](https://github.com/vale817/ECE371-final-lerobot-so101): 4 people, SO-101, ACT and SmolVLA | Merged datasets with the episode count in the name; a results table with 15 trials per setting and error ranges | Closest to us. Always show trials and error range, not only a percentage |
| [atomictan](https://github.com/atomictan/lerobot-so101): one person, SO-101, ACT | Repeated "evaluate → diagnose → collect → retrain", **changing only the data**. 40% → 96.7% with 50 → 118 episodes [claimed] | One table with a row per model: episodes, score, protocol |
| [Shradhapujari](https://github.com/Shradhapujari/so101-imitation-learning): one person, SO-101 | `trials.csv` with one row per trial, `recording_log.csv` with one row per demo, a written scoring protocol. Results are still blank | The file layout, not the results |
| [RoboTAI](https://github.com/Robotawi/RoboTAI_AMD_Robotics_Hackathon_2025): hackathon team of 2 | One folder per mission, with links to datasets and models | Fine for a weekend, but no evaluation records |
| [SmolVLA's community dataset](https://huggingface.co/datasets/HuggingFaceVLA/community_dataset_v1): 55 contributors | Kept each contributor's datasets separate, then selected with filters and fixed task texts by hand | Keep the originals and choose from them |
| [LeRobot's dataset advice](https://huggingface.co/blog/lerobot-datasets) | Lists inconsistent camera names and task texts as main problems | Our fixed settings are the right idea |

These are the projects a search turned up, not a survey.

### 1.5 What the labs do, scaled down

- **[OpenVLA](https://github.com/openvla/openvla/blob/main/prismatic/vla/datasets/rlds/oxe/mixtures.py)
  (trained on Open X-Embodiment data)** keeps **named training mixes in one code file**: a name, a list
  of datasets, a weight for each. Notes sit beside the entries, such as "raw data is broken!".
  For us: a mix is a small file in git. We don't need weights yet, and LeRobot has no option for them that we found.
- **[Open X-Embodiment](https://github.com/google-deepmind/open_x_embodiment)** lists its datasets and
  their metadata in one shared spreadsheet. A plain table was enough even at that size.
- **[openpi](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py)**
  has **one named config per training run**, all in one place, saying which data, base model and
  settings to use. Our run files already do this; they're just spread over personal folders.
- **[Robot Learning as an Empirical Science](https://arxiv.org/html/2409.09491v1)** (evaluation advice):
  - write down what counts as success before testing;
  - score intermediate steps, as PLAN.md step 5 already does;
  - use the same starting positions for every model;
  - compare two models in the same session, alternating between them, ideally without the scorer
    knowing which is running;
  - describe the failures, not only the score.

### 1.6 Automatic episode scoring

[score_lerobot_episodes](https://github.com/RoboticsData/score_lerobot_episodes) and
[demoqc](https://github.com/alej96/quality-scoring-robot-learning) rate episodes on blur, jerky motion,
length and so on. We tried neither. With 24 episodes per session, watching them is quick and teaches
more. Worth another look at a few hundred episodes.

---

## 2. The cycle: today and as it should be

| Step | Who | Today: output and where it lives | What's missing |
|---|---|---|---|
| **1. Set up, calibrate** | Each person | `setups/<setup>/` in git | Alejandro's calibration is only on his Mac; no setup for Jon in this checkout |
| **2. Record** | Each person | One dataset per session, on their machine | A place for session notes ("new lamp", "box moved") |
| **3. Review** | Whoever recorded | Nothing is saved | Which episodes are bad, and why |
| **4. Push** | Whoever recorded | Hub, `lego_box_<setup>_<session>` | Card has no notes. Alejandro's setup file points to his personal account, not the org |
| **5. Choose the mix** | Whoever trains | One dataset name in the run file | A way to say "these sessions, minus these episodes", and the merge itself |
| **6. Train** | Whoever trains | Run file in a personal folder; model on the Hub with a copy of it | Dataset version: `revision` is empty in both our models |
| **7. Track** | Automatic | One public Trackio page per person | Comparing runs between people |
| **8. Evaluate** | Whoever has an arm | Nothing is saved | Scores, conditions, videos |
| **9. Decide what's next** | Team | Conversation | One table: model, data, score |

```
 setup ─► record ─► REVIEW ─► push ─► CHOOSE MIX ─► train ─► track
            ▲                                                  │
            └──── decide what's next ◄──── EVALUATE ◄──────────┘

 CAPITALS = steps whose result isn't written down anywhere today
```

Two of the gaps can be closed **today without new code**: run files pass `[train]` settings straight to
LeRobot, so these lines should work (from reading the code, not from a training run):

```toml
[train]
dataset.repo_id = "lazy-learners-lair/lego_box_julian_desk_01"
dataset.revision = "<full commit id from the Hub>"   # exactly which data
dataset.exclude_episodes = [3, 11]                   # skip bad ones
```

The numbers in `exclude_episodes` belong to that dataset. After a merge the episodes are renumbered,
so a mix has to translate them.

### 2.1 Settings and run files: where they live today

From reading every config file and the scripts that load them. Each piece made sense when it was added,
but each one followed a different rule:

| What | Where | Organized by | How you point a script at it |
|---|---|---|---|
| Arm, cameras, teleop | `setups/<setup>/setup.toml` | arm | `--setup julian_desk` (a name) |
| VR teleop | `setups/<setup>/vr-teleop.toml` | arm | `--config <path>`, or through `setup.toml` when recording |
| Task text, fps, camera names, rest pose | `shared/lego_box/common.py` | use case | Not selectable: it's code |
| Training run | `playground/<you>/train_runs/<name>.toml` | person | `--run <path>` |
| Session notes, bad episodes (planned in `PLAN.md`) | `playground/<you>/lego_box_datasets.toml` | person | – |
| Evaluation trial (`--duration`, `--n-action-steps`) | Typed on the command line | nothing | Not saved |

What this causes:

1. **Run files are personal, but their results are shared.** Every model goes to
   `lazy-learners-lair/<run name>`. Two people can pick the same name in their own folders, and the
   launcher doesn't check whether that model already exists.
2. **The robot is described twice for VR.** Port, id and calibration folder are in both `setup.toml` and
   `vr-teleop.toml`. Recording uses the first, plain VR teleop uses the second. `check_setup.py` warns
   if port or id differ, but doesn't compare the calibration folder.
3. **The Hub owner is set in two places.** Datasets go to `[hub] user` in the setup file, models to a
   default in `runfile.py`. That's how Alejandro's setup points to a personal account while models go
   to the org.
4. **Typos are caught in run files but not in setup files.** An unknown `[run]` key is an error. In
   `setup.toml` only unknown camera names are.
