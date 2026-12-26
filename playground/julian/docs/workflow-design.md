# Proposal: how we organize our robot-learning work

**Status, 2026-12-26: steps 1, 2, 4 and 6 of the [migration](#migration-in-small-steps) and the small fixes
are done.** Step 3 needs the arm, and step 5 needs data from a second arm.
Background and sources: [workflow-research.md](workflow-research.md).

## The problem

We can record, train in the cloud and run a policy on an arm. But:

- **Files follow different rules.** Setups are stored by arm, training run files by person, and
  evaluation settings aren't saved at all.
- **We don't write down** which episodes are bad, exactly which data trained a model, or how the model
  scored on the arm.

LeRobot and the Hugging Face Hub already handle viewing, merging and storing data. What we need
to add is mostly record keeping.

## The proposal

**Git holds small text files that people write. The Hub holds the big files: datasets and models.
Each text file names the Hub item it describes.**

```
setups/julian_desk/                                # an arm: ports, cameras, calibration (as today)
tasks/lego_box.toml                                # a task: instruction text, how a trial is scored
recordings/lego_box_julian_desk_01.toml            # a dataset: notes, bad episodes
training_mixes/lego_box_all_arms_v1.toml           # which recordings are trained on together
training_runs/lego_box_smolvla_all_arms_v1.toml    # a training run: data, model, settings
evaluations/lego_box_smolvla_all_arms_v1.toml      # that model's scores on the arm
scripts/                                           # the commands we run
shared/                                            # the code behind them
playground/<you>/                                  # personal tries
```

These folders are shared: anyone can add files. We create each folder when it gets its first file.
A new task, such as stacking blocks, adds a file in `tasks/`, not a new folder tree.

### How it follows the cycle

| Step | You write in git | Goes to the Hub |
|---|---|---|
| Set up and calibrate | `setups/` | – |
| Record, then review | `recordings/`: notes, bad episodes | – |
| Push | `recordings/`: the dataset's version | Dataset |
| Combine recordings | `training_mixes/` | Merged dataset |
| Train | `training_runs/` | Model and training curves |
| Evaluate on the arm | `evaluations/`: a score per trial | – |
| Decide what's next | Compare `training_runs/` with `evaluations/` | – |

### What the new files look like

A sketch with invented values:

```toml
# recordings/lego_box_julian_desk_01.toml
dataset = "lazy-learners-lair/lego_box_julian_desk_01"
revision = "<commit id on the Hub>"
notes = "Daylight, box on the left"
bad_episodes = { 3 = "dropped the block", 11 = "camera blocked" }

# training_mixes/lego_box_all_arms_v1.toml   (order matters: merging renumbers the episodes)
[[recordings]]
name = "lego_box_julian_desk_01"
revision = "<commit id>"
exclude = [3, 11]
# ...one block per recording

# evaluations/lego_box_smolvla_all_arms_v1.toml
[[evaluation]]
setup = "julian_desk"
date = 2027-01-10
trials = ["in_box", "grasped", "reached", "in_box"]
```

Training run files keep today's format.

### Naming

- Recordings: `<task>_<setup>_<session>`, as today.
- Training runs: `<task>_<model>_<data>`, so files sort by task. Existing models keep their names.
- **A file has the same name as its dataset or model on the Hub**, and names are never reused.
- Order is only a convention: scripts read the fields inside a file and never take a name apart.
- Once a mix or run has been used for training, make a `_v2` instead of editing it.

## Options we considered

| Question | Chosen | Not chosen |
|---|---|---|
| Where do records live? | Files in git: reviewable, and scripts can read them | Hub cards: spread out, and rewritten on each push. A tracker: still needs bad episodes and scores typed in |
| How are folders arranged? | By kind, at the top level | Inside each task: too nested. By person: results that belong to the team end up scattered |

## For the team to decide

1. **Does this layout work for you?** In particular, would you fill in a short file after each recording session?
2. **How do we merge recordings?** Suggestion: merge beforehand and push the result. It works with today's
   tools and we can look at it before paying for training. Merging inside the training job avoids
   extra copies on the Hub, but needs new code.
3. **How do we evaluate?** Suggestion: keep the protocol in [the Lego box plan](../../../tasks/lego_box.md)
   (20 trials; reached, grasped, lifted, in box) and type the scores by hand at first.
4. **Which tracker?** Suggestion: stay on Trackio for now. None of the above depends on it.
5. **Alejandro:** can your datasets go to the `lazy-learners-lair` org? Is `lego_box_20261211_120906` worth
   keeping? Its cameras have different names, so it can't be merged as is.
6. **Jon:** can you add your setup? Also, `d6-in-box` on the Hub is empty: did an upload fail?

## Migration, in small steps

Commands change once, in step 6: `shared/lego_box/<name>.py …` becomes
`scripts/<name>.py --task lego_box …` (`check_setup.py` takes no `--task`).

1. ✅ **Move the two run files** to `training_runs/` and update the docs. No code changes: `--run` accepts any path.
2. ✅ **Write `recordings/` files** by hand for the datasets we have. Set `dataset.revision` in new training runs.
3. **Evaluate the current SmolVLA model** and write the first `evaluations/` file.
4. ✅ **Automate the boring parts:** `record.py` creates the recording file; `push_dataset.py` fills in the
   version and writes the notes on the dataset's Hub page.
5. **Make the first mix** once two arms have compatible data.
6. ✅ **Separate Lego from generic code:** add `tasks/lego_box.toml` and move the commands to `scripts/`
   and their helpers to `shared/lib/`. `shared/lego_box/` is gone. Done early, together with the other
   moves, to disrupt everyone only once.

Small fixes along the way, all done:

- Describe the VR robot once; its port, id and calibration are in both `setup.toml` and `vr-teleop.toml`.
- Report misspelled keys in `setup.toml`.
- Stop a training run if a model with that name already exists.
