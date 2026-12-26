# shared/

Code that graduated from `playground/` and that more than one of us uses:
helper utilities, robot tools, training launchers. Code only: settings and records have their own
folders at the top level (see the [main README](../README.md#layout)).

- `lib/`: what the commands in [`scripts/`](../scripts/README.md) share: fixed settings, loading setups
  and tasks, the recorders
- [`cloud_train/`](cloud_train/README.md): train on a cloud GPU
- [`vr_teleop/`](vr_teleop/README.md): drive the arm with a Meta Quest

Changes here go through a PR so nobody's experiment breaks by surprise.
