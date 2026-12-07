# GSOD

This is an unsupervised object-centric learning task: slot attention on view 0 decomposes a scene into a
background slot and object slots, each decoded into 3D Gaussians and splatted into every view; trained on
multi-view reconstruction alone (no masks).

Layout: `gsod/structures/` holds the data structures (Gaussians, SceneFrame, ObjectBox, View0) with the
algorithms on them (frames, box coordinates, to world, transmittance); `gsod/model/` holds the model's
algorithms; `gsod/utils/` only generic tools (camera / rotation math, gsplat wrapper, IO, schedules).

## Rules

* Docstrings and comments are short: one or two lines saying the inputs, outputs and the point. No long explanations.
* No new config fields or CLI flags, except loss weights, which all live in `LossConfig`; hardcode other values as
  named constants (no bare magic numbers).
* Don't run training or the model; check changes statically (`ruff check --select F`, lines ≤ 120, grep for leftovers).
* Minimal diffs, one change per experiment; delete code that is no longer used.
