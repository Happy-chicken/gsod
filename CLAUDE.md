# GSOD

This is an unsupervised object-centric learning task: slot attention on view 0 decomposes a scene into a
background slot and object slots, each decoded into 3D Gaussians and splatted into every view; trained on
multi-view reconstruction alone (no masks).

Layout: `gsod/structures/` holds only what crosses package boundaries (Gaussians, Cameras, SceneFrame, ObjectBox)
with the algorithms on them (frames, box coordinates, to world); a module's own outputs live with it (ModelOutput
in `model/gsod.py`, Rendered in `model/renderer.py`), a module's input with its reader (ImageMaps in
`model/decoders/`); `gsod/model/` holds the model's algorithms (the renderer, with no parameters, as plain
functions); `gsod/utils/` only generic tools (rotation math, gsplat wrapper, IO, schedules). The model
builds once what the others read: view 0's ImageMaps (its image and the maps over it) and SceneFrame for the
decoders, the Cameras for the splatter.

## Rules

* Docstrings and comments are short: one or two lines saying the inputs, outputs and the point. No long explanations.
  Say what the code does, not where it comes from: no "as uORF", "uORF's", "like X", "X-style".
* No new config fields or CLI flags, except loss weights, which all live in `LossConfig`; hardcode other values as
  named constants (no bare magic numbers).
* Don't run training or the model; check changes statically (`ruff check --select F`, lines ≤ 120, grep for leftovers).
* Minimal diffs, one change per experiment; delete code that is no longer used.
