# Conventions

- Docstrings and comments are short: one or two lines saying the inputs, outputs and the point. No long explanations.
- No new config fields or CLI flags, except loss weights, which all live in `LossConfig`; hardcode other values as
  named constants (no bare magic numbers).
- Don't run training or the model; check changes statically (`ruff check --select F`, lines ≤ 120, grep for leftovers).
- Minimal diffs, one change per experiment; delete code that is no longer used.
- Reply in Chinese.
