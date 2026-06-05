"""Notebook-style training script — runnable as a plain .py or cell-by-cell.

Uses VS Code / Jupyter "percent format" cell markers (# %%). In Colab, paste
each cell into a separate notebook cell. In VS Code (with Jupyter extension)
or PyCharm, you can "Run Cell" on each # %% block directly.

This is a thin wrapper around finetuning_custom.{parse_args, build_context,
train_phase1, train_phase2} that demonstrates the recommended workflow:
heavy setup once, then cheap re-runnable training cells.

For the all-at-once equivalent, just run:
    python finetuning_custom.py [args]
"""

# %% Cell 1 — imports and version check
from finetuning_custom import (
    __version__,
    parse_args,
    build_context,
    train_phase1,
    train_phase2,
)

print(f"finetuning_custom version: {__version__}")


# %% Cell 2 — configure hyperparameters
# Edit this list as you would the CLI flags. parse_args understands all the
# same flags as `python finetuning_custom.py --help`.
args = parse_args([
    "--output-dir",         "checkpoints_v3",
    # Phase 1: uniform 4-language training
    "--p1-epochs",          "5",
    "--p1-lr",              "2e-5",
    # Phase 2: Tamil-focused continuation
    "--p2-epochs",          "5",
    "--p2-lr",              "5e-6",
    "--p2-tamil-weight",    "1.5",
    "--p2-tamil-loss-scale", "1.0",
    # Regularisation
    "--weight-decay",       "0.05",
    # Stop phase-2 on Tamil val_loss specifically (vs macro / balanced)
    "--p2-stop-metric",     "tamil",
    "--patience",           "3",
    # Optional one-time correctness check on the custom loss path
    "--loss-sanity-check",
])

# Sanity-print the resolved configuration before any heavy work
print("Resolved args:")
for k, v in sorted(vars(args).items()):
    print(f"  {k:<22} {v}")


# %% Cell 3 — heavy setup (~1–2 minutes: load model, build datasets/loaders)
# Run this ONCE per kernel session. Re-running it rebuilds the model from
# scratch (clean state for a new experiment).
ctx = build_context(args)
print("Context built. Keys:", list(ctx.keys()))


# %% Cell 4 — train phase 1 (uniform 4-language training)
# Saves checkpoints to {output_dir}/p1_epoch_{N} and {output_dir}/p1_best.
# Re-running this cell CONTINUES training from the current model state —
# rebuild ctx (Cell 3) for a fresh start.
train_phase1(args, ctx)


# %% Cell 5 — train phase 2 (Tamil-focused fine-tuning)
# Auto-loads {output_dir}/p1_best before starting, then saves the overall
# best checkpoint to {output_dir}/best based on --p2-stop-metric.
# Skip the auto-load if you want phase 2 to continue from the in-memory state:
#   ctx["skip_load_p1_best"] = True
train_phase2(args, ctx)


# %% Cell 6 — finalise
ctx["writer"].close()
print("Done. Best checkpoint →", ctx["output_dir"] / "best")


# %% Cell 7 (optional) — hyperparameter tweaks WITHOUT rebuilding ctx
# Most knobs only affect the training loop and can be changed in-place.
# Then re-run Cell 4 or Cell 5 with the new values.
#
# Example: lower phase-2 LR and try again on the same loaders/model
#
# args.p2_lr = 1e-6
# train_phase2(args, ctx)
#
# EXCEPTIONS — these are baked into ctx at build_context time and require
# rebuilding ctx (Cell 3) to take effect:
#   --output-dir, --p2-tamil-weight, --p2-tamil-loss-scale,
#   --audio-augment-tamil, --max-audio-sec, --batch-size, --num-workers,
#   --no-context, --model, --train, --val, --audio-dir,
#   --lora-r, --lora-alpha, --lora-dropout, --resume, --no-grad-ckpt
