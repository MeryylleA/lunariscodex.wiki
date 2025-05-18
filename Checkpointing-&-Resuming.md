# Checkpointing and Resuming Training in Lunaris Codex

Training large language models can be a time-consuming process. Lunaris Codex's `train.py` script includes a robust checkpointing system that allows you to:

*   Save the entire training state periodically.
*   Resume training from a previously saved checkpoint, preventing loss of progress.
*   Keep track of the "best" model found so far based on validation loss.

Checkpoints are saved in PyTorch's standard `.pt` file format using `torch.save()`.

## What is Saved in a Checkpoint?

Each checkpoint file (`.pt`) created by `train.py` is a Python dictionary containing the following key information:

*   **`model_state_dict`**: The model's learnable weights and persistent buffers (e.g., from `nn.Embedding`, `nn.Linear`, `nn.LayerNorm`).
    *   If `torch.compile` was used, this typically saves the state of the original, uncompiled model (often accessed via `model._orig_mod.state_dict()`).
*   **`optimizer_state_dict`**: The internal state of the AdamW optimizer (e.g., momentum and variance moving averages for each parameter). This is crucial for resuming training with the optimizer in the same state.
*   **`scheduler_state_dict`**: The state of the learning rate scheduler (e.g., `ReduceLROnPlateau`), if one is used. This allows the scheduler to continue its logic correctly (e.g., step count, last best metric).
*   **`epoch`**: The epoch number that was *just completed* at the time of saving (0-indexed). When resuming, training will typically start from `epoch + 1`.
*   **`step`**: The global training step (batch) count reached at the time of saving.
*   **`loss`**: The loss value associated with this checkpoint.
    *   If saved at the end of an epoch *with validation*, this is the `validation_loss`.
    *   If saved mid-epoch (by steps) *without an intermediate validation step*, this is the `training_loss` of the last step.
    *   This value is used to track the `best_val_loss` for saving the `best_model.pt`.
*   **`config`**: A dictionary representation of the `LunarisCodexConfig` object used to instantiate the model for that training run. This is useful for ensuring consistency when resuming or for inspecting model hyperparameters.
*   **`args`**: A dictionary of all command-line arguments passed to `train.py` for that specific run. Helpful for reproducibility and tracking experiment setups.

## Saving Checkpoints

The frequency and naming of checkpoints are controlled by command-line arguments:

*   **`--checkpoint_dir <PATH>`** (Default: `checkpoints_lunaris`)
    *   Specifies the directory where all checkpoint files will be saved. This directory will be created if it doesn't exist.

*   **`--save_strategy {epoch,steps}`** (Default: `epoch`)
    *   **`epoch`**: A checkpoint is saved at the end of each training epoch.
        *   The filename will be `lunaris_codex_epoch-<E+1>_step-<S>.pt` (e.g., `lunaris_codex_epoch-1_step-1500.pt` after the first epoch, which is epoch 0 internally, completes at global step 1500).
        *   If a validation set is used, a `best_model.pt` file is also saved in the `--checkpoint_dir` whenever the current epoch's validation loss is lower than any previous best.
    *   **`steps`**: A checkpoint is saved every `--save_steps`.
        *   The filename will be `lunaris_codex_epoch-<E+1>_step-<S>.pt`.
        *   If `--validation_interval_steps` is also set to a positive value and a validation set is available, validation will run at these step intervals. If the validation loss improves, `best_model.pt` will be updated.

*   **`--save_steps <INT>`** (Default: `1000`)
    *   Used only if `--save_strategy steps`. Defines the interval (in global training steps) at which to save checkpoints.

**Example: Saving every 500 steps**
```bash
python train.py \
    # ... other arguments ...
    --checkpoint_dir ./my_run_checkpoints \
    --save_strategy steps \
    --save_steps 500
```

## Resuming Training from a Checkpoint

To resume a previous training run or to start fine-tuning from a pre-trained model:

*   **`--resume_from_checkpoint <PATH_TO_PT_FILE>`** (Default: `None`)
    *   Provide the full path to a specific `.pt` checkpoint file you want to load.
    *   The script will load the `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `epoch`, `step`, and `loss` (as `best_val_loss` to continue tracking).
    *   Training will then continue from `loaded_epoch + 1` and `loaded_global_step`.
    *   The model architecture defined by the current command-line arguments (or `LunarisCodexConfig`) should generally be compatible with the one in the checkpoint. The script attempts to load weights flexibly (`strict=False`), but significant architectural mismatches can cause issues.

*   **Automatic Resuming from `best_model.pt`:**
    *   If `--resume_from_checkpoint` is **not** specified, but a file named `best_model.pt` exists in the directory specified by `--checkpoint_dir`, the `train.py` script will **automatically attempt to load this `best_model.pt` checkpoint** and resume from there.
    *   This is convenient for continuing a run that was interrupted or for picking up from the best known state.

**Example: Resuming from a specific checkpoint**
```bash
python train.py \
    # ... other arguments matching the original run (or new ones for fine-tuning) ...
    --checkpoint_dir ./my_run_checkpoints \
    --resume_from_checkpoint ./my_run_checkpoints/lunaris_codex_epoch-2_step-3000.pt \
    --num_epochs 5 # Continue until epoch 5
```
In this example, if `lunaris_codex_epoch-2_step-3000.pt` was saved after completing epoch 1 (which is epoch 0 internally) at step 3000, training would resume starting epoch 2 (internally epoch 1) and global step 3000, and run until epoch 5 is completed.

**Important Considerations for Resuming:**

*   **Configuration Consistency:** When resuming, the `LunarisCodexConfig` from the checkpoint is loaded. If you provide model architecture arguments on the command line that *differ* from the loaded config (e.g., different `d_model`, `n_layers`), this can lead to errors when loading the `model_state_dict` unless the changes are compatible (e.g., only changing `dropout` or `lora_rank` on an existing compatible base). For major architecture changes, it's usually better to treat it as a new training run, possibly using the old weights as a starting point if feasible (which is more advanced).
*   **Optimizer State:** Resuming with the optimizer state helps maintain the learning momentum. If you change optimizers or significantly alter learning rates without a good reason, it might be better to re-initialize the optimizer (though `train.py` currently always tries to load it).
*   **LoRA:** If a checkpoint was saved from a full model, and you resume with `--lora_rank > 0`, new LoRA parameters will be initialized, and the base model weights will be frozen. If a LoRA checkpoint is loaded and you resume with `--lora_rank 0`, the script would attempt to make all parameters trainable again (this interaction needs careful testing for all edge cases). The current `load_checkpoint` logic attempts to handle mismatches in `_orig_mod.` prefixes if loading between compiled/non-compiled states.

Effective use of checkpointing is vital for any serious model training effort, allowing you to save progress, recover from interruptions, and manage long-running experiments.