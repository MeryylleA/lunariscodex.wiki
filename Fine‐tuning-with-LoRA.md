# Tutorial: Efficient Fine-tuning with LoRA in Lunaris Codex

Lunaris Codex has built-in support for **LoRA (Low-Rank Adaptation)**, a parameter-efficient fine-tuning (PEFT) technique. LoRA allows you to adapt a pre-trained model (or train a model from scratch with a LoRA-centric approach) by training only a small number of additional parameters, significantly reducing computational and memory requirements compared to full fine-tuning.

This tutorial assumes you are familiar with the basic data preparation and training pipeline covered in:
*   [[Training Your First Model]]
*   [[Using the Lunaris-Data Dataset]]

We'll focus on how to enable and configure LoRA when using `train.py`.

## What is LoRA?

Instead of fine-tuning all the weights of a large model, LoRA freezes the original pre-trained weights and injects smaller, trainable "rank decomposition matrices" (A and B) into specific layers of the Transformer (typically the linear projection layers in anttention and feed-forward networks). Only these new, much smaller matrices are updated during training.

**Benefits of LoRA:**
*   **Reduced Trainable Parameters:** Significantly fewer parameters to train, leading to faster training iterations and lower memory usage.
*   **Smaller Checkpoints:** Checkpoints can be much smaller if you only save the LoRA adapter weights (though our current `train.py` saves the full model state dictionary, LoRA weights are part of it).
*   **Easier Model Switching:** You can have one base model and multiple small LoRA adapters for different tasks, switching them out as needed.

Lunaris Codex implements LoRA via the `LoRALinear` class, which replaces standard `nn.Linear` layers in the QKV projections, output projections of attention, and the feed-forward networks when LoRA is enabled.

## How to Enable and Configure LoRA in `train.py`

Enabling LoRA in Lunaris Codex is primarily controlled by the `--lora_rank` argument in `train.py`.

1.  **The `--lora_rank <R>` Argument:**
    *   This argument sets the **rank (R)** of the LoRA decomposition matrices (A and B).
    *   A common choice for `R` is a small integer like 4, 8, 16, 32, or 64. A higher rank means more trainable parameters in the LoRA adapter, potentially allowing for more significant adaptation but also increasing memory/compute.
    *   **If `--lora_rank` is set to a positive integer (e.g., `--lora_rank 8`), LoRA will be enabled.** The `LoRALinear` layers will be active, and only the `lora_A` and `lora_B` parameters (and any LayerNorms/biases if they are set to `requires_grad=True`) will be optimized.
    *   **If `--lora_rank` is set to `0` or not provided (as 0 is the default in `train.py`), LoRA is effectively disabled,** and the script will attempt to train all parameters of the model (full fine-tuning or training from scratch).

2.  **Other LoRA-related Parameters (in `model.py -> LunarisCodexConfig`):**
    *   While not directly set via `train.py` arguments in the current version (they are part of `LunarisCodexConfig`), the `LoRALinear` class also has an `alpha` parameter. In many LoRA implementations, `alpha` is a scaling factor, often set to the same value as the rank or to 1. Our `LoRALinear` currently scales the LoRA adaptation by `(self.lora_alpha / self.rank)`. The default `alpha` in `LoRALinear` is 1.0.

## Example: Fine-tuning with LoRA

Let's assume you have already prepared a dataset (e.g., `my_task_data.memmap` with 5000 sequences, created using `prepare_data.py`).

Here's how you might run `train.py` to fine-tune a Lunaris Codex model using LoRA with a rank of 16:

```bash
python train.py \
    --memmap_file_train ./processed_data/my_task_data.memmap \
    --num_sequences_train 5000 \
    # Optional: --memmap_file_val ./processed_data/my_task_val.memmap --num_sequences_val 500 \
    --tokenizer_name_or_path "bigcode/starcoder" \ # Or your chosen tokenizer
    --dataset_max_length 512 \
    --dataset_dtype int32 \
    --model_max_seq_len 512 \
    --vocab_size 49152 \ # Adjust if using a different tokenizer
    \
    # Model Configuration (can be a pre-trained base or from scratch)
    --d_model 768 \
    --n_layers 10 \
    --n_heads 12 \
    \
    # LoRA Specific Configuration
    --lora_rank 16 \ # This enables LoRA with rank 16
    \
    # Training Hyperparameters
    --batch_size 8 \
    --num_epochs 3 \
    --learning_rate 2e-4 \ # Learning rates for LoRA can sometimes be higher than full fine-tuning
    --device cuda \        # LoRA still benefits greatly from GPU
    --checkpoint_dir ./checkpoints_my_task_lora \
    --save_strategy epoch \
    --log_interval 100 \
    --seed 123 \
    --mixed_precision_dtype bf16 # if your GPU supports it
    # --resume_from_checkpoint <path_to_base_model_checkpoint.pt> # If fine-tuning a pre-trained base
```

**Key things to note in this example:**

*   **`--lora_rank 16`**: This is the crucial flag that activates LoRA.
*   **Trainable Parameters:** The `train.py` script will log the total number of model parameters and the much smaller number of trainable LoRA parameters.
*   **Base Model:**
    *   If you **do not** provide `--resume_from_checkpoint`, the script will initialize a new Lunaris Codex model with the specified architecture (`d_model`, `n_layers`, etc.) and then train *only* the LoRA adapters from scratch on your data. The base model weights will remain at their random initialization (unless you have a custom init that loads some base weights).
    *   If you **do** provide `--resume_from_checkpoint <path_to_base_model_checkpoint.pt>`, it will load the weights of a previously trained (full or LoRA) model. Then, with LoRA active, only the LoRA weights will be further trained (or new LoRA weights will be initialized and trained on top of the frozen base model). This is the typical "fine-tuning a pre-trained model with LoRA" scenario.

## Verifying LoRA is Active

When `train.py` starts, look for log messages similar to this:
```
INFO - Setting up for LoRA training (rank=16).
INFO - Total model parameters: X,XXX,XXX. Trainable (LoRA) parameters: Y,YYY (Z.ZZ%)
INFO - Optimizing N parameter tensors.
```
This confirms that only a small fraction of parameters are being trained.

## Advanced: Merging LoRA Weights for Inference

After training with LoRA, for more efficient inference, the LoRA adapter weights (`lora_A` and `lora_B`) can often be merged into the original weights of the linear layers. This results in a model with the same architecture as the original but with modified weights, and no extra computational cost during inference from the LoRA path.

The current `LunarisMind` and `LoRALinear` implementation always compute the LoRA adaptation dynamically. A future enhancement could be to add `merge_lora_weights()` and `unmerge_lora_weights()` methods to `LoRALinear` and a corresponding helper in `LunarisMind`.

## Conclusion

LoRA provides a powerful and efficient way to adapt Lunaris Codex (or other Transformer models) to new tasks or datasets. By simply setting the `--lora_rank` in `train.py`, you can leverage this technique in your experiments.

Happy (efficient) fine-tuning!