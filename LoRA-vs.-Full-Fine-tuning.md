# Configuring LoRA vs. Full Model Training in `train.py`

Lunaris Codex, through its `train.py` script, provides the flexibility to perform either **full model training/fine-tuning** (where all model parameters are updated) or **parameter-efficient fine-tuning using LoRA** (Low-Rank Adaptation, where only a small set of adapter parameters are trained).

The choice between these modes is primarily controlled by a single command-line argument: `--lora_rank`.

## Key Argument: `--lora_rank <INTEGER>`

*   **Default Value (in `argparse`):** `0`
*   **Functionality:** This argument determines the rank `R` of the LoRA matrices (`lora_A` and `lora_B`) that are injected into the linear layers specified in the `LoRALinear` class (typically QKV and output projections in attention, and linear layers in FFNs).

### 1. Enabling LoRA Training/Fine-tuning

To enable LoRA, you set the `--lora_rank` to a positive integer.
```bash
python train.py \
    # ... other dataset and model arguments ...
    --lora_rank 16 \ # Example: Enables LoRA with a rank of 16
    # ... other training arguments ...
```
*   **Behavior:**
    *   The `LunarisMind` model will be initialized with `LoRALinear` layers using the specified rank.
    *   The `train.py` script will automatically identify parameters containing `lora_` in their names (i.e., `lora_A` and `lora_B` matrices) and set them as trainable (`requires_grad=True`).
    *   All other base model parameters (e.g., original weights of linear layers, embeddings, LayerNorms) will have `requires_grad=False` and will remain frozen during training.
    *   The optimizer will only update the LoRA adapter weights.
*   **Output Log:** You will see a message like:
    `INFO - Setting up for LoRA training (rank=16).`
    `INFO - Total model parameters: X,XXX,XXX. Trainable (LoRA) parameters: Y,YYY (Z.ZZ%)`
    This confirms that only a small fraction of parameters are being trained.
*   **Use Cases:**
    *   Efficiently fine-tuning a large pre-trained base model on a new task or dataset.
    *   Training a model "from scratch" where the base weights remain largely un-initialized (or at their random initialization) and only the LoRA adapters learn the task. This can be an interesting research direction.

For a detailed guide on LoRA, see the tutorial: [[Fine-tuning with LoRA]].

### 2. Enabling Full Model Training / Full Fine-tuning

To train or fine-tune all eligible parameters of the model (disabling the LoRA mechanism):

*   Set `--lora_rank 0` (or any non-positive value, or simply omit the argument as `0` is its default in `train.py`'s `argparse` setup).

```bash
python train.py \
    # ... other dataset and model arguments ...
    --lora_rank 0 \ # Disables LoRA, enables full parameter training
    # ... other training arguments ...
```
*   **Behavior:**
    *   The `LoRALinear` layers will still be part of the model architecture if `lora_rank` was part of the `LunarisCodexConfig` used to instantiate the model, but their LoRA-specific paths (the `lora_A @ lora_B` part) will either not be created (if rank is 0 during `LoRALinear` init) or will not contribute meaningfully if their `requires_grad` is false and they are zero-initialized.
    *   More importantly, `train.py`'s logic for setting `requires_grad` will ensure that all standard model parameters (embeddings, linear layers, LayerNorms, etc.) are set to `requires_grad=True` (assuming they were not explicitly frozen in the model definition).
    *   The optimizer will update all these trainable parameters.
*   **Output Log:** You will see a message like:
    `INFO - Setting up for full model training (LoRA rank is 0 or not specified).`
    `INFO - Total model parameters: X,XXX,XXX. Trainable parameters: X,XXX,XXX (100.00%)`
    This confirms that all (or most) parameters are being trained.
*   **Use Cases:**
    *   Training a Lunaris Codex model from scratch on a large dataset.
    *   Performing a full fine-tuning of a pre-trained model (if you have the resources and need to update all weights).

## Important Considerations

*   **Resuming from Checkpoints:**
    *   If you load a checkpoint saved from a full model training session and then resume with `--lora_rank > 0`, new LoRA matrices will be initialized and trained on top of the frozen loaded base weights.
    *   If you load a checkpoint saved with LoRA weights and then resume with `--lora_rank 0`, the script will attempt to make all parameters trainable. The LoRA weights from the checkpoint will be loaded, but the optimizer will now update the base weights as well. The effect of the previously trained LoRA weights would be "baked in" at the start of this new full training phase.
*   **Model Configuration (`LunarisCodexConfig`):** The `lora_rank` parameter in `LunarisCodexConfig` (passed during model instantiation) and the `--lora_rank` command-line argument in `train.py` work together. The `train.py` script's argument effectively overrides or determines how the LoRA mechanism is activated for the training session.

By understanding how to use the `--lora_rank` argument, you can easily switch between these two important training paradigms to best suit your specific task, dataset, and available computational resources.