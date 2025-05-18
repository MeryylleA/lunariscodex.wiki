# Configuration (`LunarisCodexConfig`)

The `LunarisCodexConfig` class, defined in `model.py`, serves as a centralized place to store all hyperparameters related to the model's architecture, as well as some default parameters for text generation. When you instantiate a `LunarisMind` model, you pass an instance of this config class.

This allows for easy experimentation with different model sizes and features. Most of these parameters can also be set via command-line arguments when using the `train.py` script.

## Core Architectural Parameters

These parameters define the fundamental structure and size of the Transformer model.

*   **`vocab_size: Optional[int]`** (Default: `None`)
    *   **Description:** The size of the vocabulary (i.e., the number of unique tokens the model can understand and generate).
    *   **Usage:** This value **must** be provided when initializing `LunarisCodexConfig` if not loading from a checkpoint that already contains it. It should match the vocabulary size of the tokenizer you are using. The `train.py` script typically infers this from the loaded tokenizer if not explicitly set.
    *   **Example:** For the `bigcode/starcoder` tokenizer, this is around 49,152.

*   **`d_model: int`** (Default: `768`)
    *   **Description:** The dimensionality of the hidden states in the Transformer (also known as the embedding dimension). This affects the "width" of the model.
    *   **Impact:** Larger `d_model` values generally mean a more expressive model but also increase parameter count and memory usage significantly.

*   **`n_layers: int`** (Default: `10`)
    *   **Description:** The number of stacked `TransformerDecoderBlock` layers. This determines the "depth" of the model.
    *   **Impact:** More layers allow the model to learn more complex hierarchical representations but also increase computation and parameters.

*   **`n_heads: int`** (Default: `12`)
    *   **Description:** The number of attention heads in the multi-head self-attention mechanism within each Transformer block.
    *   **Constraint:** `d_model` must be divisible by `n_heads` (i.e., `d_model % n_heads == 0`). The `head_dim` (dimension per head) is calculated as `d_model / n_heads`.
    *   **Impact:** More heads allow the model to attend to different parts of the sequence in parallel from different "perspectives".

*   **`max_seq_len: int`** (Default: `1024`)
    *   **Description:** The maximum sequence length that the model is designed to handle effectively, particularly relevant for the ALiBi positional biasing scheme. ALiBi allows for extrapolation beyond this length to some extent, but this parameter influences the initial setup of ALiBi slopes and how attention biases are computed.
    *   **Note:** This is different from `--dataset_max_length` in `train.py` (which defines the fixed length of sequences in the processed dataset). `model_max_seq_len` should generally be greater than or equal to `dataset_max_length`.

*   **`ff_multiplier: int`** (Default: `3`)
    *   **Description:** A multiplier used to determine the intermediate hidden dimension of the FeedForward Network (FFN) within each Transformer block. The actual intermediate dimension `d_ff` is calculated as `d_model * ff_multiplier`.
    *   **Example:** If `d_model=768` and `ff_multiplier=3`, then `d_ff=2304`. If using SwiGLU, the first linear layer of FFN will project to `2 * d_ff`.

*   **`activation: str`** (Default: `"swiglu"`)
    *   **Description:** The non-linear activation function used in the FeedForward Network.
    *   **Options:**
        *   `"swiglu"`: SwiGLU activation (`F.silu(gate) * up_proj`).
        *   `"gelu"`: GELU activation.
    *   **Note:** SwiGLU is often preferred in modern LLMs for better performance.

## Regularization & Stability Parameters

*   **`dropout: float`** (Default: `0.1`)
    *   **Description:** Dropout probability applied to various outputs within the model (e.g., after attention, after FFN, on embeddings if configured). Helps prevent overfitting.
    *   Set to `0.0` to disable dropout.

*   **`layer_norm_epsilon: float`** (Default: `1e-5`)
    *   **Description:** A small epsilon value added to the denominator in Layer Normalization for numerical stability, preventing division by zero.

## Parameter-Efficient Fine-Tuning (PEFT)

*   **`lora_rank: int`** (Default: `32`)
    *   **Description:** The rank `R` for Low-Rank Adaptation (LoRA) matrices.
    *   If `lora_rank > 0`, LoRA is enabled. `LoRALinear` layers are used, and only the LoRA parameters (and LayerNorms/biases, if not frozen) are typically trained.
    *   If `lora_rank <= 0`, LoRA is disabled, and standard `nn.Linear` layers are used (or the LoRA path in `LoRALinear` is inactive), allowing for full model training/fine-tuning.
    *   The `LoRALinear` class also has an `alpha` parameter (defaulting to 1.0 in `LoRALinear`'s definition), with the LoRA update scaled by `(alpha / rank)`.

## Attention Mechanism Control

*   **`use_flash_attention_if_available: bool`** (Default: `True`)
    *   **Description:** If set to `True` AND the `flash-attn` library is installed AND training/inference is on a CUDA-enabled GPU, the model will attempt to use the highly optimized FlashAttention implementation for its self-attention mechanism.
    *   If `False`, or if `flash-attn` is not available, or if running on CPU, the model gracefully falls back to a PyTorch-native manual attention implementation (which correctly incorporates ALiBi and padding).

## Generation Parameters (Defaults for `model.generate()`)

These parameters are part of the config for convenience, providing default values for the `model.generate()` method. They can be overridden when calling `generate()`.

*   **`temperature: float`** (Default: `0.8`)
    *   Controls randomness in sampling. Higher values (e.g., 1.0) make output more random; lower values (e.g., 0.2) make it more deterministic and focused.
*   **`top_k: int`** (Default: `50`)
    *   In top-k sampling, only the `k` most probable next tokens are considered for generation. Set to `0` to disable.
*   **`top_p: float`** (Default: `0.95`)
    *   In nucleus (top-p) sampling, the model considers the smallest set of tokens whose cumulative probability exceeds `p`. Set to `1.0` to disable.
*   **`repetition_penalty: float`** (Default: `1.1`)
    *   Penalizes tokens that have already appeared in the generated sequence, encouraging diversity. `1.0` means no penalty.

## ALiBi Implementation Detail

*   **`alibi_implementation: str`** (Default: `"original"`)
    *   **Description:** Placeholder for future variations of ALiBi slope calculations. Currently, the "original" refers to the geometric progression used in `_init_alibi_slopes`.
    *   Future options might include a stricter adherence to the original ALiBi paper's power-of-2 head scaling and interpolation.

---

This configuration class provides a flexible way to define and experiment with different variants of the Lunaris Codex architecture. When using `train.py`, most of these settings can be conveniently overridden via command-line arguments.