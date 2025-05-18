The `LunarisMind` class within `model.py` defines the core decoder-only Transformer architecture of Lunaris Codex. It's designed for flexibility, efficiency, and integration of modern techniques like ALiBi positional biasing, optional FlashAttention, and LoRA for parameter-efficient fine-tuning.

## Overview

Lunaris Codex follows a standard decoder-only Transformer layout, meaning it's optimized for auto-regressive tasks like text and code generation. An input sequence of tokens is processed through several layers to predict the next token in the sequence.

The main components are:
1.  **Configuration (`LunarisCodexConfig`)**: A dataclass-like object holding all hyperparameters.
2.  **Token Embeddings**: Converts input token IDs into dense vector representations.
3.  **Stack of Transformer Decoder Blocks**: The core processing units.
4.  **Final Layer Normalization**: Applied after the last Transformer block.
5.  **Language Modeling Head**: Projects the final hidden states to vocabulary logits.

## 1. Configuration (`LunarisCodexConfig`)

This class centralizes all architectural and some generation-related hyperparameters. Key parameters include:

*   `vocab_size`: The size of the tokenizer's vocabulary.
*   `d_model`: The hidden dimensionality of the model (embedding size, attention output size).
*   `n_layers`: The number of stacked Transformer Decoder blocks.
*   `n_heads`: The number of attention heads in the multi-head self-attention mechanism.
*   `max_seq_len`: The maximum sequence length the model is designed to handle, primarily relevant for ALiBi context window.
*   `dropout`: Dropout probability applied in various parts of the model.
*   `activation`: Activation function for the feed-forward network (e.g., "swiglu", "gelu").
*   `lora_rank`: The rank for LoRA adaptation. If > 0, LoRA is enabled.
*   `use_flash_attention_if_available`: Boolean to control usage of FlashAttention.
*   `layer_norm_epsilon`: Epsilon value for LayerNorm stability.
*   `ff_multiplier`: Multiplier for calculating the intermediate dimension of the FeedForward network (e.g., `d_ff = d_model * ff_multiplier`).

## 2. Token Embeddings (`nn.Embedding`)

*   A standard `torch.nn.Embedding` layer maps input token IDs (integers) to dense vectors of size `d_model`.
*   The weights of this embedding layer are **tied** with the weights of the final language modeling head, which is a common practice for improving parameter efficiency and regularization.

## 3. Transformer Decoder Blocks (`TransformerDecoderBlock`)

The model consists of `n_layers` stacked `TransformerDecoderBlock` instances. Each block applies two main sub-layers with residual connections and pre-layer normalization:

```
Input (x)
  |
  |--- LayerNorm (ln_1) --> SelfAttention --> Dropout --> (Multiply by ls_gamma_1) ---|
  |                                                                                    (+) ---> Output1 (x)
  |------------------------------------------- (Residual Connection) -----------------|
                                                                                       |
  |--- LayerNorm (ln_2) --> FeedForward --> Dropout --> (Multiply by ls_gamma_2) ---|
  |                                                                                  (+) ---> Output2 (x)
  |----------------------------------------- (Residual Connection) -----------------|
```

*   **Pre-LayerNorm:** Normalization is applied *before* each sub-layer, a common practice in modern Transformers for improved training stability.
*   **LayerScale:** A learnable scaling factor (`ls_gamma_1`, `ls_gamma_2`, initialized to a small value like 0.1) is applied to the output of each sub-layer *before* the dropout and residual connection. This helps stabilize training, especially in deep models.
*   **Residual Dropout:** Dropout is applied after the LayerScale and sub-layer computation, just before adding back the residual.

### 3.1. Self-Attention (`SelfAttention`)

This module performs multi-head self-attention, allowing the model to weigh the importance of different tokens in the input sequence when computing the representation for each token.

*   **Multi-Head Mechanism:** The `d_model` is split into `n_heads` attention heads, each with a `head_dim = d_model / n_heads`. Attention is computed independently for each head, and their outputs are concatenated and projected back to `d_model`.
*   **QKV Projection:** Input `x` is linearly projected to Query (Q), Key (K), and Value (V) matrices using a single `LoRALinear` layer (for `d_model` to `3 * d_model`).
*   **ALiBi (Attention with Linear Biases):**
    *   Instead of learned absolute or relative positional embeddings, Lunaris Codex uses ALiBi.
    *   ALiBi adds a static, non-learned bias to the attention scores (logits) *before* the softmax operation. This bias is proportional to the distance between query and key tokens and is different for each attention head (controlled by `alibi_slopes`).
    *   The `get_alibi_attention_bias` method in `LunarisMind` computes this bias, which also incorporates the causal mask (to prevent attending to future tokens).
    *   This bias is passed to the `SelfAttention` module.
*   **Attention Computation:**
    *   **FlashAttention (Optional, CUDA only):** If `FLASH_ATTENTION_AVAILABLE` is true, `config.use_flash_attention_if_available` is true, and running on CUDA, the highly optimized `flash_attn_func` is used. Note: In the current implementation, `flash_attn_func` with `causal=True` handles causal masking internally and does *not* directly use the pre-computed `alibi_combined_bias` or `padding_additive_mask` passed to the `SelfAttention` forward method. It provides efficient causal attention.
    *   **PyTorch Native Fallback (CPU or when FlashAttention is disabled):** A manual attention mechanism is implemented:
        1.  Compute attention scores: `softmax((Q @ K.T / sqrt(head_dim)) + alibi_combined_bias + padding_additive_mask)`.
        2.  This ensures that both ALiBi and any padding mask (passed from the main model's forward pass) are correctly applied.
        3.  Apply attention dropout.
        4.  Multiply by V to get the attention output.
*   **Output Projection:** The concatenated head outputs are projected back to `d_model` using a `LoRALinear` layer.
*   **LoRA:** The QKV projection and the output projection are `LoRALinear` layers, allowing for parameter-efficient adaptation if `lora_rank > 0`.

### 3.2. Feed-Forward Network (FFN) (`FeedForward`)

This is a position-wise fully connected feed-forward network, applied independently to each token representation.

*   Consists of two linear transformations with a non-linear activation in between.
*   **Expansion:** The first linear layer (`fc1`) expands the dimensionality from `d_model` to an intermediate dimension (`d_ff = d_model * config.ff_multiplier`).
*   **Activation:** A configurable activation function is applied (default: **SwiGLU** (`F.silu(x_gate) * x_up`), also supports GELU). For SwiGLU, `fc1` actually projects to `2 * d_ff` to provide the "gate" and "up" projections.
*   **Contraction:** The second linear layer (`fc2`) projects the activated intermediate representation back to `d_model`.
*   **Dropout:** Applied after the activation and before the second linear layer.
*   **LoRA:** Both `fc1` and `fc2` are `LoRALinear` layers.

## 4. Final Layer Normalization (`final_layer_norm`)

After the last `TransformerDecoderBlock`, a final `nn.LayerNorm` is applied to the output sequence. This helps stabilize the inputs to the language modeling head.

## 5. Language Modeling Head (`lm_head`)

*   A single `nn.Linear` layer projects the final `d_model`-dimensional token representations from `final_layer_norm` to `vocab_size`-dimensional logits.
*   **Tied Weights:** The weight matrix of this `lm_head` is **tied** to (shares the same memory as) the `token_embedding.weight` matrix. This reduces the total number of parameters and can improve performance, based on the idea that the mapping from tokens to embeddings and from hidden states back to token logits should be related.
*   `bias=False` is used for this layer, which is common when tying weights with embeddings.

## Initialization (`_init_weights`, `_init_alibi_slopes`)

*   `_init_alibi_slopes`: Computes the ALiBi slopes based on the number of attention heads.
*   `_init_weights`: A custom weight initialization function (applied recursively via `model.apply()`) sets initial weights for `nn.Linear`, `nn.Embedding`, and `nn.LayerNorm` layers, generally following practices from successful models like GPT-2 (e.g., normal distribution with small std, special scaling for residual projection layers). LoRA matrices within `LoRALinear` have their own specific initialization (Kaiming for `lora_A`, zeros for `lora_B`).

## Forward Pass (`forward`)

1.  Input token IDs are converted to embeddings.
2.  The ALiBi attention bias (combined with a causal mask) is computed.
3.  An additive padding mask is created from the input `attention_mask` (if provided).
4.  The embeddings are passed sequentially through each `TransformerDecoderBlock`, along with the ALiBi bias and padding mask.
5.  The output of the final block is passed through `final_layer_norm`.
6.  The normalized output is passed to `lm_head` to produce logits over the vocabulary.

## Generation (`generate`)

The `LunarisMind` class also includes a `generate` method for auto-regressive text/code generation, featuring:
*   Temperature scaling.
*   Top-k filtering.
*   Top-p (nucleus) sampling.
*   Repetition penalty.
*   EOS token handling for stopping generation.

This method provides a basic but functional way to sample outputs from a trained Lunaris Codex model.

---

This architectural overview should provide a good understanding of the inner workings of Lunaris Codex. For specific implementation details, please refer directly to the `model.py` source code.