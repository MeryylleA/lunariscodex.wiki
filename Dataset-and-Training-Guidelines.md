# Dataset and Training Guidelines for Lunaris Codex

Training powerful Large Language Models (LLMs) like those enabled by Lunaris Codex requires careful consideration of datasets, computational resources, and training strategies. This guide provides general advice and considerations to help you achieve good results.

## I. Understanding Data Requirements

The quality and quantity of your training data are a_paramount_ for the success of your LLM.

### 1. Pre-training vs. Fine-tuning Data Needs

*   **Pre-training (from scratch):** This is the most data-intensive phase. To train a general-purpose foundation model, you typically need:
    *   **Massive Scale:** Hundreds of billions to trillions of tokens. For reference, popular open models like Llama 2 were trained on ~2 trillion tokens, and GPT-3 on ~500 billion.
    *   **Diversity:** Data from a wide range of sources (web text, books, code, articles, dialogues) to build broad knowledge and capabilities.
    *   **High Quality:** Extensive cleaning and filtering are essential to remove noise, PII, toxic content, and low-quality text. "Garbage in, garbage out" very much applies.
*   **Fine-tuning:** This adapts a pre-trained model to specific tasks, styles, or domains.
    *   **Smaller Scale:** Can range from a few hundred examples (for simple style adaptation) to tens or hundreds of thousands (for robust instruction following or domain specialization).
    *   **High Quality & Task-Specific:** Data should be high-quality and closely aligned with the target task(s). For instruction fine-tuning, well-crafted prompt-response pairs are key.

**Lunaris Codex as a Framework:** While Lunaris Codex provides the tools to pre-train from scratch, users without access to massive compute and curated terascale datasets will likely find more immediate success focusing on:
*   Pre-training smaller models on specialized, high-quality datasets (e.g., domain-specific code, technical documentation).
*   Fine-tuning existing open-source pre-trained models (once an adapter/loader for such weights is integrated or if you train a base model first).

### 2. Public Datasets for Pre-training

Several large-scale, open datasets are commonly used for pre-training LLMs. Using these often requires significant disk space for download and processing power for cleaning and tokenization with `prepare_data.py`.

*   **[The Pile](https://pile.eleuther.ai/):** ~800GB of diverse English text. A good starting point, though some parts may need careful filtering.
*   **[RedPajama-Data (from Together AI)](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T):** An open replication of the Llama 1 training dataset, around 1.2 trillion tokens (~5TB of text). Available in various sizes (e.g., RedPajama-Data-1T-Sample).
*   **[SlimPajama (from Cerebras)](https://huggingface.co/datasets/cerebras/SlimPajama-627B):** A cleaned and deduplicated subset of RedPajama, containing ~627 billion tokens. More manageable than the full RedPajama.
*   **[The Stack (from BigCode)](https://huggingface.co/datasets/bigcode/the-stack):** A very large dataset (3TB to 6TB depending on version/subset) of permissively licensed source code in many languages. Excellent for code generation models.
*   **[C4 (Colossal Clean Crawled Corpus)](https://huggingface.co/datasets/c4):** ~750GB of cleaned Common Crawl web text.
*   **[OSCAR (Open Super-large Crawled Aggregated Corpus)](https://huggingface.co/datasets/oscar):** Multi-lingual web crawl data.

**Note on `meryyllebr543/lunaris-data`:**
Your [Lunaris-Data dataset](https://huggingface.co/datasets/meryyllebr543/lunaris-data) (74k examples) is an excellent high-quality resource for **fine-tuning** models on code generation and technical language, or for pre-training smaller experimental models. For pre-training large foundation models, it would typically be a component of a much larger and more diverse dataset.

## II. Estimating Data and Hardware Resources

These are very rough estimates and depend heavily on model architecture, data quality, training efficiency, and desired performance.

### 1. Data Scale vs. Model Parameters (Heuristics)

The [Chinchilla scaling laws](https://arxiv.org/abs/2203.15556) suggest that for optimal performance given a fixed compute budget, it's often better to train a smaller model on more data, rather than a larger model on less data. The "Chinchilla optimal" models are trained for roughly 20 tokens per parameter.

| Model Parameters | Approx. Target Tokens (Chinchilla-Optimal ~20x) | Approx. Raw Text Size (varies) | General Notes                                                               |
| :--------------- | :---------------------------------------------- | :----------------------------- | :-------------------------------------------------------------------------- |
| ~100M - 300M     | 2B - 6B                                         | ~4GB - 12GB                    | Smaller experimental models. Can show learning on smaller curated datasets. |
| ~1B              | ~20B                                            | ~40GB                          | Small but capable models.                                                   |
| ~3B              | ~60B                                            | ~120GB                         | Good balance for many research/fine-tuning tasks if data is available.      |
| ~7B              | ~140B                                           | ~280GB                         | Common size for strong open-source models (e.g., Llama 7B).               |
| ~13B             | ~260B                                           | ~520GB                         | Requires significant data and compute.                                      |
| ~30B+            | 600B - 1T+                                      | 1.2TB - 2TB+                   | Large-scale models needing massive datasets.                                |

**Important Caveats:**
*   These are for **pre-training from scratch**. Fine-tuning requires much less data.
*   **Data Quality > Quantity:** A smaller, high-quality, clean, and relevant dataset is often better than a massive, noisy one.
*   The definition of "token" varies by tokenizer.
*   These numbers are for achieving strong general capabilities. Specialized models might require less data in their specific domain.

### 2. Hardware Considerations (GPU VRAM focus)

VRAM is often the biggest bottleneck for training LLMs. Estimates below are for single-GPU scenarios with mixed precision (BF16/FP16) and AdamW optimizer. Using techniques like LoRA, 8-bit optimizers, gradient accumulation, or model parallelism (multi-GPU) can significantly alter these requirements.

| Model Parameters | Example Batch Size (per GPU) | Example Sequence Length | Precision | Min. VRAM (Single GPU, Approx.) | Example GPUs                                     |
| :--------------- | :--------------------------- | :-------------------- | :-------- | :------------------------------ | :----------------------------------------------- |
| ~100M-300M       | 8 - 32                       | 1024 - 2048           | BF16/FP16 | 12GB - 24GB                     | RTX 3060 (12GB), RTX 4070 (12GB), A10G (24GB)    |
| ~1B              | 4 - 16                       | 2048                  | BF16/FP16 | 24GB - 40GB                     | RTX 3090/4090 (24GB), A100 (40GB)              |
| ~3B              | 2 - 8                        | 2048                  | BF16/FP16 | 40GB - 48GB+                    | A100 (40GB), A40/A6000 (48GB)                  |
| ~7B              | 1 - 4                        | 2048 - 4096           | BF16/FP16 | 40GB (tight) - 80GB             | A100 (40GB/80GB), H100 (80GB)                   |
| ~13B+            | 1 - 2                        | 2048 - 4096           | BF16/FP16 | 80GB+ (often multi-GPU)       | Multiple A100/H100, GH200                         |

**Key Factors Influencing VRAM:**
*   **Model Size:** Larger `d_model`, `n_layers`, `vocab_size`.
*   **Sequence Length (`max_seq_len`):** Memory usage scales quadratically with sequence length for standard attention (ALiBi helps, FlashAttention helps more).
*   **Batch Size:** Larger batches need more VRAM.
*   **Optimizer State:** AdamW stores optimizer states (mean and variance of gradients), which can double or triple memory for parameters being trained.
*   **Precision:** FP32 uses most, BF16/FP16 (mixed precision) halves it for weights and activations.
*   **Gradient Accumulation:** Allows larger effective batch sizes by accumulating gradients over several smaller forward/backward passes before an optimizer step. Trades compute time for VRAM.
*   **LoRA:** For fine-tuning, LoRA drastically reduces the number of trainable parameters, thus reducing optimizer state VRAM. The base model weights still need to fit in VRAM.
*   **`torch.compile`:** Can sometimes increase VRAM due to caching compiled kernels.

**CPU Training:**
While Lunaris Codex supports CPU training (`--device cpu`), it is **extremely slow** for all but the smallest "toy" models and very short sequences. It's primarily for testing the pipeline integrity. For any serious training, a CUDA-enabled NVIDIA GPU is highly recommended.

## III. Using `prepare_data.py` for Large Datasets

*   **Memory:** If processing a very large local text file (especially with `text_file_chunks`), ensure your machine has enough RAM to load the entire file content if that's how the chosen method works (chunking mode tokenizes the whole file first). For `text_file_lines` or `hf_dataset` with `streaming=True`, memory usage is much lower.
*   **Disk Space:** The output `.memmap` file will store `num_sequences * max_length * (bytes_per_token)` bytes. Pre-calculate this to ensure you have enough disk space.
*   **Time:** Tokenizing large datasets can take a significant amount of time. Run `prepare_data.py` in a `screen` or `tmux` session for long jobs.
*   **`--max_examples`:** Use this to test your `prepare_data.py` command on a small subset of your data first to ensure everything (tokenization, formatting) works as expected before launching a multi-hour job.
*   **`--overwrite_output`:** Use this flag (consciously/deliberately) to prevent accidental overwriting of already processed datasets.

## IV. General Training Tips for Lunaris Codex

*   **Start Small:** Begin with a small model configuration, a subset of your data, and few epochs to ensure the entire pipeline works and your data is loaded correctly.
*   **Monitor Metrics:** Closely watch training loss, validation loss (if using a validation set), perplexity, and accuracy.
    *   Training loss should consistently decrease.
    *   If validation loss starts to increase while training loss decreases, your model is overfitting.
*   **Learning Rate:** The learning rate is a critical hyperparameter. Values between `1e-5` and `5e-4` are common starting points. Use a learning rate scheduler (`ReduceLROnPlateau` is included).
*   **Batch Size & Gradient Accumulation:** Find the largest batch size that fits your VRAM. If it's too small, use gradient accumulation (not explicitly a flag in `train.py` yet, but a common PyTorch technique to implement in the training loop if needed).
*   **Checkpoints:** Save checkpoints (face) regularly (`--save_strategy epoch` or `steps`). `best_model.pt` (based on validation loss) is very useful.
*   **Experiment:** LLM training often involves experimentation with hyperparameters, data formatting, and even small architectural tweaks.

This guide provides a starting point. The field of LLM training is rapidly evolving, so continuous learning and adaptation are key! We encourage you to share your experiences and findings with the Lunaris Codex community.