# Tokenization Details in Lunaris Codex

Tokenization is the process of converting raw text into a sequence of numerical IDs that a language model can understand. The `prepare_data.py` script in Lunaris Codex handles thiscritical step using tokenizers from the Hugging Face `transformers` library. This page provides more details on how tokenizers are handled and the role of special tokens.

## Tokenizer Loading

*   **`--tokenizer_name_or_path <NAME_OR_PATH>` (Argument in `prepare_data.py` and `train.py`)**
    *   This argument specifies which tokenizer to use.
    *   **From Hugging Face Hub:** You can provide the identifier of any tokenizer hosted on the Hub (e.g., `"gpt2"`, `"bigcode/starcoder"`, `"mistralai/Mistral-7B-v0.1"`). The `AutoTokenizer.from_pretrained()` function will download and cache the necessary tokenizer files (like `tokenizer.json`, `vocab.json`, `merges.txt`, `special_tokens_map.json`, `tokenizer_config.json`).
        *   *Note:* For "gated" tokenizers/models on the Hub (like StarCoder), you must be [authenticated via `huggingface-cli login`](https://huggingface.co/docs/huggingface_hub/en/quick-start#login) and have accepted any terms on the model/dataset card.
    *   **From a Local Path:** You can provide a path to a local directory containing tokenizer files previously saved (e.g., using `tokenizer.save_pretrained("./my_local_tokenizer/")`).
    *   **Local SentencePiece Models:** You can also provide a direct path to a SentencePiece model file (e.g., `./my_spm_tokenizer.model`). `AutoTokenizer` can often load these directly, provided the `sentencepiece` Python package is installed.

*   **`trust_remote_code=True`:**
    *   When loading tokenizers (and models) with `from_pretrained`, Lunaris Codex scripts often use `trust_remote_code=True`. This is necessary for some newer models on the Hub that define custom tokenizer or model code within their repositories. Exercise caution and only use this with tokenizers/models from trusted sources.

## Handling of `pad_token_id`

Padding is used to make all sequences in a batch have the same length (`max_length`). The `pad_token_id` is the numerical ID of the token used for this padding.

*   **Automatic Assignment:** The `prepare_data.py` script (specifically in its `get_tokenizer` function) attempts to ensure a `pad_token_id` is set for the loaded tokenizer:
    1.  It first checks if `tokenizer.pad_token_id` is already defined by the loaded tokenizer's configuration.
    2.  If not, it tries to use `tokenizer.eos_token_id` (End Of Sequence token ID) as the `pad_token_id`. This is a common and often effective strategy, especially for decoder-only models.
    3.  If `eos_token_id` is also not available, it tries `tokenizer.bos_token_id` (Beginning Of Sequence).
    4.  If none of the above are found, it adds a new special token, `"<|PAD|>"`, to the tokenizer's vocabulary and sets its ID as the `pad_token_id`.
        *   **Important Note:** Adding a new token *changes the vocabulary size* of the tokenizer. If you are training a model from scratch, the `vocab_size` in your `LunarisCodexConfig` (and thus the model's embedding layer) must match this new, larger vocabulary size. The `train.py` script attempts to infer `vocab_size` from `len(tokenizer)` if not explicitly provided via `--vocab_size`.

*   **Usage:**
    *   In `prepare_data.py`: The determined `pad_token_id` is used to pad shorter sequences to `max_length` before saving to the `.memmap` file.
    *   In `train.py` (`MemmapCodeDataset`): The `pad_token_id` (passed from `tokenizer.pad_token_id` when initializing the dataset) is used to create the `attention_mask`. The attention mask tells the model which tokens are real and which are padding, so the model doesn't pay attention to padding tokens.
    *   In `train.py` (`compute_metrics`): The `pad_token_id` (via `ignore_index` in `CrossEntropyLoss`) is used to ensure that padding tokens do not contribute to the loss calculation.

## Special Tokens (BOS, EOS)

Special tokens like BOS (Beginning Of Sequence) and EOS (End Of Sequence) signal the start and end of a meaningful text segment to the model.

*   **`--add_special_tokens` (Argument in `prepare_data.py`)**
    *   **If `False` (Default):** `tokenizer.encode(text, add_special_tokens=False)` is called. Most tokenizers will *not* add BOS or EOS tokens in this mode, though some might have unconditional special token additions as part of their core logic (this is rare). This is often suitable for pre-training on large, continuous corpora or if you are manually handling BOS/EOS in a formatting template (see below).
    *   **If `True`:** `tokenizer.encode(text, add_special_tokens=True)` is called. The tokenizer will then attempt to add its configured BOS and/or EOS tokens according to its specific implementation. For example, GPT-2's tokenizer adds an EOS token.
        *   This is generally recommended for instruction fine-tuning or any task where clearly demarking the start and end of a complete thought/response is beneficial.

*   **Usage in Formatting Templates:**
    *   When using structured datasets (like Lunaris-Data) with `--hf_formatting_template` in `prepare_data.py`, you might include special tokens directly in your template string.
    *   Example: `"--hf_formatting_template "USER: {input} ASSISTANT: {target}<|endoftext|>"`
    *   In this case, if `<|endoftext|>` is your tokenizer's EOS token, it will be explicitly tokenized as part of the sequence. You might still use `--add_special_tokens` if you also want a BOS token at the very beginning, or if your template doesn't cover all desired special tokens. Careful consideration is needed to avoid duplicate special tokens.

*   **`eos_token_id` in `model.generate()`:**
    *   The `generate()` method in `model.py` accepts an `eos_token_id` argument. If provided, generation will stop if this token ID is sampled, which is crucial for generating coherent and complete outputs. This ID should match your tokenizer's EOS token.

## Vocabulary Size (`vocab_size`)

*   The `vocab_size` parameter in `LunarisCodexConfig` (and the `--vocab_size` argument in `train.py`) must match the actual vocabulary size of the tokenizer being used, including any special tokens that have been added.
*   If `tokenizer.add_special_tokens({'pad_token': '<|PAD|>'})` (or similar for other tokens) is called in `prepare_data.py`, `len(tokenizer)` will reflect the new vocabulary size.
*   The `train.py` script, if `--vocab_size` is not explicitly passed, will use `len(tokenizer)` to set the `effective_vocab_size` for the model. It's good practice to ensure consistency.

Understanding these tokenization details is key to correctly preparing your data and training effective Lunaris Codex models. Always inspect a small sample of your tokenized data (e.g., using the `inspect_memmap.py` script or `lunaris_data_analyzer`) to ensure it looks as expected.