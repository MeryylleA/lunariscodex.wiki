# Data Preparation Pipeline (`prepare_data.py`)

**Script Version: 0.3.0**

The `prepare_data.py` script is a crucial first step in the Lunaris Codex workflow. Its primary purpose is to take raw text or code data from various sources, tokenize it using a specified Hugging Face tokenizer, and then save the processed sequences into an efficient memory-mapped NumPy file (`.memmap`). This `.memmap` file is then used by `train.py` for fast data loading during model training.

This script is designed to be flexible, handling different input formats and offering several processing options, all configurable via command-line arguments. It provides detailed logging about the data processing steps.

## Core Functionality

1.  **Load Data:** Ingests data from:
    *   Hugging Face Hub datasets (supports streaming).
    *   Local single text files (treating each non-empty line as an example).
    *   Local single large text files (splitting the content into token-based chunks).
        *   **Standard chunking:** Loads the entire file, then tokenizes and splits.
        *   **Line-buffered chunking:** Reads the file line by line, buffers characters, tokenizes buffer, and then splits. This is memory-efficient for very large files.
    *   Multiple local text files matched by a glob pattern (e.g., `data_dir/**/*.txt`).
2.  **Load Tokenizer:** Loads any tokenizer available on the Hugging Face Hub or from a local path using `transformers.AutoTokenizer`. It intelligently handles `pad_token_id` assignment if not explicitly set by the tokenizer, logging the chosen pad token and any vocabulary size changes.
3.  **Tokenize & Process:** For each text example yielded by the data source:
    *   Applies tokenization.
    *   Optionally adds special tokens (like BOS/EOS, if supported by the tokenizer and enabled via the global `--add_special_tokens` flag) during the final tokenization step for each sequence.
    *   Truncates sequences longer than `max_length`.
4.  **Save to Memmap:**
    *   Pads all sequences to `max_length` using the tokenizer's `pad_token_id`.
    *   Saves the resulting numerical token sequences (as `int16` or `int32`) into a single `.memmap` file. This format allows for very fast data loading during training.

## Command-Line Arguments Reference

The script uses `argparse` with groups for better readability of `python prepare_data.py --help`.

### Data Source Configuration:
*   `--data_source_type {hf_dataset,text_file_lines,text_file_chunks,text_file_chunks_line_buffered}`
    *   **Description:** Specifies the type of data source.
    *   **`hf_dataset`**: For datasets hosted on the Hugging Face Hub.
    *   **`text_file_lines`**: For local text files where each line is a separate training example.
    *   **`text_file_chunks`**: For a single large local text file that will be tokenized (entire file loaded into memory first) and then split into chunks of `max_length` tokens.
    *   **`text_file_chunks_line_buffered`**: For a single large local text file. Reads line-by-line, buffers, tokenizes buffered content, then splits into chunks. Memory-efficient for very large files.
    *   **Default:** `hf_dataset`

*   `--dataset_name_or_path <PATH_OR_NAME>`
    *   **(Required)**
    *   **Description:**
        *   If `data_source_type` is `hf_dataset`: The Hugging Face Hub dataset identifier (e.g., `meryyllebr543/lunaris-data`, `bigcode/the-stack-dedup`).
        *   If `data_source_type` is `text_file_lines`: Path to a single text file or a glob pattern matching multiple text files (e.g., `"./my_data/**/*.txt"`).
        *   If `data_source_type` is `text_file_chunks` or `text_file_chunks_line_buffered`: Path to a single large text file.

### Hugging Face Dataset Specific Arguments (if `data_source_type` is `hf_dataset`):
*   `--hf_dataset_config_name <CONFIG_NAME>`
    *   **Description:** Specific configuration name for the Hugging Face dataset (e.g., `'python'` for `'codeparrot/codeparrot-clean'`).
    *   **Default:** `None`

*   `--hf_dataset_data_dir <DATA_DIR>`
    *   **Description:** Subdirectory within the Hugging Face dataset repository that contains data files (e.g., `'data'` for `meryyllebr543/lunaris-data`).
    *   **Default:** `None`

*   `--hf_dataset_split <SPLIT_NAME>`
    *   **Description:** The dataset split to load (e.g., `train`, `validation`, `test`).
    *   **Default:** `train`

*   `--hf_input_column <COLUMN_NAME>`
    *   **Description:** Column name for input/prompt text in structured HF datasets. Requires `--hf_target_column` and `--hf_formatting_template`.
    *   **Default:** `None`

*   `--hf_target_column <COLUMN_NAME>`
    *   **Description:** Column name for target/response text in structured HF datasets.
    *   **Default:** `None`

*   `--hf_formatting_template <TEMPLATE_STRING>`
    *   **Description:** String template to combine input/target, e.g., `'USER: {input}\nASSISTANT: {target}'`. Use `{input}` and `{target}` as placeholders. The script will warn if placeholders seem missing.
    *   **Default:** `None`

*   `--hf_single_content_column <COLUMN_NAME>`
    *   **Description:** Column name for single text content in HF datasets (if not using input/target structure). Common examples: `'text'`, `'content'`, `'code'`.
    *   **Default:** `text`

*   `--hf_dataset_trust_remote_code`
    *   **Description:** A flag. If set, passes `trust_remote_code=True` when loading the Hugging Face dataset. Use with caution as it allows execution of code from the dataset repository.
    *   **Default:** `False` (not set)

### Tokenizer Configuration:
*   `--tokenizer_name_or_path <NAME_OR_PATH>`
    *   **(Required)**
    *   **Description:** Name of the tokenizer on Hugging Face Hub (e.g., `gpt2`) or a local path to tokenizer files.

*   `--tokenizer_trust_remote_code`
    *   **Description:** A flag. If set, passes `trust_remote_code=True` when loading the tokenizer. Use with caution for unverified tokenizers from the Hub.
    *   **Default:** `False` (not set).

### Processing Configuration:
*   `--max_length <INT>`
    *   **Description:** Maximum sequence length (in tokens). Longer sequences are truncated, shorter ones padded. This applies to the final examples yielded by the chosen data source method.
    *   **Default:** `1024`

*   `--max_examples <INT>`
    *   **Description:** Maximum number of *valid* examples to process and save. If `None`, processes all available.
    *   **Default:** `None`

*   `--add_special_tokens`
    *   **Description:** A flag. If set, instructs the tokenizer to add special tokens (e.g., BOS/EOS) during the *final encoding step* for each sequence, if the tokenizer is configured for it. This is distinct from `--add_special_tokens_for_chunking`.
    *   **Default:** `False`

*   `--output_dtype {int16,int32}`
    *   **Description:** NumPy data type for storing token IDs (`int16` for vocab <= 32767, `int32` otherwise or by default).
    *   **Default:** `int32`

### Line-Buffered Text File Chunking Specific Arguments (if `data_source_type` is `text_file_chunks_line_buffered`):
*   `--line_buffer_char_target <INT>`
    *   **Description:** Approximate number of characters to buffer before tokenizing the accumulated lines.
    *   **Default:** `500000`

*   `--add_special_tokens_for_chunking`
    *   **Description:** A flag. If set, adds special tokens when tokenizing the intermediate text blocks created by the line-buffered chunker. Typically `False` for pre-training, as special tokens are usually handled by the global `--add_special_tokens` for the final sequences.
    *   **Default:** `False`

### Output Configuration:
*   `--output_path <PATH>`
    *   **(Required)**
    *   **Description:** Path to save the processed memory-mapped dataset file (e.g., `./processed_data/dataset.memmap`).

*   `--overwrite_output`
    *   **Description:** A flag. If set, overwrite the output file if it already exists. Otherwise, an error is raised.
    *   **Default:** `False`

---

## Working with Different Data Sources

### 1. Hugging Face Hub Datasets (e.g., `meryyllebr543/lunaris-data`)
This is ideal for datasets already hosted on the Hub.

**For structured datasets (like `meryyllebr543/lunaris-data` with `input` and `output` columns):**
```bash
python prepare_data.py \
    --data_source_type hf_dataset \
    --dataset_name_or_path meryyllebr543/lunaris-data \
    --tokenizer_name_or_path bigcode/starcoder \
    --output_path ./processed_data/lunaris_data_sample.memmap \
    --hf_dataset_data_dir data \
    --hf_input_column input \
    --hf_target_column output \
    --hf_formatting_template "USER: {input}\nASSISTANT: {target}<|endoftext|>" \
    --max_length 2048 \
    --add_special_tokens \
    --max_examples 1000 \
    --overwrite_output \
    --tokenizer_trust_remote_code \
    --hf_dataset_trust_remote_code 
```
*   The `hf_formatting_template` is key here. It combines the `input` and `output` columns into a single string. `<|endoftext|>` (or your tokenizer's EOS token) is often added at the end of the target portion.
*   `--tokenizer_trust_remote_code` and `--hf_dataset_trust_remote_code` might be needed for certain community models/datasets.

**For datasets with a single text column (e.g., a corpus of documents):**
```bash
python prepare_data.py \
    --data_source_type hf_dataset \
    --dataset_name_or_path "wikitext" \
    --tokenizer_name_or_path gpt2 \
    --output_path ./processed_data/wikitext_sample.memmap \
    --hf_dataset_config_name "wikitext-103-raw-v1" \
    --hf_single_content_column text \
    --max_length 512 \
    --max_examples 10000 \
    --overwrite_output
```

### 2. Local Text Files (One Example Per Line)
Use this if you have one or more text files where each line should be treated as an independent training example. The script will log how many empty lines were skipped.

**Single file:**
```bash
python prepare_data.py \
    --data_source_type text_file_lines \
    --dataset_name_or_path ./my_data/prompts.txt \
    --tokenizer_name_or_path gpt2 \
    --output_path ./processed_data/prompts_tokenized.memmap \
    --max_length 128 \
    --overwrite_output
```

**Multiple files using a glob pattern (e.g., all `.py` files in a directory and its subdirectories):**
```bash
python prepare_data.py \
    --data_source_type text_file_lines \
    --dataset_name_or_path "./src_code_folder/**/*.py" \
    --tokenizer_name_or_path bigcode/starcoder \
    --output_path ./processed_data/all_python_code.memmap \
    --max_length 1024 \
    --overwrite_output
```
*(For complex glob patterns, ensure your shell passes the pattern as a string to the script, or test how Python's `glob.glob(..., recursive=True)` handles it. The `**` pattern enables recursive matching).*

### 3. Local Large Text File (Chunking)

#### Method 1: Standard Chunking (`text_file_chunks`)
Use this if you have a single, very large text file (e.g., a book, a concatenated corpus) that you want to split into fixed-length token chunks. **This method loads the entire file into memory first.**

```bash
python prepare_data.py \
    --data_source_type text_file_chunks \
    --dataset_name_or_path ./my_large_corpus/book.txt \
    --tokenizer_name_or_path gpt2 \
    --output_path ./processed_data/book_chunks.memmap \
    --max_length 512 \
    --overwrite_output
```
The script will tokenize the entire file content then yield chunks of `max_length` tokens. The global `--add_special_tokens` is typically `False` (default) for this mode to avoid BOS/EOS in every chunk.

#### Method 2: Line-Buffered Chunking (`text_file_chunks_line_buffered`) - Recommended for Very Large Files
Use this for extremely large text files to avoid OutOfMemoryErrors. It reads the file line by line, buffers characters, tokenizes these smaller buffers, and then yields chunks.

```bash
python prepare_data.py \
    --data_source_type text_file_chunks_line_buffered \
    --dataset_name_or_path ./my_massive_corpus/dataset.txt \
    --tokenizer_name_or_path gpt2 \
    --output_path ./processed_data/dataset_chunks_buffered.memmap \
    --max_length 1024 \
    --line_buffer_char_target 1000000 \
    --add_special_tokens_for_chunking false \
    --overwrite_output
```
*   `--line_buffer_char_target`: Adjust based on available memory and file characteristics. Larger values might be slightly faster but use more memory per buffer.
*   `--add_special_tokens_for_chunking`: Usually `False`. Special tokens (if needed) should be handled by the global `--add_special_tokens` flag when the final sequences are tokenized by `process_and_save_dataset`.

---

## Tokenization Details

*   **Tokenizer Loading:** `prepare_data.py` uses `transformers.AutoTokenizer.from_pretrained()`.
    *   Can load tokenizers from the Hugging Face Hub or local paths.
    *   The `--tokenizer_trust_remote_code` flag can be used for tokenizers requiring custom code execution.
*   **Pad Token (`pad_token_id`):**
    *   Padding is essential for batching. The script automatically sets `tokenizer.pad_token_id` if it's not defined:
        1.  Uses existing `pad_token_id`.
        2.  Else, uses `eos_token_id` if available.
        3.  Else, uses `bos_token_id` if available.
        4.  Else, adds a new special token `<|PAD|>` to the tokenizer and uses its ID. *(Note: This changes `tokenizer.vocab_size` and will be logged).*
    *   The script also attempts to set `tokenizer.pad_token` (the string representation) and logs the chosen pad token string and ID.
*   **Special Tokens:**
    *   `--add_special_tokens`: Controls whether `tokenizer.encode()` is called with `add_special_tokens=True` or `False` during the *final tokenization step* in `process_and_save_dataset`. If `True`, tokenizer-specific BOS/EOS tokens may be added to each sequence. This is common for instruction fine-tuning. If `False` (default), BOS/EOS are typically not added, which is often preferred for pre-training or when special tokens are handled in a formatting template.
    *   `--add_special_tokens_for_chunking` (specific to `text_file_chunks_line_buffered`): Controls whether special tokens are added when tokenizing the *intermediate character buffers*. This is usually `False` because the primary `add_special_tokens` flag handles special tokens for the final, `max_length` sequences.

By understanding these arguments and options, you can effectively prepare a wide variety of datasets for training your Lunaris Codex models.