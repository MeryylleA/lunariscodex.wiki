# Data Preparation Pipeline (`prepare_data.py`)

The `prepare_data.py` script is a crucial first step in the Lunaris Codex workflow. Its primary purpose is to take raw text or code data from various sources, tokenize it using a specified Hugging Face tokenizer, and then save the processed sequences into an efficient memory-mapped NumPy file (`.memmap`). This `.memmap` file is then used by `train.py` for fast data loading during model training.

This script is designed to be flexible, handling different input formats and offering several processing options, all configurable via command-line arguments.

## Core Functionality

1.  **Load Data:** Ingests data from:
    *   Hugging Face Hub datasets (streaming or regular).
    *   Local single text files (treating each line as an example).
    *   Local single large text files (splitting the content into token-based chunks).
    *   Multiple local text files matched by a glob pattern (e.g., `data_dir/*.txt`).
2.  **Load Tokenizer:** Loads any tokenizer available on the Hugging Face Hub or from a local path using `AutoTokenizer`. It intelligently handles `pad_token_id` assignment if not explicitly set by the tokenizer.
3.  **Tokenize & Process:** For each text example:
    *   Applies tokenization.
    *   Optionally adds special tokens (like BOS/EOS, if supported by the tokenizer and enabled via a flag).
    *   Truncates sequences longer than `max_length`.
4.  **Save to Memmap:**
    *   Pads all sequences to `max_length` using the tokenizer's `pad_token_id`.
    *   Saves the resulting numerical token sequences (as `int16` or `int32`) into a single `.memmap` file. This format allows for very fast data loading during training, as only the parts of the dataset needed for a batch are loaded into RAM from disk.

## Command-Line Arguments Reference

Here's a detailed breakdown of the command-line arguments for `prepare_data.py` (you can also run `python prepare_data.py --help`):

### Data Source Arguments:
*   `--data_source_type {hf_dataset,text_file_lines,text_file_chunks}`
    *   **Description:** Specifies the type of data source.
    *   **`hf_dataset`**: For datasets hosted on the Hugging Face Hub.
    *   **`text_file_lines`**: For local text files where each line is a separate training example.
    *   **`text_file_chunks`**: For a single large local text file that will be tokenized and then split into chunks of `max_length` tokens.
    *   **Default:** `hf_dataset`

*   `--dataset_name_or_path <PATH_OR_NAME>`
    *   **(Required)**
    *   **Description:**
        *   If `data_source_type` is `hf_dataset`: The Hugging Face Hub dataset identifier (e.g., `meryyllebr543/lunaris-data`, `bigcode/the-stack-dedup`).
        *   If `data_source_type` is `text_file_lines`: Path to a single text file or a glob pattern matching multiple text files (e.g., `"./my_data/*.txt"`).
        *   If `data_source_type` is `text_file_chunks`: Path to a single large text file.

*   `--hf_dataset_config_name <CONFIG_NAME>`
    *   **Description:** For HF datasets with multiple configurations or subsets (e.g., `data/python` for `bigcode/the-stack-dedup`).
    *   **Applies to:** `hf_dataset` only.
    *   **Default:** `None`

*   `--hf_dataset_data_dir <DATA_DIR>`
    *   **Description:** Specifies a subdirectory within the Hugging Face dataset repository where the data files (e.g., Parquet, JSONL) are located. This is particularly useful for datasets like `meryyllebr543/lunaris-data` where data files are in a `data/` subfolder.
    *   **Applies to:** `hf_dataset` only.
    *   **Default:** `None`

*   `--hf_dataset_split <SPLIT_NAME>`
    *   **Description:** The dataset split to use (e.g., `train`, `validation`, `test`).
    *   **Applies to:** `hf_dataset` only.
    *   **Default:** `train`

*   `--hf_input_column <COLUMN_NAME>`
    *   **Description:** For structured HF datasets (like `meryyllebr543/lunaris-data` which has `input` and `output` columns). This specifies the name of the column containing the primary input/prompt text. Used in conjunction with `--hf_target_column` and `--hf_formatting_template`.
    *   **Applies to:** `hf_dataset` only.
    *   **Default:** `None`

*   `--hf_target_column <COLUMN_NAME>`
    *   **Description:** For structured HF datasets. Specifies the name of the column containing the target/response text.
    *   **Applies to:** `hf_dataset` only.
    *   **Default:** `None`

*   `--hf_formatting_template <TEMPLATE_STRING>`
    *   **Description:** For structured HF datasets. A string template to combine the input and target columns into a single training example. Use `{input}` and `{target}` as placeholders for the content of the columns specified by `--hf_input_column` and `--hf_target_column` respectively.
    *   **Example:** `"INSTRUCTION: {input}\nASSISTANT: {target}<|endoftext|>"`
    *   **Applies to:** `hf_dataset` only.
    *   **Default:** `None` (if not provided, `--hf_single_content_column` will be used).

*   `--hf_single_content_column <COLUMN_NAME>`
    *   **Description:** For HF datasets that have a single main text column (e.g., a dataset of plain documents). This is the name of that column. This argument is used if `--hf_input_column` (and its related arguments) are not provided.
    *   **Applies to:** `hf_dataset` only.
    *   **Default:** `content`

### Tokenizer Arguments:
*   `--tokenizer_name_or_path <NAME_OR_PATH>`
    *   **Description:** The name of a tokenizer on the Hugging Face Hub (e.g., `gpt2`, `bigcode/starcoder`) or a path to a directory containing local tokenizer files (e.g., a saved `tokenizer.json` or a SentencePiece `.model` file).
    *   **Default:** `bigcode/starcoder`

### Processing Arguments:
*   `--max_length <INT>`
    *   **Description:** The maximum sequence length (in tokens) for each processed example. Sequences longer than this will be truncated; shorter sequences will be padded. This also defines the second dimension of the output `.memmap` file.
    *   **Default:** `1024`

*   `--max_examples <INT>`
    *   **Description:** An optional limit on the maximum number of examples to process from the data source. If not set, all available examples will be processed. Useful for creating smaller samples for testing.
    *   **Default:** `None` (process all)

*   `--add_special_tokens`
    *   **Description:** A flag (boolean). If set, the tokenizer will be instructed to add its configured special tokens (e.g., BOS - Beginning Of Sequence, EOS - End Of Sequence) to each example during tokenization. The exact behavior depends on the specific tokenizer's configuration.
    *   **Default:** `False` (special tokens are not added by default by this script's `tokenizer.encode` call, unless the tokenizer itself adds them unconditionally).

*   `--output_dtype {int16,int32}`
    *   **Description:** The NumPy data type to use for storing token IDs in the output `.memmap` file.
    *   `int16`: Uses less disk space, suitable if your `tokenizer.vocab_size` is less than or equal to 32,767 (max value for signed int16, though token IDs are usually non-negative). The script checks against `np.iinfo(np.int16).max` (65535 if considering unsigned range, but tokenizer IDs are typically used as indices).
    *   `int32`: More common, supports larger vocabularies.
    *   **Default:** `int32`

### Output Argument:
*   `--output_path <PATH>`
    *   **Description:** Path where the processed memory-mapped dataset file (e.g., `my_dataset.memmap`) will be saved. Parent directories will be created if they don't exist.
    *   **Default:** `processed_data/lunaris_dataset.memmap`

---

## Working with Different Data Sources

### 1. Hugging Face Hub Datasets (e.g., `meryyllebr543/lunaris-data`)
This is ideal for datasets already hosted on the Hub.

**For structured datasets (like `meryyllebr543/lunaris-data` with `input` and `output` columns):**
```bash
python prepare_data.py \
    --data_source_type hf_dataset \
    --dataset_name_or_path meryyllebr543/lunaris-data \
    --hf_dataset_data_dir data \ # Important if Parquet/JSONL files are in a subdir
    --hf_input_column input \
    --hf_target_column output \
    --hf_formatting_template "USER: {input}\nASSISTANT: {target}<|endoftext|>" \
    --tokenizer_name_or_path bigcode/starcoder \
    --max_length 2048 \
    --add_special_tokens \
    --output_path ./processed_data/lunaris_data_full_prompt.memmap \
    --max_examples 1000 # Process a sample first
```
*   The `hf_formatting_template` is key here. It combines the `input` and `output` columns into a single string that the model will be trained on. `<|endoftext|>` (or your tokenizer's EOS token) is often added at the end of the target portion to signal completion.

**For datasets with a single text column (e.g., a corpus of documents):**
```bash
python prepare_data.py \
    --data_source_type hf_dataset \
    --dataset_name_or_path "wikitext" \
    --hf_dataset_config_name "wikitext-103-raw-v1" \ # Example config for wikitext
    --hf_single_content_column text \ # 'text' is the content column in wikitext
    --tokenizer_name_or_path gpt2 \
    --max_length 512 \
    --output_path ./processed_data/wikitext_sample.memmap \
    --max_examples 10000
```

### 2. Local Text Files (One Example Per Line)
Use this if you have one or more text files where each line should be treated as an independent training example.

**Single file:**
```bash
python prepare_data.py \
    --data_source_type text_file_lines \
    --dataset_name_or_path ./my_data/prompts.txt \
    --tokenizer_name_or_path gpt2 \
    --max_length 128 \
    --output_path ./processed_data/prompts_tokenized.memmap
```

**Multiple files using a glob pattern (e.g., all `.py` files in a directory):**
```bash
python prepare_data.py \
    --data_source_type text_file_lines \
    --dataset_name_or_path "./src_code_folder/**/*.py" \ # Note: Shell might expand glob, or Python script
    --tokenizer_name_or_path bigcode/starcoder \
    --max_length 1024 \
    --output_path ./processed_data/all_python_code.memmap
```
*(For complex glob patterns, ensure your shell passes the pattern સમસ્યાas a string to the script, or test how Python's `glob.glob` handles it).*

### 3. Local Large Text File (Chunking)
Use this if you have a single, very large text file (e.g., a book, a concatenated corpus) that you want to split into fixed-length token chunks.

```bash
python prepare_data.py \
    --data_source_type text_file_chunks \
    --dataset_name_or_path ./my_large_corpus/book.txt \
    --tokenizer_name_or_path gpt2 \
    --max_length 512 \ # Each chunk will be at most 512 tokens
    --output_path ./processed_data/book_chunks.memmap
```
The script will tokenize the entire file içeriğiand then yield chunks of `max_length` tokens.

---

## Tokenization Details

*   **Tokenizer Loading:** `prepare_data.py` uses `transformers.AutoTokenizer.from_pretrained()`. This function can load:
    *   Tokenizers from the Hugging Face Hub by their identifier (e.g., `"gpt2"`, `"bigcode/starcoder"`).
    *   Tokenizers from a local directory if you provide the path to a folder containing `tokenizer.json` and other necessary files.
    *   Local SentencePiece `.model` files if you provide the path directly to the `.model` file.
*   **Pad Token (`pad_token_id`):**
    *   Padding is essential to make all sequences in a batch have the same length.
    *   The script automatically tries to set `tokenizer.pad_token_id`:
        1.  If `tokenizer.pad_token_id` is already set, it's used.
        2.  Else, if `tokenizer.eos_token_id` (End Of Sequence) is set, `pad_token_id` becomes `eos_token_id`. This is a common strategy.
        3.  Else, if `tokenizer.bos_token_id` (Beginning Of Sequence) is set, it's used.
        4.  As a last resort, if none are found, a new special token `<|PAD|>` is added to the tokenizer, and its ID is used. *(Note: Adding tokens changes `tokenizer.vocab_size`, which must be consistent with `model_config.vocab_size` in `train.py`)*.
*   **Special Tokens (`--add_special_tokens`):**
    *   When this flag is **not** set (default), `tokenizer.encode()` is called with `add_special_tokens=False`. This means BOS/EOS tokens typically won't be added unless the tokenizer's default behavior for `encode` always adds them (rare). This is often desired for pre-training on raw text or if you handle BOS/EOS manually in your formatting template.
    *   When this flag **is** set, `tokenizer.encode()` is called with `add_special_tokens=True`. The tokenizer will then add its configured BOS and/or EOS tokens if they exist and its `encode` method is set up to do so. This is common for instruction fine-tuning or sequence-to-sequence tasks.

By understanding these arguments and options, you can effectively prepare a wide variety of datasets for training your Lunaris Codex models.