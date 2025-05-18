# Working with Different Data Sources in `prepare_data.py`

The `prepare_data.py` script in Lunaris Codex is designed to be versatile, allowing you to ingest data from various sources and formats. This page provides specific examples and notes for each supported `data_source_type`.

Remember to always specify the `--tokenizer_name_or_path`, `--max_length`, and `--output_path` arguments, in addition to the source-specific arguments detailed below.

## 1. Hugging Face Hub Datasets (`--data_source_type hf_dataset`)

This is the recommended method for using datasets publicly available on the Hugging Face Hub or your own private/gated datasets on the Hub (ensure you are authenticated via `huggingface-cli login`).

**Key Arguments for `hf_dataset`:**
*   `--dataset_name_or_path <HF_DATASET_IDENTIFIER>`: (Required) The identifier of the dataset on the Hub (e.g., `meryyllebr543/lunaris-data`, `EleutherAI/the_pile_deduplicated`).
*   `--hf_dataset_config_name <CONFIG_NAME>`: (Optional) Some datasets have multiple configurations or subsets (e.g., `wikitext-103-raw-v1` for the `wikitext` dataset, or `data/python` for `bigcode/the-stack-dedup`).
*   `--hf_dataset_data_dir <SUBDIRECTORY>`: (Optional) If the data files (Parquet, JSONL, etc.) are located in a subdirectory within the dataset repository on the Hub, specify it here (e.g., `data` for `meryyllebr543/lunaris-data`).
*   `--hf_dataset_split <SPLIT_NAME>`: (Optional) The specific split to process (e.g., `train`, `validation`, `test`). Default: `train`.
*   **For datasets with a single primary text column:**
    *   `--hf_single_content_column <COLUMN_NAME>`: The name of the column containing the text. Default: `content`.
*   **For structured datasets (e.g., instruction/response pairs):**
    *   `--hf_input_column <COLUMN_NAME>`: Name of the column for the input/prompt.
    *   `--hf_target_column <COLUMN_NAME>`: Name of the column for the target/response.
    *   `--hf_formatting_template <TEMPLATE_STRING>`: A string to combine input and target. Use `{input}` and `{target}` as placeholders. Example: `"Question: {input}\nAnswer: {target}<|endoftext|>"`.

**Example 1: Using a sample of the [Lunaris-Data dataset](https://huggingface.co/datasets/meryyllebr543/lunaris-data)**
```bash
python prepare_data.py \
    --data_source_type hf_dataset \
    --dataset_name_or_path meryyllebr543/lunaris-data \
    --hf_dataset_data_dir data \
    --hf_input_column input \
    --hf_target_column output \
    --hf_formatting_template "INSTRUCTION:\n{input}\n\nRESPONSE:\n{target}<|endoftext|>" \
    --tokenizer_name_or_path bigcode/starcoder \
    --max_length 2048 \
    --add_special_tokens \
    --output_path ./processed_data/lunaris_data_sample.memmap \
    --max_examples 500 
```
*This processes the first 500 examples from your Lunaris-Data, combining `input` and `output` columns.*

**Example 2: Using a standard text corpus like C4 (English, 'en' config, 'text' column)**
```bash
python prepare_data.py \
    --data_source_type hf_dataset \
    --dataset_name_or_path allenai/c4 \
    --hf_dataset_config_name en \
    --hf_single_content_column text \
    --tokenizer_name_or_path gpt2 \
    --max_length 512 \
    --output_path ./processed_data/c4_sample.memmap \
    --max_examples 10000
```

---

## 2. Local Text Files - One Example Per Line (`--data_source_type text_file_lines`)

Use this mode if your dataset consists of one or more text files where each non-empty line should be treated as an independent training example.

**Key Arguments for `text_file_lines`:**
*   `--dataset_name_or_path <PATH_OR_GLOB_PATTERN>`: (Required)
    *   Can be a path to a single text file (e.g., `./my_data/corpus.txt`).
    *   Can be a glob pattern to match multiple files (e.g., `"./my_code_project/**/*.py"` to get all Python files recursively, or `"./logs/*.log"`). Ensure the glob pattern is enclosed in quotes if it contains wildcards to prevent your shell from expanding it prematurely.

**Example 1: Processing a single local text file**
```bash
python prepare_data.py \
    --data_source_type text_file_lines \
    --dataset_name_or_path ./local_datasets/my_prompts.txt \
    --tokenizer_name_or_path gpt2 \
    --max_length 128 \
    --output_path ./processed_data/my_prompts_tokenized.memmap
```

**Example 2: Processing all `.md` files in a directory and its subdirectories**
```bash
python prepare_data.py \
    --data_source_type text_file_lines \
    --dataset_name_or_path "./project_docs/**/*.md" \
    --tokenizer_name_or_path gpt2 \
    --max_length 1024 \
    --output_path ./processed_data/docs_tokenized.memmap
```

---

## 3. Local Large Text File - Chunking (`--data_source_type text_file_chunks`)

This mode is suitable if you have a single, very large text file (e.g., a book, a concatenated corpus of many documents) that you want to process by tokenizing the entire content and then splitting it into contiguous chunks of `max_length` tokens.

**Key Arguments for `text_file_chunks`:**
*   `--dataset_name_or_path <FILE_PATH>`: (Required) Path to the single large text file.

**Example: Processing a large book file into 512-token chunks**
```bash
python prepare_data.py \
    --data_source_type text_file_chunks \
    --dataset_name_or_path ./large_texts/complete_book.txt \
    --tokenizer_name_or_path gpt2 \
    --max_length 512 \
    --output_path ./processed_data/book_chunks_512.memmap
```
*   **Note on `text_file_chunks`:** The current implementation tokenizes the entire file content into memory first, then creates an iterator that decodes chunks back to text before `process_and_save_dataset` re-tokenizes them. For extremely large files (many GBs), this initial tokenization might be memory-intensive. Future optimizations could stream this process more effectively.

---

## General Tips for Data Preparation

*   **Tokenizer Choice (`--tokenizer_name_or_path`):** Ensure this matches the tokenizer you intend to use for training your model. The `vocab_size` of the model must correspond to this tokenizer.
*   **Max Sequence Length (`--max_length`):** This will be the fixed length of all sequences in your `.memmap` file. Choose a value appropriate for your data and model's context window capability (e.g., `model_max_seq_len`).
*   **Special Tokens (`--add_special_tokens`):** Consider if your training task requires special tokens like BOS (Beginning Of Sequence) or EOS (End Of Sequence). For many decoder-only pre-training or instruction fine-tuning tasks, adding these (especially EOS at the end of a formatted prompt/response) is beneficial.
*   **Output Data Type (`--output_dtype`):** Using `int16` can save significant disk space if your tokenizer's vocabulary size is small enough (e.g., <= 32,767 or 65,535 depending on how token IDs are represented). Default is `int32`.
*   **Start with Samples (`--max_examples`):** Always test your data preparation on a small sample of your data first to ensure the settings are correct and the process runs smoothly before processing a multi-GB corpus.

By leveraging these different data source types, you can prepare a wide array of textual and code-based datasets for training your Lunaris Codex models.