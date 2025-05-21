<!-- README for BPE Processor - Lunaris Codex -->
<!-- Last Updated: May 21, 2025 (Reflecting tokenization implementation) -->

# Utility: Lunaris BPE Processor

**Version: 0.2.0**

The `Lunaris BPE Processor` (executable: `bpe_processor`) is a command-line utility written in C++ as part of the [Lunaris Codex](https://github.com/MeryylleA/lunariscodex) project. It is designed to:
1.  **Train** Byte Pair Encoding (BPE) models by learning merges from a given text corpus. This generates a vocabulary map (token to ID) and an ordered list of merge operations.
2.  **Tokenize** new input text into a sequence of token IDs using a previously trained BPE model.

This tool empowers Lunaris Codex users to create and utilize custom subword tokenizers tailored to their specific datasets, especially for tasks like code generation or specialized language modeling.

## Purpose and Functionality

The `Lunaris BPE Processor` provides end-to-end BPE capabilities, from model training to text tokenization.

**1. Training (`--action train`):**
    *   Analyzes a raw text corpus.
    *   Initializes a vocabulary based on the chosen mode (byte-level or word-level).
    *   Iteratively identifies the most frequent pair of adjacent tokens in the corpus and merges them to form new tokens.
    *   Saves the learned **vocabulary map** (mapping token strings to integer IDs) and the **ordered list of merge operations**. These are stored in a primary JSON file, with human-readable plain text versions also generated.

**2. Tokenization (`--action tokenize`):**
    *   Loads a pre-trained BPE model (its vocabulary map and merge rules) from the JSON file.
    *   Pre-tokenizes the input text into initial units (bytes or words, based on the loaded model's training mode).
    *   Applies the learned merge rules in their original order to the sequence of initial tokens.
    *   Converts the final sequence of merged tokens into their corresponding integer IDs.
    *   Outputs the sequence of token IDs to standard output.

*(Future functionality will include detokenization: converting token IDs back to text --action detokenize).*

## Features

*   **BPE Model Training:** Learns merge rules directly from user-provided text data.
*   **BPE Tokenization:** Tokenizes raw text into a sequence of integer IDs using a trained model.
*   **Byte-Level and Word-Level Modes:** Supported for both training and inferred during tokenization from the loaded model.
    *   **Byte-Level (`--mode byte` for training):** (Recommended) Robust for diverse text and code.
    *   **Word-Level (`--mode word` for training):** Starts with space-separated words.
*   **Configurable Target Vocabulary Size (`--vocab-size`):** For training.
*   **Structured Model Output (`[prefix_]bpe_model_lunaris.json`):**
    *   `vocabulary_map`: JSON object mapping token strings to integer IDs.
    *   `merges`: Ordered list of learned merge pairs.
    *   `bpe_config`: Contains training mode.
    *   `stats`: Training statistics.
*   **Plain Text Outputs (for inspection after training):**
    *   `[prefix_]vocabulary_lunaris.txt`
    *   `[prefix_]merges_lunaris.txt`
*   **Verbose Mode (`--verbose`):** For detailed logging.
*   **Model Loading & Usage:** Loads trained BPE models for tokenization.
*   **Efficient C++ Implementation.**

## Prerequisites

*   A C++17 compatible compiler (e.g., `g++`, `clang++`).
*   Standard C++ libraries, including `std::filesystem`.
*   [nlohmann/json.hpp](https://github.com/nlohmann/json): Header-only JSON library, accessible by your compiler.

## Compilation

The primary method to compile the `bpe_processor` executable is using the main `Makefile` in the root of the Lunaris Codex project:
```bash
# From the root directory of the Lunaris Codex project
make bpe_processor
# Or to build all C++ utilities:
# make all
```
This will typically place the compiled executable at `bpe_trainer/bpe_processor` (assuming the source file `bpe_processor.cpp` is in the `bpe_trainer/` directory and the Makefile is configured accordingly).

For manual compilation (e.g., if `nlohmann/json.hpp` is in `bpe_trainer/` and source is `bpe_processor.cpp`):
```bash
cd bpe_trainer/ 
g++ bpe_processor.cpp -o bpe_processor -std=c++17 -O2 -I. -lstdc++fs
```

## Usage

Run the compiled `bpe_processor` executable from your terminal.

```bash
./bpe_trainer/bpe_processor --action <train|tokenize> [options...]
```

### Command-Line Arguments:

*   `--action ACTION`: **(Required)** Specifies the operation:
    *   `train`: Trains a new BPE model.
    *   `tokenize`: Loads a trained model and tokenizes input text.
*   `--corpus FILE_PATH`: **(Required for `--action train`)** Path to the input corpus text file.
*   `--output PATH_OR_PREFIX`: (Optional for `--action train`) Path for saving output model files.
    *   If ends with a directory separator (`/` or `\`), it's treated as a directory. Files are saved inside with default names.
    *   If not (e.g., `./my_models/custom_bpe`), it's a prefix. Files named like `custom_bpe_bpe_model_lunaris.json`.
    *   Default: Creates/uses directory `./bpe_lunaris_model/`.
*   `--vocab-size N`: (Optional for `--action train`) Target vocabulary size. Default: `32000`.
*   `--mode LEVEL`: (Optional for `--action train`) Initial tokenization mode: `byte` or `word`. Default: `byte`.
*   `--model_path PATH`: **(Required for `--action tokenize`)** Path to the trained BPE model. Can be the directory containing `bpe_model_lunaris.json`, the `.json` file itself, or the prefix used during training.
*   `--input_text "TEXT"`: (Required for `--action tokenize` if `--input_file` is not used) Text string to tokenize.
*   `--input_file FILE_PATH`: (Required for `--action tokenize` if `--input_text` is not used) Path to a file whose content will be tokenized.
*   `--verbose`: (Optional) Enable verbose logging.
*   `-h`, `--help`: (Optional) Display the help message and exit.

### Example 1: Training a Byte-Level BPE Model

```bash
# Create corpus.txt first
# echo "hello world of BPE tokenizers" > corpus.txt
# echo "another line for the BPE processor" >> corpus.txt

./bpe_trainer/bpe_processor \
    --action train \
    --corpus ./corpus.txt \
    --output ./my_custom_bpe_model/ \
    --vocab-size 300 \
    --mode byte \
    --verbose
```
Output: Saves model files to `./my_custom_bpe_model/`.

### Example 2: Tokenizing Text with a Trained Model

```bash
./bpe_trainer/bpe_processor \
    --action tokenize \
    --model_path ./my_custom_bpe_model/ \
    --input_text "Hello BPE world!" \
    --verbose
```
Output (example, actual IDs will vary based on training):
```
[INFO] Loading BPE model from: ./my_custom_bpe_model/bpe_model_lunaris.json
[INFO]   Model BPE mode loaded: byte
[INFO]   Vocabulary loaded. Size: 280
[INFO]   Merges loaded. Count: 24
[INFO]   Found [UNK] token ID: 0
[INFO] BPE model loaded successfully.
[INFO] Tokenized input. Final tokens (10 total):
[INFO]   H -> ID 72
[INFO]   e -> ID 101
[INFO]   ll -> ID 260 
[INFO]   o -> ID 111
[INFO]     -> ID 0
[INFO]   B -> ID 66
[INFO]   P -> ID 80
[INFO]   E -> ID 69
[INFO]     -> ID 0
[INFO]   w -> ID 119
...
72 101 260 111 0 66 80 69 0 119 ... 
```

## Output Files (from Training - `--action train`)

1.  **`[prefix_]bpe_model_lunaris.json`**: Contains `vocabulary_map` (token string to ID), ordered `merges`, `bpe_config`, and training `stats`. **This is the primary file needed for tokenization.**
2.  **`[prefix_]vocabulary_lunaris.txt`**: Human-readable list of vocabulary tokens.
3.  **`[prefix_]merges_lunaris.txt`**: Human-readable list of ordered merge operations.

## How BPE Works (Briefly)
<!-- Your existing explanation is good, can be kept -->
1.  **Initialization:** Corpus is split into initial tokens (bytes or words).
2.  **Iteration:** Repeatedly find the most frequent adjacent pair, merge it into a new token, add to vocab, and update the corpus.
3.  **Termination:** Stops when target vocab size is reached or no more frequent pairs exist.

## Roadmap & Future Possibilities
*   **Implement BPE Decoder (`--action detokenize`):** Convert token IDs back to text. (Next major feature)
*   **Full Integration with Lunaris Codex `prepare_data.py`:** Allow `prepare_data.py` to natively use BPE models from this tool. (High priority)
*   **Enhanced Special Token Handling:** Strategies for `[UNK]`, `[PAD]`, `[BOS]`, `[EOS]`.
*   **Advanced Pre-tokenization Rules.**
*   **Performance Optimizations for very large scale training.**

## Contributing
Contributions are welcome! Please see the main Lunaris Codex [CONTRIBUTING.md](https://github.com/MeryylleA/lunariscodex/blob/main/CONTRIBUTING.md).