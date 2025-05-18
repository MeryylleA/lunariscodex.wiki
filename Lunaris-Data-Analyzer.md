# Utility: Lunaris Data Analyzer (`lunaris_data_analyzer`)

The `lunaris_data_analyzer` is a C++ command-line utility designed to inspect, validate, and gather statistics from tokenized dataset files stored in the `.memmap` format. This format is used by Lunaris Codex's `prepare_data.py` script for efficient data loading during training.

This tool is particularly useful for:
*   Verifying the integrity and expected structure of your processed dataset files.
*   Understanding the distribution of tokens, including padding.
*   Quickly viewing raw token ID sequences for debugging or a sanity check.

It leverages memory-mapping (`mmap`) on Linux for efficient handling of potentially large dataset files.

## Key Features

*   File size validation against expected dimensions (number of sequences, max length, data type).
*   Memory-mapped file reading on Linux for performance.
*   Calculation of statistics: total tokens, padding token count and percentage, out-of-vocabulary token count (if `vocab_size` is provided), and frequency of top N most common tokens.
*   Display of initial token ID sequences.
*   Configurable via command-line arguments.

## Detailed Documentation, Compilation, and Usage

For complete instructions on how to compile `lunaris_data_analyzer`, a full list of its command-line arguments, and usage examples, please refer to its dedicated **[README.md file in the repository](https://github.com/MeryylleA/lunariscodex/blob/main/data_analyzer/README.md)**.