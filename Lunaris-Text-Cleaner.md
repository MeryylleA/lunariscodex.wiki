# Utility: Lunaris Text Cleaner (`lunaris_text_cleaner`)

The `lunaris_text_cleaner` is a C++ command-line utility for performing a variety of cleaning and normalization tasks on raw text files. It's designed to help prepare your text corpora before they are tokenized and used for training language models like Lunaris Codex.

This tool can process individual files or scan entire directories (recursively, with pattern matching) to apply cleaning rules consistently across your dataset.

## Key Features

*   Flexible input: single file or directory processing (with glob-like patterns and recursive search).
*   Whitespace normalization (trimming, reducing multiple spaces).
*   Optional removal of empty lines (post-normalization).
*   Optional case conversion (to lowercase).
*   Removal of common non-printable ASCII characters.
*   URL processing (removal or replacement with a placeholder).
*   Email processing (removal or replacement with a placeholder).
*   Exact duplicate line removal (applied after all other cleaning steps).
*   Replicates input directory structure for output files.
*   Reports total processing time and a summary of operations.
*   Configurable via command-line arguments.

## Detailed Documentation, Compilation, and Usage

For complete instructions on how to compile `lunaris_text_cleaner`, a full list of its command-line arguments, and usage examples, please refer to its dedicated **[README.md file in the repository](https://github.com/MeryylleA/lunariscodex/blob/main/text_cleaner/README.md)**.