# Command-Line Arguments for Inference

This page documents the command-line arguments for `inference.py` (version 0.3.0), the script used to generate text with trained Lunaris Codex models. The script provides a rich, colorful command-line interface (CLI) powered by the `rich` library, supporting features like interactive mode, streaming generation, and syntax highlighting for code outputs. It is designed for both one-off text generation and interactive, conversational use cases.

For general project details, visit the [Home](https://github.com/MeryylleA/lunariscodex/wiki/Home) page.

## Overview

The `inference.py` script loads a trained Lunaris Codex model from a checkpoint and generates text based on a user-provided prompt. It supports extensive configuration through command-line arguments, allowing users to control generation parameters, output formatting, and execution modes. Key features include:

- **Rich CLI**: Formatted outputs, progress bars, and structured tables for model and generation parameters.
- **Interactive Mode**: Enables conversational prompting with commands like `/quit` and `/clear`.
- **Streaming Generation**: Displays tokens in real-time for long generations.
- **Syntax Highlighting**: Formats generated code with language-specific highlighting.
- **Performance Metrics**: Reports memory usage and tokens-per-second.
- **Flexible Output**: Supports saving output to plain text or markdown with metadata.

To see all available arguments, run:
```bash
python inference.py --help
```

## Command-Line Arguments

Below is a comprehensive list of all command-line arguments supported by `inference.py` v0.3.0, including their descriptions, default values, and usage examples.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--checkpoint_path` | String | **Required** | Path to the model checkpoint (`.pt` file). Must contain `config` and `model_state_dict` keys. Example: `./checkpoints/best_model.pt` |
| `--tokenizer_name_or_path` | String | None | Name or path to the tokenizer (e.g., `bigcode/starcoder`). If not specified, uses the tokenizer from the checkpoint's training arguments. |
| `--prompt` | String | `"USER: Write a Python function to sort a list.\nASSISTANT:"` | Input prompt for text generation. Ignored if `--prompt_file` is provided. Example: `"import pandas"` |
| `--prompt_file` | String | None | Path to a file containing the prompt (UTF-8 encoded). Overrides `--prompt`. Example: `./prompt.txt` |
| `--max_new_tokens` | Integer | 100 | Maximum number of new tokens to generate. Example: `50` |
| `--temperature` | Float | Model config (typically 0.7) | Sampling temperature for controlling randomness (lower is more deterministic). Overrides model config if set. Example: `0.2` |
| `--top_k` | Integer | Model config (typically 0) | Top-k filtering (samples from the top k most likely tokens). Set to 0 to disable. Overrides model config if set. Example: `50` |
| `--top_p` | Float | Model config (typically 0.9) | Nucleus (top-p) filtering (samples from tokens with cumulative probability > p). Set to 1.0 to disable. Overrides model config if set. Example: `0.95` |
| `--repetition_penalty` | Float | Model config (typically 1.0) | Penalty for repeating tokens (values > 1.0 discourage repetition). Overrides model config if set. Example: `2.0` |
| `--device` | String | `"cuda"` if available, else `"cpu"` | Device for inference (e.g., `cuda`, `cpu`). Example: `cpu` |
| `--seed` | Integer | None | Random seed for reproducible generation. Example: `42` |
| `--output_file` | String | None | Path to save generated text (plain text or markdown with `.md` extension). Markdown includes metadata (prompt, parameters, performance). Example: `output.md` |
| `--no_color` | Flag | False | Disables colored output in the console. Useful for environments without color support. Example: `--no_color` |
| `--interactive` | Flag | False | Enables interactive chat mode for continuous prompting. See [Interactive Mode](#interactive-mode) below. Example: `--interactive` |
| `--stream` | Flag | False | Enables streaming generation (real-time token output). Example: `--stream` |
| `--syntax_highlight` | String | `"python"` | Language for syntax highlighting of generated text (e.g., `python`, `javascript`). Example: `python` |

## Interactive Mode

When the `--interactive` flag is used, `inference.py` enters a conversational mode where users can input multiple prompts and interact with the model dynamically. The following commands are available within interactive mode:

- **`/quit`, `/exit`, `/q`**: Exits interactive mode.
- **`/clear`**: Clears the conversation history.
- **`/config`**: Displays current generation parameters (e.g., temperature, top-k).
- **`/help`**: Shows a help message with available commands.

In interactive mode, the script maintains a conversation history, appending each user input and model response to build context for subsequent generations. Responses are displayed with performance metrics (tokens per second) in a formatted panel.

**Example**:
```bash
python inference.py \
    --checkpoint_path ./checkpoints/best_model.pt \
    --tokenizer_name_or_path bigcode/starcoder \
    --device cpu \
    --interactive
```

## Usage Examples

Below are example commands demonstrating various use cases for `inference.py`.

### Basic Text Generation
Generate a Python function with default settings:
```bash
python inference.py \
    --checkpoint_path ./checkpoints/best_model.pt \
    --tokenizer_name_or_path bigcode/starcoder \
    --prompt "USER: Write a Python function that calculates factorial.\nASSISTANT:" \
    --max_new_tokens 100 \
    --temperature 0.7 \
    --syntax_highlight python
```

### Streaming Generation
Generate text with real-time token output and save to markdown:
```bash
python inference.py \
    --checkpoint_path ./checkpoints/best_model.pt \
    --tokenizer_name_or_path bigcode/starcoder \
    --prompt "import pandas" \
    --max_new_tokens 50 \
    --temperature 0.2 \
    --repetition_penalty 2.0 \
    --device cpu \
    --stream \
    --output_file output.md \
    --syntax_highlight python
```

### Interactive Mode
Start an interactive session:
```bash
python inference.py \
    --checkpoint_path ./checkpoints/best_model.pt \
    --tokenizer_name_or_path bigcode/starcoder \
    --device cpu \
    --interactive
```

### Using a Prompt File
Load a prompt from a file and use top-k/top-p filtering:
```bash
python inference.py \
    --checkpoint_path ./checkpoints/best_model.pt \
    --tokenizer_name_or_path bigcode/starcoder \
    --prompt_file ./prompt.txt \
    --max_new_tokens 200 \
    --temperature 0.8 \
    --top_k 50 \
    --top_p 0.95 \
    --seed 42 \
    --output_file output.txt
```

## Notes

- **Checkpoint Requirements**: The `--checkpoint_path` must point to a valid `.pt` file containing `config` and `model_state_dict` keys. The script validates the checkpoint before loading, checking file existence and size.
- **Tokenizer Fallback**: If `--tokenizer_name_or_path` is not provided, the script uses the tokenizer specified in the checkpoint's training arguments. Ensure the tokenizer is accessible (e.g., via Hugging Face Hub or a local path).
- **Generation Parameters**: Arguments like `--temperature`, `--top_k`, `--top_p`, and `--repetition_penalty` default to values in the model configuration if not specified. Check your checkpoint's `config` for these defaults.
- **Performance Metrics**: The script reports memory usage (via `psutil`) and tokens-per-second for both standard and streaming generation, aiding in performance monitoring.
- **Markdown Output**: Using `--output_file` with a `.md` extension saves the prompt, generated text, generation parameters, and performance metrics in a formatted markdown file, ideal for documentation.
- **Syntax Highlighting**: The `--syntax_highlight` argument supports languages recognized by the `rich` library's `Syntax` class (e.g., `python`, `javascript`, `html`). Use `text` for plain text output without highlighting.
- **Error Handling**: The script provides detailed error messages for invalid checkpoints, missing tokenizers, or file issues, using the `rich` library for clear, colorful logging.

## Dependencies

The `inference.py` script requires the following Python packages, as listed in the project's `requirements.txt`:
- `torch>=2.1.0`
- `transformers>=4.35.0`
- `rich>=13.0.0`
- `psutil>=5.9.0`

Ensure these are installed in your virtual environment:
```bash
pip install -r requirements.txt
```

For GPU support, ensure a compatible CUDA toolkit is installed, and consider installing `flash-attn` manually if using compatible NVIDIA GPUs (note: FlashAttention is disabled for ALiBi compatibility in Lunaris Codex).

## Troubleshooting

- **Checkpoint Errors**: If you encounter errors about missing keys or invalid checkpoints, verify that the `.pt` file contains `config` and `model_state_dict`. Check the file path and ensure it is not corrupted.
- **Tokenizer Issues**: Ensure the tokenizer specified by `--tokenizer_name_or_path` is accessible. For Hugging Face tokenizers, an internet connection may be required unless cached locally.
- **Memory Usage**: If running on CPU or low-memory GPUs, monitor the memory usage reported by the script. Consider reducing `--max_new_tokens` for large models.
- **Interactive Mode Interruptions**: Use `/quit` to exit interactive mode cleanly. If interrupted (e.g., via Ctrl+C), the script will prompt to use `/quit` for proper exit.

For additional support, refer to the [Project Wiki](https://github.com/MeryylleA/lunariscodex/wiki) or join the [Moon Cloud Services Discord](https://discord.gg/JNsfzEwMtC) (Lunaris Codex section).