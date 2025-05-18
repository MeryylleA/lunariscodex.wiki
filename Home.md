# Welcome to the Lunaris Codex Wiki! 🌙

Hello and welcome! This wiki serves as the comprehensive documentation hub for the **Lunaris Codex** project. Whether you're a developer looking to train your own language models, a researcher experimenting with Transformer architectures, or just curious about how LLMs are built, you're in the right place.

Lunaris Codex is an open-source, PyTorch-based toolkit designed to provide a flexible, understandable, and powerful foundation for creating and training custom decoder-only Transformer models, with a special focus on code generation and technical language tasks.

**Our Mission:**
To empower individuals and teams with the tools and knowledge to:
1.  Understand the intricacies of modern Transformer architectures.
2.  Prepare diverse datasets efficiently for LLM training.
3.  Train or fine-tune models 성능from scratch, even with limited resources, using techniques like LoRA.
4.  Foster a community around open experimentation and learning in AI.

---

## 🚀 Getting Started

If you're new to Lunaris Codex, we recommend starting here:

*   **[Main Project README](https://github.com/MeryylleA/lunariscodex/blob/main/README.md):** For a general overview, features, and quick installation instructions.
*   **Tutorials:**
    *   **[[Training Your First Model]]**: A step-by-step guide to get your first Lunaris Codex model training.
    *   **[[Using the Lunaris-Data Dataset]]**: Learn how to leverage the companion `Lunaris-Data` for high-quality code/tech model training.
    *   **[[Fine-tuning with LoRA]]**: A guide on using Low-Rank Adaptation for efficient model fine-tuning.

---

## 📖 Core Documentation

Dive deeper into the components of Lunaris Codex:

*   **Project Architecture & Model (`model.py`)**
    *   [[Core Transformer Architecture]]: Detailed explanation of the `LunarisMind` model, its blocks, attention mechanisms (ALiBi, FlashAttention fallback), and other components.
    *   [[Configuration (LunarisCodexConfig)]]: Understanding the model configuration parameters.
*   **Data Processing (`prepare_data.py`)**
    *   [[Data Preparation Pipeline]]: How to use `prepare_data.py` to process various data sources (Hugging Face Hub, local files) into the efficient `.memmap` format.
    *   [[Working with Different Data Sources]]: Specific examples for different input types.
    *   [[Tokenization Details]]: Notes on tokenizer handling and special tokens.
*   **Training Pipeline (`train.py`)**
    *   [[Training Script Overview]]: Understanding the `train.py` script and its capabilities.
    *   [[Command-Line Arguments for Training]]: A reference for all training options.
    *   [[Checkpointing & Resuming]]: How checkpoints are saved and how to resume training.
    *   [[LoRA vs. Full Fine-tuning]]: How to configure each mode.
*   **C++ Utilities**
    *   [[Lunaris Data Analyzer (`lunaris_data_analyzer`)]]: Guide to using the C++ tool for inspecting `.memmap` files.
    *   [[Lunaris Text Cleaner (`lunaris_text_cleaner`)]]: Guide to using the C++ tool for cleaning raw text data.
*   **Continuous Integration (CI)**
    *   [[CI Workflow with GitHub Actions]]: Understanding our automated testing pipeline.
*   **CodeQL Security Scanning**
    *   [[CodeQL Analysis Setup]]: How CodeQL is configured for static code analysis.

---

## 🤝 Community & Contribution

Lunaris Codex is an open-source project, and we welcome contributions and discussions!

*   **[GitHub Discussions](https://github.com/MeryylleA/lunariscodex/discussions):** The best place for questions, sharing ideas, showing off your projects, and general chat.
*   **[Reporting Issues](https://github.com/MeryylleA/lunariscodex/issues):** Found a bug or have a specific problem? Open an issue.
*   **[[Contributing Guidelines]]**: How to contribute to the project (also see `CONTRIBUTING.md` in the main repository).
*   **[[Code of Conduct]]**: Our community standards (also see `CODE_OF_CONDUCT.md`).
*   **[[Security Policy]]**: How to report security vulnerabilities (also see `SECURITY.md`).

---

We're excited to have you on this journey with us. Let's explore the fascinating world of language models together!

*The Lunaris Codex Team (and @MeryylleA)*