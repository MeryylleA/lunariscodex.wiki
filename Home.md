# Welcome to the Lunaris Codex Wiki! 🌙

Hello and welcome! This wiki serves as the comprehensive documentation hub for the **Lunaris Codex** project. Whether you're a developer looking to train your own language models, a researcher experimenting with Transformer architectures, or simply curious about how modern AI models are built, you're in the right place.

Lunaris Codex is an open-source, PyTorch-based framework designed to provide a flexible, understandable, and powerful foundation for creating and training custom decoder-only Transformer models. It places a special emphasis on tasks like code generation and modeling technical language, offering a complete toolkit from data preparation to inference.

**Our Mission:**
To empower individuals and teams with the tools and knowledge to:
1.  Understand the intricacies of modern Transformer architectures.
2.  Efficiently prepare diverse datasets for language model training.
3.  Train or fine-tune models from scratch, even with limited resources, using techniques like LoRA.
4.  Create and utilize custom tokenizers tailored to specific needs.
5.  Foster a community around open experimentation, learning, and collaboration in AI.

---

## 🚀 Getting Started

If you're new to Lunaris Codex, these resources will help you get up and running quickly:

*   **[Main Project README](https://github.com/MeryylleA/lunariscodex/blob/main/README.md):** Start here for a general overview of the project, its key features, and quick installation instructions.
*   **Essential Tutorials:**
    *   **[[Training Your First Model]]**: A step-by-step guide to get your first Lunaris Codex model training. This is highly recommended for new users.
    *   **[[Using the Lunaris-Data Dataset]]**: Learn how to leverage the companion `Lunaris-Data` for high-quality code/tech model training.
    *   **[[Fine-tuning with LoRA]]**: A practical guide on using Low-Rank Adaptation for efficient model fine-tuning.

---

## 📖 Core Documentation Topics

Dive deeper into the specific components and capabilities of Lunaris Codex:

*   **Understanding the Model (`model.py`)**
    *   [[Core Transformer Architecture]]: A detailed explanation of the `LunarisCodex` model, its building blocks, attention mechanisms (including ALiBi and FlashAttention fallback), and other architectural components.
    *   [[Configuration (LunarisCodexConfig)]]: A guide to understanding and using the model configuration parameters.

*   **Data Preparation & Tokenization (`prepare_data.py` & C++ Tools)**
    *   [[Data Preparation Pipeline]]: Comprehensive instructions on using `prepare_data.py` to process various data sources (Hugging Face Hub datasets, local text files) into the efficient `.memmap` format required for training.
    *   [[Working with Different Data Sources]]: Specific examples and considerations for different input types and formats.
    *   [[Tokenization Details]]: Important notes on tokenizer handling, special tokens, and the role of tokenization in the Lunaris Codex pipeline.
    *   **C++ Data Utilities:**
        *   [[Utility: BPE Trainer]]: **(New!)** Learn how to use the `bpe_trainer` to create custom Byte Pair Encoding (BPE) tokenizers from your own corpora.
        *   [[Lunaris Text Cleaner]]: A guide to using the C++ tool for cleaning and normalizing raw text data before tokenization.
        *   [[Lunaris Data Analyzer]]: Instructions for using the C++ tool to inspect and validate `.memmap` dataset files.

*   **Training Your Model (`train.py`)**
    *   [[Training Script Overview]]: An overview of the `train.py` script, its features, and its role in the model development lifecycle.
    *   [[Command-Line Arguments for Training]]: A complete reference for all available training options and configurations.
    *   [[Checkpointing & Resuming]]: Detailed information on how training checkpoints are saved and how to resume training from a previous state.
    *   [[LoRA vs. Full Fine-tuning]]: Understanding how to configure and choose between these two training modes.

---

## 💡 Best Practices & Advanced Topics

*   [[Dataset and Training Guidelines]]: Crucial advice on dataset scale, data quality, hardware considerations, and tips for achieving good results when training or fine-tuning models.

---

## 🤝 Community & Contribution

Lunaris Codex is an open-source project driven by the community. We welcome and encourage contributions, questions, and discussions!

*   **[GitHub Discussions](https://github.com/MeryylleA/lunariscodex/discussions):** The primary forum for asking questions, sharing your projects and ideas, and engaging in general discussions about Lunaris Codex.
*   **[Reporting Issues](https://github.com/MeryylleA/lunariscodex/issues):** If you've found a bug, have a problem, or want to request a feature, please open an issue.
*   **[[Contributing Guidelines]]**: Learn how to contribute to the project (also see `CONTRIBUTING.md` in the main repository).
*   **[[Code of Conduct]]**: Our community standards (also see `CODE_OF_CONDUCT.md` in the main repository).
*   **[[Security Policy]]**: Information on how to report security vulnerabilities (also see `SECURITY.md` in the main repository).

---

We are excited to have you join us on this journey. Let's explore the fascinating world of language models and build amazing things together!

*The Lunaris Codex Team (Primarily @MeryylleA, with AI collaboration)*