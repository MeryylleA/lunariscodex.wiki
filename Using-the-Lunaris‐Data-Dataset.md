# Tutorial: Using the Lunaris-Data Dataset with Lunaris Codex

The **[Lunaris-Data dataset](https://huggingface.co/datasets/meryyllebr543/lunaris-data)** is a high-quality collection of over 74,000 examples specifically curated for training advanced code generation and technical language models. It features diverse prompts and detailed outputs across various programming languages and technical domains.

This tutorial will guide you on how to use `prepare_data.py` to process the Lunaris-Data dataset (or a sample of it) from the Hugging Face Hub and then how to use the processed data with `train.py`.

## Prerequisites

1.  **Lunaris Codex Setup:** Ensure you have cloned the Lunaris Codex repository and set up your Python environment with all dependencies installed, as described in the [[Training Your First Model]] tutorial or the main project [README.md](https://github.com/MeryylleA/lunariscodex/blob/main/README.md).
2.  **Hugging Face Hub Authentication:**
    *   The Lunaris-Data dataset, like many high-quality resources, might be hosted in a way that requires you to be logged into your Hugging Face account, or you might need to accept terms on its dataset card.
    *   Ensure you have accepted any terms on the [Lunaris-Data dataset card](https://huggingface.co/datasets/meryyllebr543/lunaris-data).
    *   It's highly recommended to log in to the Hugging Face Hub via your terminal if you haven't already:
        ```bash
        pip install huggingface-hub # If not already installed
        huggingface-cli login 
        ```
        Follow the prompts to authenticate. This will allow `datasets` library to download the data smoothly.

## Step 1: Prepare a Sample of Lunaris-Data

Training on the full 74,000+ examples of Lunaris-Data can be resource-intensive. For this tutorial, we'll process a smaller sample (e.g., the first 1,000 examples) to demonstrate the workflow. You can adjust `--max_examples` to process more data later.

The Lunaris-Data dataset has a structured format with columns like `input` (the prompt) and `output` (the detailed response). We'll use `prepare_data.py`'s features to combine these into a single training instance.

**Command to prepare the data:**

```bash
python prepare_data.py \
    --data_source_type hf_dataset \
    --dataset_name_or_path meryyllebr543/lunaris-data \
    --hf_dataset_data_dir data \ # Specifies the 'data' subdirectory in the HF repo for Parquet files
    --hf_input_column input \
    --hf_target_column output \
    --hf_formatting_template "USER: {input}\nASSISTANT: {target}" \ # Customize this template as needed!
    --tokenizer_name_or_path bigcode/starcoder \ # Or your preferred tokenizer
    --max_length 1024 \ # Lunaris-Data examples can be long; adjust as needed
    --output_path ./processed_lunaris_data/train_sample_1k.memmap \
    --add_special_tokens \ # Recommended for decoder-only models
    --max_examples 1000 \
    --output_dtype int32 # Or int16 if your tokenizer's vocab size allows and you want to save space
```

**Explanation:**
*   `--dataset_name_or_path meryyllebr543/lunaris-data`: Points to your dataset on the Hub.
*   `--hf_dataset_data_dir data`: Crucial for datasets like Lunaris-Data where Parquet files are in a `data/` subdirectory on the Hub.
*   `--hf_input_column input` and `--hf_target_column output`: Specify which columns from your Parquet files to use.
*   `--hf_formatting_template "USER: {input}\nASSISTANT: {target}"`: This combines the input and output into a single string. The model will learn to generate the "ASSISTANT" part given the "USER" part. **Choosing a good template is important for instruction fine-tuning.** You might experiment with different formats (e.g., Alpaca, ChatML styles).
*   `--tokenizer_name_or_path bigcode/starcoder`: We're using StarCoder's tokenizer here. You can use any compatible tokenizer.
*   `--max_length 1024`: Many examples in Lunaris-Data are rich and long. 1024 is a common sequence length, but you might need to adjust based on your available memory/GPU during training. Examples longer than this will be truncated.
*   `--output_path ./processed_lunaris_data/train_sample_1k.memmap`: Saves the processed 1,000 examples.
*   `--add_special_tokens`: Important for the model to learn start and end of sequences.

After this script runs, you'll have `train_sample_1k.memmap` in `processed_lunaris_data/`. Note the number of sequences it reports as saved (should be 1000).

*(For a complete training run, you'd also want to prepare a validation split from Lunaris-Data. You could do this by using a different `--dataset_split` if your dataset on the Hub has one, or by processing a different range of examples from the "train" split and saving them to a separate `.memmap` file for validation.)*

## Step 2: Train Lunaris Codex on the Prepared Lunaris-Data Sample

Now, use `train.py` to train a (still relatively small for this tutorial) model on the 1,000 processed examples.

```bash
python train.py \
    --memmap_file_train ./processed_lunaris_data/train_sample_1k.memmap \
    --num_sequences_train 1000 \ # Match the number of examples processed
    --tokenizer_name_or_path bigcode/starcoder \
    --dataset_max_length 1024 \ # Must match max_length from prepare_data.py
    --dataset_dtype int32 \     # Must match output_dtype from prepare_data.py
    --model_max_seq_len 1024 \
    --vocab_size 49152 \        # For StarCoder tokenizer; can be inferred by train.py
    --d_model 256 \             # A slightly larger "small" model
    --n_layers 4 \
    --n_heads 4 \
    --batch_size 2 \            # Keep batch size small for CPU / limited VRAM
    --num_epochs 1 \            # Train for 1 epoch on the sample for this tutorial
    --learning_rate 5e-5 \
    --device cpu \              # Start with CPU; change to 'cuda' if you have a GPU
    --checkpoint_dir ./checkpoints_lunaris_data_sample \
    --log_interval 50 \
    --save_strategy epoch \
    --lora_rank 16 \            # Example: Using LoRA for fine-tuning
    --seed 42
    # --memmap_file_val <path_to_val_memmap> --num_sequences_val <count> # Add if you created a val set
```

**Key Considerations for Training with Lunaris-Data:**
*   **Model Size (`--d_model`, `--n_layers`, `--n_heads`):** The example above uses a small model (256 hidden dim, 4 layers, 4 heads). For the full Lunaris-Data, you'd want to train a larger model, which would require significant GPU resources.
*   **Sequence Length (`--dataset_max_length`, `--model_max_seq_len`):** 1024 is a good start. ALiBi allows for extrapolation, but training with longer sequences generally helps.
*   **Batch Size (`--batch_size`):** Adjust based on your available CPU RAM or GPU VRAM. For long sequences (1024), even small batch sizes can consume a lot of memory. Consider gradient accumulation if your per-device batch size must be very small.
*   **Device (`--device`):** Training on CPU will be very slow for 1024-length sequences, even with a small model and dataset. This example is primarily to show the workflow. For actual training on Lunaris-Data, a GPU is highly recommended.
*   **LoRA vs. Full Fine-tuning (`--lora_rank`):** Using LoRA (e.g., `--lora_rank 16`) can make fine-tuning more feasible on limited hardware. Set to `0` for full parameter training.

## Step 3: Monitor Training and Next Steps

The training script will output loss, perplexity, and accuracy. With a high-quality dataset like Lunaris-Data, even a small model trained for a short time on a sample might start to show a decreasing loss.

**Further Steps:**
*   Experiment with different `hf_formatting_template` strings in `prepare_data.py` to see how they affect model learning.
*   Process a larger portion (or all) of the Lunaris-Data dataset.
*   Train larger Lunaris Codex models if you have access to GPU resources.
*   Explore the [[Project Architecture]] and [[Training Pipeline]] wiki pages for deeper insights.
*   Once you have a trained model, update and use `inference.py` to generate code!

This tutorial demonstrates how to leverage the powerful combination of the Lunaris-Data dataset and the Lunaris Codex training pipeline. Happy model training!

---