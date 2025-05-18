# Tutorial: Training Your First Lunaris Codex Model

Welcome! This tutorial will guide you through the process of training a very small "toy" Lunaris Codex model from scratch on your local machine (CPU). The goal is to understand the end-to-end pipeline, from data preparation to launching a training run.

We'll be using a tiny custom dataset and a minimal model configuration for speed and simplicity.

## Prerequisites

1.  **Lunaris Codex Repository Cloned:** If you haven't already, clone the project:
    ```bash
    git clone https://github.com/MeryylleA/lunariscodex.git
    cd lunariscodex
    ```
2.  **Python Environment Setup:** Ensure you have Python 3.10+ and have created a virtual environment with the dependencies installed as per the main [README.md](https://github.com/MeryylleA/lunariscodex/blob/main/README.md#installation--setup).
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate  # Or relevant activation script for your shell
    pip install --upgrade pip
    pip install -r requirements.txt
    ```
3.  **(Optional but Recommended for C++ Utilities)** A C++17 compiler (like `g++`) if you plan to compile and use the C++ helper tools. This tutorial focuses on the Python pipeline.

## Step 1: Create a Tiny Dummy Dataset

Let's create a very small text file to serve as our training data. This will allow us to test the pipeline quickly.

1.  In the root of your `lunariscodex` directory, create a file named `toy_data.txt`.
2.  Add a few lines of simple text or code. For example:

    ```text
    # toy_data.txt
    def hello_lunaris():
        print("Hello from Lunaris Codex!")
    
    class SimpleCounter:
        count = 0
        def increment(self):
            self.count += 1
            return self.count
    
    # This is a small test dataset for Lunaris Codex.
    # We want to see if the model can learn simple patterns.
    # Training LLMs is fun!
    ```
    *You can add a few more distinct lines if you wish.*

## Step 2: Prepare the Data with `prepare_data.py`

Now, we'll use the `prepare_data.py` script to tokenize this dummy data and save it as a `.memmap` file. We'll use a small, publicly available tokenizer like `gpt2` for this quick test.

Open your terminal in the `lunariscodex` directory (with your venv activated) and run:

```bash
python prepare_data.py \
    --data_source_type text_file_lines \
    --dataset_name_or_path ./toy_data.txt \
    --tokenizer_name_or_path gpt2 \
    --max_length 64 \
    --output_path ./processed_data_toy/toy_train.memmap \
    --add_special_tokens \
    --max_examples 10 
    # We set max_examples high enough to process all lines in our small toy_data.txt
```

**Explanation of Arguments:**
*   `--data_source_type text_file_lines`: We're reading a local text file, one example per line.
*   `--dataset_name_or_path ./toy_data.txt`: Points to our dummy data file.
*   `--tokenizer_name_or_path gpt2`: Uses the standard `gpt2` tokenizer from Hugging Face Hub.
*   `--max_length 64`: Keeps sequences short for this toy example.
*   `--output_path ./processed_data_toy/toy_train.memmap`: Specifies where to save the processed data. The script will create the `processed_data_toy` directory if it doesn't exist.
*   `--add_special_tokens`: Instructs the tokenizer to add BOS/EOS tokens (if its config supports it).

After this script runs, you should have a `toy_train.memmap` file inside a `processed_data_toy` directory. The script will log how many sequences were processed. Let's say it processed **5** sequences for our `toy_data.txt`.

*(Optional: You can create a separate `toy_val_data.txt` with 1-2 different lines and run `prepare_data.py` again to create a `toy_val.memmap` if you want to test the validation loop. For this basic tutorial, we'll skip a separate validation set to keep it simple.)*

## Step 3: Configure and Run the Training (`train.py`)

Now, let's train a very small Lunaris Codex model on our `toy_train.memmap`.

Run the following command in your terminal (still in the `lunariscodex` root and venv activated):

```bash
python train.py \
    --memmap_file_train ./processed_data_toy/toy_train.memmap \
    --num_sequences_train 5 \ # IMPORTANT: Change '5' to the actual number of sequences prepare_data.py reported for toy_train.memmap
    --tokenizer_name_or_path gpt2 \
    --dataset_max_length 64 \
    --dataset_dtype int32 \
    --model_max_seq_len 64 \
    --vocab_size 50257 \ # Vocab size for GPT2 tokenizer (can be inferred, but explicit is fine for now)
    --d_model 32 \
    --n_layers 1 \
    --n_heads 2 \
    --batch_size 2 \
    --num_epochs 3 \
    --learning_rate 1e-3 \
    --device cpu \
    --checkpoint_dir ./checkpoints_toy_cpu \
    --log_interval 1 \
    --save_strategy epoch \
    --lora_rank 0 \ # Train the full (tiny) model, no LoRA for this first test
    --seed 42
```

**Explanation of Key Training Arguments:**
*   `--memmap_file_train`, `--num_sequences_train`: Point to your processed training data and specify its size. **Make sure `--num_sequences_train` matches the output of `prepare_data.py`**.
*   `--tokenizer_name_or_path gpt2`, `--dataset_max_length 64`: Must match what was used in `prepare_data.py`.
*   `--vocab_size 50257`: This is the vocabulary size for the `gpt2` tokenizer. The `train.py` script can also infer this if not provided, but being explicit is okay for a tutorial.
*   **Model Size (Very Small for CPU testing):**
    *   `--d_model 32`: Tiny hidden dimension.
    *   `--n_layers 1`: Only one Transformer block.
    *   `--n_heads 2`: Few attention heads.
*   `--batch_size 2`, `--num_epochs 3`: Small batch and few epochs for a quick run.
*   `--device cpu`: Forces training on CPU.
*   `--checkpoint_dir ./checkpoints_toy_cpu`: Where to save model checkpoints.
*   `--lora_rank 0`: Disables LoRA, meaning we are training all parameters of this tiny model.

**What to Expect:**
*   The script will initialize the tokenizer and dataset.
*   It will then initialize the very small Lunaris Codex model.
*   You'll see `tqdm` progress bars for each epoch and batch.
*   Metrics like loss, perplexity, and accuracy will be printed. Don't expect amazing numbers; the goal is to see them change and for the training to run without errors.
*   Checkpoints will be saved in the `./checkpoints_toy_cpu` directory at the end of each epoch (due to `--save_strategy epoch`).

## Step 4: Observing Output and Next Steps

After the training finishes (it should be very quick for this toy setup), you'll have:
*   Logs printed to your console showing the training progress.
*   Checkpoint files (e.g., `lunaris_codex_epoch-1_step-X.pt`, `best_model.pt`) in your `./checkpoints_toy_cpu` directory.

**Congratulations!** You've successfully run the entire data preparation and training pipeline for Lunaris Codex.

**Next Steps to Explore:**
*   Try training for more epochs.
*   Experiment with a slightly larger toy model (e.g., increase `d_model` or `n_layers`).
*   Prepare a small validation set and use the `--memmap_file_val` and `--num_sequences_val` arguments in `train.py` to see the validation loop in action.
*   Try training with LoRA by setting `--lora_rank` to a value like 4 or 8.
*   Inspect the generated `.memmap` file using the `lunaris_data_analyzer` C++ tool.
*   Clean your `toy_data.txt` using the `lunaris_text_cleaner` C++ tool before preparing it.
*   Dive into the [[Project Architecture]] and other wiki pages to understand the components in more detail.

This tutorial aimed to give you a quick, hands-on experience. The real power of Lunaris Codex comes when you apply it to larger, more meaningful datasets like [Lunaris-Data](https://huggingface.co/datasets/meryyllebr543/lunaris-data) or your own custom corpora!

Happy experimenting!