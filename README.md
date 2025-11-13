# 🚀 Fine-Tuning Phi-2 with QLoRA for Dialogue Summarization

This repository contains a Jupyter Notebook (`finetune.ipynb`) that demonstrates how to fine-tune the `microsoft/phi-2` language model for the task of dialogue summarization. The fine-tuning process leverages the QLoRA (Quantized Low-Rank Adaptation) technique for memory-efficient training.

## ✨ Key Features

-   **Model**: Utilizes Microsoft's powerful and compact `phi-2` model.
-   **Technique**: Implements **QLoRA**, a Parameter-Efficient Fine-Tuning (PEFT) method, to fine-tune the model on consumer-grade hardware.
-   **Quantization**: Uses the `bitsandbytes` library for 4-bit quantization, significantly reducing the memory footprint.
-   **Frameworks**: Built with Hugging Face `transformers`, `peft`, `trl` (Transformer Reinforcement Learning), and `datasets`.
-   **Dataset**: Fine-tunes on the `knkarthick/dialogsum` dataset, which contains a collection of dialogues and their corresponding summaries.
-   **End-to-End**: Covers the entire workflow from loading the base model, preparing the dataset, training the adapter, and merging the adapter back into the model for a final, fine-tuned version.

## 📋 Requirements

All necessary Python packages are listed in the `requirements.txt` file.

-   `torch`
-   `transformers`
-   `datasets`
-   `peft`
-   `trl`
-   `bitsandbytes`
-   `accelerate`

## ⚙️ Setup & Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd <your-repo-name>
    ```

2.  **Install dependencies:**
    It's recommended to use a virtual environment.
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows, use `.venv\\Scripts\\activate`
    pip install -r requirements.txt
    ```

3.  **Log in to Hugging Face:**
    You will need a Hugging Face account and an access token to download the model.
    ```bash
    huggingface-cli login
    ```

## 🚀 How to Use

1.  **Launch Jupyter Notebook or Jupyter Lab:**
    ```bash
    jupyter lab
    ```

2.  **Open the notebook:**
    Open the `finetune.ipynb` file.

3.  **Run the cells:**
    Execute the cells in the notebook sequentially to perform the following steps:
    -   Load the base `phi-2` model and tokenizer.
    -   Prepare the `dialogsum` dataset with a custom prompt format.
    -   Configure the QLoRA and training arguments.
    -   Start the fine-tuning process using the `SFTTrainer`.
    -   Save the trained LoRA adapter.
    -   Merge the adapter with the base model to create a fully fine-tuned model.

## 📂 Notebook Structure

The notebook is organized into the following sections:

1.  **Setup**: Imports all necessary libraries.
2.  **Configuration**: Sets up the `BitsAndBytesConfig` for 4-bit quantization.
3.  **Model and Tokenizer**: Loads the `microsoft/phi-2` model and its tokenizer.
4.  **Dataset Preparation**: Loads the `dialogsum` dataset and formats it into a prompt-based structure.
5.  **PEFT Configuration**: Defines the `LoraConfig` for QLoRA, specifying target modules and hyperparameters.
6.  **Training Arguments**: Configures the `TrainingArguments` for the `SFTTrainer`.
7.  **Training**: Initializes and runs the `SFTTrainer` to start the fine-tuning process.
8.  **Save and Merge**: Saves the resulting LoRA adapter and demonstrates how to merge it with the original model to get a standalone, fine-tuned model.

## 📁 Output Files

After running the notebook, you will have the following artifacts inside the `phi2-dialogsum-qlora/` directory:

-   `final-adapter/`: The trained LoRA adapter files. This is the lightweight, portable result of the fine-tuning.
-   `final-merged-model/`: The full, standalone model created by merging the LoRA adapter with the base `phi-2` model. You can use this directory to load the model for inference with `AutoModelForCausalLM.from_pretrained(...)`.

---

