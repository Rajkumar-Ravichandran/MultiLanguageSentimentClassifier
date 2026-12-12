# MultiLanguageSentimentClassifier
This repository contains a multi-language sentiment classifier built using a fine-tuned causal language model with LoRA (Low-Rank Adaptation) and 8-bit quantization for efficiency. The model is capable of analyzing sentiment in various Indian languages.

**Features**
- Uses transformers for natural language processing
- LoRA fine-tuning for efficient adaptation
- 8-bit quantization to reduce memory usage
- Supports multiple Indian languages
- Instruction-based prompts for sentiment classification

**Installation**

Use Python 3.11 or newer. The CI suite checks Python 3.11 (the supported minimum), 3.14, and 3.15. Then install the required dependencies:

- pip install --upgrade pip
- pip install torch torchvision torchaudio
- pip install transformers accelerate bitsandbytes
- pip install git+https://github.com/huggingface/peft.git

**Dataset**

The model requires a labeled dataset in CSV format with the following structure in Indian languages (but technically any language is fine):

ID,sentence,label
1,"This is a great product!",Positive
2,"I hated the experience.",Negative

The CSV files are passed to the script with `--train-csv` and `--test-csv`. The training file needs `ID`, `sentence`, and `label` columns; the test file needs `ID` and `sentence`. Training data must contain at least six rows and at least two examples for each label so the stratified 20% validation split can include both classes.

**Training and prediction**
- The script validates both CSV files before loading the model.
- It splits the labeled training CSV into stratified training and validation sets.
- It tokenizes inputs within a 256-token budget, truncating long prompts while preserving the full sentiment answer; it then applies LoRA fine-tuning to the selected causal language model and trains with Hugging Face Trainer.
- The validation set selects the best checkpoint. After training, the script generates deterministic predictions for rows in the supplied test CSV.
- Run the complete training and prediction pipeline explicitly:

```bash
python SentimentClassifier.py --train-csv train.csv --test-csv test.csv --model-name MODEL_ID_OR_LOCAL_PATH
```

Predictions are written to `output.csv` by default; set `--output-csv` to change the path. Importing the module does not start training.


**Predictions**

This command always fine-tunes the model before generating predictions; the repository does not currently provide a separate inference-only command. Put new unlabeled rows in a test CSV with `ID` and `sentence` columns and pass it with `--test-csv`. The output contains `ID` and the parsed `Positive` or `Negative` label.

**Model Checkpoints**

Hugging Face Trainer writes checkpoints under `lora_output/`. The best checkpoint is selected by validation loss and loaded before test predictions are generated. The script writes predictions to `output.csv` by default; it does not merge the LoRA adapter into a standalone base model.


**Results & Performance**
- Evaluates validation loss to track performance.
- Uses greedy decoding (`do_sample=False`) for deterministic predictions.
- Extracts sentiment from generated text to ensure classification outputs "Positive" or "Negative".


**Contributions**

Contributions are welcome! Feel free to open issues or submit pull requests.
