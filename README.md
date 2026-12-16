# MultiLanguageSentimentClassifier
This repository contains a multi-language sentiment classifier built using a fine-tuned causal language model with LoRA (Low-Rank Adaptation) and 8-bit quantization for efficiency. The model is capable of analyzing sentiment in various Indian languages.

**Features**
- Uses transformers for natural language processing
- LoRA fine-tuning for efficient adaptation
- 8-bit quantization to reduce memory usage
- Supports multiple Indian languages
- Instruction-based prompts for sentiment classification

**Installation**

Use Python 3.11 or newer. Install the required dependencies:

- pip install --upgrade pip
- pip install torch torchvision torchaudio
- pip install transformers accelerate bitsandbytes
- pip install git+https://github.com/huggingface/peft.git

Run the local validation tests with `python -m unittest discover -s tests -v`. This repository does not use GitHub Actions.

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

For later prediction runs, reuse a saved adapter without training. Put unlabeled rows in a CSV with `ID` and `sentence` columns, then run:

```bash
python PredictSentiment.py \
  --test-csv new-unlabeled-rows.csv \
  --base-model MODEL_ID_OR_LOCAL_PATH \
  --adapter-dir lora_output/checkpoint-N \
  --output-csv predictions.csv
```

`--output-csv` is optional and defaults to `output.csv`. The inference command validates only the test CSV's `ID` and `sentence` columns; it does not need a training CSV. It preserves IDs as text, loads the base model in 8-bit mode, attaches the saved adapter, and generates labels greedily. The output columns are `ID` and `label`.

**Model Checkpoints**

Hugging Face Trainer writes checkpoints under `lora_output/`. Training selects the checkpoint with the lowest validation loss (`eval_loss`), and its path is recorded in `lora_output/checkpoint-N/trainer_state.json` as `best_model_checkpoint`. Use that checkpoint directory as `--adapter-dir` for inference; it contains the PEFT adapter files saved by Trainer. For example, if the recorded path is `lora_output/checkpoint-1200`, pass `--adapter-dir lora_output/checkpoint-1200`. Checkpoint numbers depend on the run, so read the recorded best path instead of assuming the largest number is best. The training command itself continues to load the best checkpoint and predict on its supplied test CSV. The script does not merge the adapter into a standalone base model.


**Results & Performance**
- Evaluates validation loss to track performance.
- Uses greedy decoding (`do_sample=False`) for deterministic predictions.
- Extracts sentiment from generated text to ensure classification outputs "Positive" or "Negative".


**Contributions**

Contributions are welcome! Feel free to open issues or submit pull requests.
