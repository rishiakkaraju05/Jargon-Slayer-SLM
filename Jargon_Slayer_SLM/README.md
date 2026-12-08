# Jargon Slayer SLM – Project Files

This folder contains the implementation files for the Jargon Slayer SLM project.

## Files and Folders

- `predict.py` – Script for running inference using the fine-tuned model.
- `requirements.txt` – Python dependencies required to run the project.
- `data/` – Dataset and annotation files used during the experiment.
- `results/` – Base model predictions, fine-tuned model predictions, and evaluation summary.
- `jargon_slayer_adapter/` – Saved LoRA adapter weights and configuration.

## Running the Model

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Then run:

```bash
python predict.py
```

A CUDA-compatible GPU is recommended for running the model with 4-bit quantization.

For the complete research explanation, training process, evaluation and project demonstration, refer to the main README in the repository root.

