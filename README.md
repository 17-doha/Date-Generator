# Date Generator

## Overview
This project focuses on generating synthetic dates (Day, Month, Year) that adhere strictly to specific categorical constraints: Day of the Week, Month, Leap Year status, and Decade. It implements and evaluates multiple generative architectures to compare their performance at satisfying these discrete, deterministic calendar conditions.

## Models Implemented
- **Autoregressive Date Predictor (RNN)**: Generates date tokens sequentially (e.g., Month → Year → Day) to condition future tokens on previously generated ones, exploiting the deterministic nature of calendars.
- **Conditional GAN (CGAN)**: A Generative Adversarial Network that uses adversarial training to generate tabular date embeddings.
- **Conditional VAE (CVAE)**: A Variational Autoencoder adapted for sequence/tabular generation using continuous latent spaces.
- **Discrete Diffusion (Absorbing State)**: A discrete score-matching diffusion model that corrupts sequences with a `MASK` token and learns to unmask them via a Seq-to-Seq Transformer architecture.

## Project Structure
- `model/`: Source code including data processing, model architectures, evaluation functions, and model weights.
  - `data_processing.py`: Prepares cyclical features and tokenizes raw dates.
  - `cgan.py`, `cvae.py`, `diffusion.py`, `date_predictor.py`: Generative model implementations.
  - `model_evaluation.py`: Condition-based accuracy evaluation and CLI inference pipeline.
  - `predict.py`: CLI script for generating predictions.
  - `*.pth`: Saved weights for the trained models.
- `notebooks/`: Jupyter notebooks used for exploration, training loops, and evaluation.
- `data/`: Contains raw text files (like `example_data.txt`), and processed `train`/`test` tensors.
- `test/`: Directory for unit tests and validation scripts.

## Installation
Ensure you have Python 3.8+ installed, then create the environment:
```bash
conda env create -f environment.yml
conda activate Assignment2_doha_hemdan_202200701
```

## Usage

### 1. Data Processing
First, process your raw dates into normalized features and tokens:
```bash
python model/data_processing.py
```

### 2. Evaluating a Model
You can evaluate a trained model's constraint-satisfaction accuracy on the test set:
```python
from model.model_evaluation import evaluate_model

# Evaluate the discrete diffusion model
evaluate_model("diffusion") 
```

### 3. Generating Predictions (Inference CLI)
To generate dates from a raw text file containing conditions (e.g., `[WED] [JAN] [False] [180]`), use the `predict.py` script. The default model is `diffusion`, but you can specify the model you want to use.

```bash
python model/predict.py -m diffusion -i data/raw/example_data.txt -o data/raw/test_output.txt
```
This will output a text file with the identical condition columns appended with the predicted date, as requested in the assignment requirements.
