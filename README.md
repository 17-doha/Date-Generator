# Date Generator

## Overview
This project focuses on generating synthetic dates (Day, Month, Year) that adhere strictly to specific categorical constraints: Day of the Week, Month, Leap Year status, and Decade. It implements and evaluates multiple generative architectures to compare their performance at satisfying these discrete, deterministic calendar conditions.

## Models Implemented
- **Autoregressive Date Predictor (RNN)**: Generates date tokens sequentially (e.g., Month → Year → Day) to condition future tokens on previously generated ones, exploiting the deterministic nature of calendars.
- **Conditional GAN (CGAN)**: A Generative Adversarial Network that uses adversarial training to generate tabular date embeddings.
- **Conditional VAE (CVAE)**: A Variational Autoencoder adapted for sequence/tabular generation using continuous latent spaces.
- **Discrete Diffusion (Absorbing State)**: A discrete score-matching diffusion model that corrupts sequences with a `MASK` token and learns to unmask them via a Seq-to-Seq Transformer architecture.

## Project Structure
- `src/`: Source code including data processing, model architectures, and evaluation functions.
  - `data_processing.py`: Prepares cyclical features and tokenizes raw dates.
  - `cgan.py`, `cvae.py`, `diffusion.py`, `date_predictor.py`: Generative model implementations.
  - `model_evaluation.py`: Condition-based accuracy evaluation and CLI inference pipeline.
- `notebooks/`: Jupyter notebooks used for exploration, training loops, and evaluation.
- `data/`: Contains raw text files (like `example_input.txt`), and processed `train`/`test` tensors.
- `models/`: Saved `.pth` weights for the trained models.
- `test/`: Directory for unit tests and validation scripts.

## Installation
Ensure you have Python 3.8+ installed, then install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Data Processing
First, process your raw dates into normalized features and tokens:
```bash
python src/data_processing.py
```

### 2. Evaluating a Model
You can evaluate a trained model's constraint-satisfaction accuracy on the test set:
```python
from model_evaluation import evaluate_model

# Evaluate the discrete diffusion model
evaluate_model("diffusion") 
```

### 3. Generating Predictions
To generate dates from a raw text file containing conditions (e.g., `[WED] [JAN] [False] [180]`):
```python
from model_evaluation import generate_predictions

generate_predictions(
    model_name="date_predictor",
    input_file_path="data/raw/example_input.txt"
)
```
This will output a `..._predictions.txt` file and print the condition-satisfaction accuracy for the newly generated dates.
