# Deepfake Detection Mini Project

This repository demonstrates a deepfake detection pipeline using frame-level image data and frequency-domain features (FFT).

## Project Overview

- `src/` contains the core Python modules: dataset loading, preprocessing, FFT extraction, model definition, and training.
- `data/raw/` stores original video files.
- `data/processed/` stores extracted frames from videos, organized by label and video folder.
- `notebooks/training.ipynb` contains the end-to-end workflow for dataset preparation, training, inference, visualization, and evaluation.
- `outputs/` contains trained model weights and results artifacts.

## What this project does

1. Extracts frames from face videos.
2. Computes FFT-based frequency features from each frame.
3. Trains a ResNet50 + Transformer model on real vs. fake frame sequences.
4. Performs inference on processed frame folders.
5. Visualizes selected frames and FFT maps.
6. Evaluates the model across processed real/fake samples.

## Setup

1. Create a Python environment and install dependencies:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. If using a Conda environment:

```powershell
conda create -n deepfake_env python=3.11 -y
conda activate deepfake_env
pip install -r requirements.txt
```

## Usage

### Data preparation

Run the notebook cell that creates the subset and extracts frames into `data/processed/`.

### Training

Use `src/train.py` or the notebook training section to train the model and save weights to `outputs/models/`.

### Inference

The notebook contains inference code that loads processed frame folders, predicts fake/real labels, and visualizes the selected frames and FFT outputs.

### Evaluation

A notebook cell now evaluates multiple processed folders and reports overall accuracy for both `real` and `fake` samples.

## Notes

- The temporary `data/subset/` folder and Python cache files are removed from the repository.
- The main focus is on a compact and reproducible deepfake detection pipeline, not on final production deployment.
- For better results, use more evaluation samples and save FFT preprocessing if inference speed needs improvement.

## Repository Structure

```
README.md
requirements.txt
src/
  dataset.py
  preprocessing.py
  fft.py
  model.py
  train.py
notebooks/
  training.ipynb
data/
  raw/
  processed/
outputs/
  models/
```
