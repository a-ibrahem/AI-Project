# Genetic Algorithm Feature Selection for Decision Trees

This project uses a Genetic Algorithm (GA) to select a subset of features from the Heart Failure Prediction dataset and trains a Decision Tree classifier on the selected features.

## Overview

Each chromosome represents a binary feature mask. The fitness function balances Decision Tree cross-validation accuracy against feature reduction. The GA supports comparisons of selection, crossover, and mutation operators. The project also provides SelectKBest and Recursive Feature Elimination (RFE) baselines.

### Key Objectives

- Select useful clinical predictors for `HeartDisease` with a Genetic Algorithm.
- Compare selection, crossover, and mutation operators.
- Compare GA-selected features with SelectKBest and RFE baselines.
- Report cross-validation accuracy, test accuracy, and feature reduction.

## Dataset

The project uses the Heart Failure Prediction dataset (`heart.csv`), with `HeartDisease` as the target column. One-hot encoding is applied to categorical predictors before splitting the data into stratified training and test sets.

## Project structure

```text
data/heart.csv
source/
  preprocessing/       Data loading and EDA
  algorithms/          GA, operators, and baselines
    fitness_tuning/    Fitness function and alpha tuning
  evaluation/
  visualization/
tests/                 Pytest suite
scripts/main.py        Main baseline and GA entry point
results/               Generated CSV and plot outputs
```

## Installation

Create and activate a virtual environment, then install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

From the project root:

```powershell
python -m scripts.main
pytest
```

To run the tests from the test directory:

```powershell
cd tests
pytest
```

Alpha tuning writes `alpha_results.csv` and `alpha_tuning.png` into `results/`. EDA plots are saved to the same directory; plotting functions accept `show=True` to display figures interactively.
