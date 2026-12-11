# Feature Selection on the Heart Failure Prediction Dataset

A comparative machine learning pipeline applying filter, wrapper, and embedded feature selection techniques to the **Heart Failure Prediction Dataset** to identify key clinical predictors and evaluate model performance.

---

## Overview

High-dimensional or noisy clinical datasets can degrade model generalization and interpretability. This project investigates how reducing the feature space impacts predictive accuracy, training efficiency, and clinical explainability across multiple classification algorithms.

### Key Objectives
* Explore and preprocess clinical attributes from the Heart Failure Prediction Dataset.
* Benchmark multiple feature selection paradigms (Filter, Wrapper, and Embedded).
* Evaluate baseline models (all features) against reduced feature subsets using cross-validation.
* Identify the most influential clinical predictors of heart disease / mortality.

---

## Dataset

* **Source:** [Heart Failure Prediction Dataset (Kaggle / UCI)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)
* **Instances:** 918 patient records *(update if using the 299-row clinical records variant)*
* **Features:** 11 clinical predictors + 1 binary target (`HeartDisease`)

| Feature | Description | Type |
| :--- | :--- | :--- |
| `Age` | Age of the patient (years) | Numerical |
| `Sex` | Sex of the patient (`M` / `F`) | Categorical |
| `ChestPainType` | Chest pain type (`TA`, `ATA`, `NAP`, `ASY`) | Categorical |
| `RestingBP` | Resting blood pressure (mm Hg) | Numerical |
| `Cholesterol` | Serum cholesterol (mm/dl) | Numerical |
| `FastingBS` | Fasting blood sugar (`1`: > 120 mg/dl, `0`: otherwise) | Binary |
| `RestingECG` | Resting electrocardiogram results | Categorical |
| `MaxHR` | Maximum heart rate achieved | Numerical |
| `ExerciseAngina` | Exercise-induced angina (`Y` / `N`) | Categorical |
| `Oldpeak` | ST depression induced by exercise relative to rest | Numerical |
| `ST_Slope` | Slope of the peak exercise ST segment | Categorical |

---# AI-Project
"# AI-Project" 
"# AI-Project" 
