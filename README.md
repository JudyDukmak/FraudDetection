# Credit Card Fraud Detection MLOps Pipeline

An end-to-end Machine Learning and MLOps project for detecting fraudulent credit card transactions using a highly imbalanced real-world dataset. The project demonstrates the complete ML lifecycle, from data preprocessing and model optimization to experiment tracking, reproducible pipelines, and deployment.

## Project Overview

Credit card fraud detection is a binary classification problem where fraudulent transactions represent only **0.17%** of the data. This severe class imbalance makes accurate fraud detection challenging while maintaining a low false-positive rate.

This project builds a complete, reproducible machine learning pipeline that addresses these challenges using modern MLOps practices.

## Dataset

**Credit Card Fraud Detection Dataset**

* **Total transactions:** 284,807
* **Fraud cases:** 492 (~0.17%)
* **Features:**

  * V1–V28 (PCA-transformed features)
  * Time
  * Amount
* **Target**

  * 0 → Legitimate Transaction
  * 1 → Fraudulent Transaction

## Project Pipeline

### Data Preprocessing

* Train / Validation / Test split (60% / 20% / 20%)
* SMOTE oversampling applied only to the training set
* Feature preprocessing and scaling

### Model Development

* Random Forest Classifier
* Hyperparameter optimization using **Optuna**
* Bayesian optimization (TPE sampler)
* Threshold tuning based on validation F1-score

### Experiment Tracking

* MLflow

  * Parameters
  * Metrics
  * Model artifacts
  * Experiment comparison

### Reproducible Pipeline

* DVC pipeline for:

  * Data preprocessing
  * Model training
  * Evaluation
  * Visualization

### Deployment

* **FastAPI** REST API for model inference
* **Streamlit** dashboard for interactive fraud prediction

## Results

| Metric    | Test Score |
| --------- | ---------: |
| Accuracy  | **99.94%** |
| Precision | **83.33%** |
| Recall    | **81.60%** |
| F1-score  | **82.83%** |

## Technologies

* Python
* Scikit-learn
* Random Forest
* Optuna
* MLflow
* DVC
* FastAPI
* Streamlit
* Pandas
* NumPy
* Matplotlib

## Repository Structure

```text
├── data/
├── notebooks/
├── src/
├── models/
├── reports/
├── mlruns/
├── dvc.yaml
├── app.py
├── api.py
├── requirements.txt
└── README.md
```

## Key Features

* End-to-end machine learning pipeline
* Class imbalance handling using SMOTE
* Automated hyperparameter optimization
* Experiment tracking with MLflow
* Reproducible workflows using DVC
* FastAPI prediction service
* Streamlit web interface
* Modular and scalable project structure

## Future Improvements

* Evaluate gradient boosting models (XGBoost, LightGBM, CatBoost)
* Explore deep learning approaches for fraud detection
* Deploy the application to a cloud platform
* Implement real-time streaming inference
