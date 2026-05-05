# Credit Card Fraud Detection - ML Pipeline Guide

## 📋 Table of Contents
1. [Quick Start](#quick-start)
2. [Pipeline Overview](#pipeline-overview)
3. [Learning Curves](#learning-curves)
4. [MLflow Integration](#mlflow-integration)
5. [DVC Integration](#dvc-integration)
6. [Running the Code](#running-the-code)
7. [Monitoring & Analysis](#monitoring--analysis)

---

## 🚀 Quick Start

### Option 1: Using the Runner Script (Recommended)

```bash
# Show quick start guide
python runner.py --quick

# Install dependencies
python runner.py --install

# Run the pipeline
dvc repro

# View results in MLflow
mlflow ui
# Then open: http://localhost:5000
```

### Option 2: Step-by-Step

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run entire pipeline
dvc repro

# 3. View MLflow dashboard
mlflow ui
```

---

## 📊 Pipeline Overview

```
INPUT: data/creditcard.csv
       ↓
   ┌─────────────────────────┐
   │  STAGE 1: process       │
   │  Data Processing        │
   │  • Scale Amount column  │
   │  • Split data 60/20/20  │
   │  • Apply SMOTE          │
   └─────────────────────────┘
       ↓
   ┌─────────────────────────┐
   │  STAGE 2: train         │
   │  Model Training         │
   │  • Optuna optimization  │
   │  • Train final model    │
   │  • Compute metrics      │
   │  • Log to MLflow        │
   └─────────────────────────┘
       ↓
   ┌─────────────────────────┐
   │  STAGE 3: plot          │
   │  Optuna Plots           │
   │  • Optimization history │
   │  • Parameter importance │
   └─────────────────────────┘
       ↓
   ┌─────────────────────────┐
   │  STAGE 4: learning_curves│
   │  Learning Curves        │
   │  • Training progression │
   │  • Overfitting analysis │
   │  • Trial distribution   │
   └─────────────────────────┘
```

---

## 📈 Learning Curves

### What are Learning Curves?

Learning curves show how your model's performance changes across different metrics and trials. They help you:
- Detect overfitting (train performance >> validation performance)
- Understand model convergence
- Identify when the model stops improving

### Generated Plots

The pipeline generates 3 main visualization files:

#### 1. **learning_curves_overview.png**
- Optuna trial progression
- Cumulative best F1 score
- Train/Validation/Test metrics comparison
- Detailed metrics summary box

#### 2. **overfitting_analysis.png**
- Train - Test score differences
- Train - Validation score differences
- Visual indicators: Green (good), Orange (acceptable), Red (potential overfitting)

#### 3. **trials_distribution.png**
- Histogram of trial results
- Trial-to-trial improvement analysis
- Shows convergence patterns

### Where to Find Plots

```
dvc-project/
├── plots/
│   ├── learning_curves_overview.png      ← Main learning curves
│   ├── overfitting_analysis.png          ← Overfitting detection
│   ├── trials_distribution.png           ← Trial statistics
│   ├── optimization_history.html         ← Optuna interactive plot
│   ├── parallel_coordinate.html          ← Parameter interactions
│   ├── param_importance.html             ← Feature importance
│   └── slice_plot.html                   ← Parameter exploration
```

### Interpreting Learning Curves

**Good Model (Low Overfitting):**
```
Train F1: 0.95  | Validation F1: 0.94  | Test F1: 0.93
Difference: < 5% ✓
```

**Potential Overfitting:**
```
Train F1: 0.98  | Validation F1: 0.91  | Test F1: 0.88
Difference: > 10% ⚠️
```

**Solutions for Overfitting:**
- Reduce `max_depth` in params.yaml
- Increase `min_samples_split` or `min_samples_leaf`
- Increase `n_trials` for better hyperparameter optimization

---

## 🔄 MLflow Integration

### What is MLflow?

MLflow is an open-source platform for managing ML lifecycles:
- **Tracking**: Experiments, parameters, metrics, artifacts
- **Projects**: Packaging ML workflows
- **Models**: Managing and deploying models
- **Registry**: Centralizing model management

### Starting MLflow UI

```bash
mlflow ui
```

Then open: **http://localhost:5000**

### What Gets Logged?

For each experiment run, MLflow logs:

#### Parameters
```json
{
  "n_estimators": 150,
  "max_depth": 25,
  "min_samples_split": 5,
  "min_samples_leaf": 2,
  "max_features": "sqrt",
  "optimizer": "Optuna",
  "n_trials": 5
}
```

#### Metrics (Train/Val/Test)
```json
{
  "train_accuracy": 0.9523,
  "train_precision": 0.9481,
  "train_recall": 0.9634,
  "train_f1_score": 0.9557,
  
  "val_accuracy": 0.9401,
  "val_precision": 0.9312,
  "val_recall": 0.9523,
  "val_f1_score": 0.9417,
  
  "test_accuracy": 0.9387,
  "test_precision": 0.9298,
  "test_recall": 0.9510,
  "test_f1_score": 0.9403
}
```

#### Artifacts
- `random_forest_model/` - Trained model (joblib format)
- Model can be loaded and used for predictions

### MLflow Features

| Feature | Purpose |
|---------|---------|
| **Experiments** | Group related runs together |
| **Compare** | Side-by-side parameter & metric comparison |
| **Plots** | Visualize metrics trends |
| **Artifacts** | Download trained models |
| **Parameters** | Track all hyperparameters |

---

## 📦 DVC Integration

### What is DVC?

DVC (Data Version Control) ensures:
- **Reproducibility**: Same data → same results
- **Efficiency**: Only re-run changed stages
- **Caching**: Avoid redundant computations
- **Data Tracking**: Version control for datasets

### Key DVC Commands

```bash
# Run entire pipeline (smart execution)
dvc repro

# Show pipeline structure
dvc dag

# Check pipeline status
dvc status

# View metrics
dvc metrics show

# Show all plots
dvc plots show

# Push data to remote storage
dvc push

# Pull data from remote storage
dvc pull
```

### Pipeline Configuration (dvc.yaml)

```yaml
stages:
  process:
    cmd: python src/process_data.py ...
    deps:
      - data/creditcard.csv
      - src/process_data.py
      - params.yaml
    params:
      - train.test_size
      - train.val_size
    outs:
      - data/processed

  train:
    cmd: python src/train_model.py ...
    deps:
      - data/processed
      - src/train_model.py
    metrics:
      - metrics.json
    outs:
      - models

  plot:
    cmd: python src/plot_optuna.py
    # ... dependencies and outputs

  learning_curves:
    cmd: python src/plot_learning_curves.py ...
    # ... dependencies and outputs
```

### Smart Re-execution

DVC automatically detects changes and only re-runs affected stages:

```bash
# Edit params.yaml to increase n_trials: 10

dvc repro

# DVC detects:
# ✓ process stage: No changes (data same)
# → SKIP (use cached result)
#
# ✓ train stage: n_trials changed
# → RE-RUN (train new model)
#
# ✓ plot & learning_curves: Dependencies changed
# → RE-RUN (regenerate visualizations)
```

---

## 🏃 Running the Code

### Method 1: Using Runner Script

```bash
# Show all options
python runner.py --help

# Install dependencies
python runner.py --install

# Quick start guide
python runner.py --quick

# Full workflow example
python runner.py --workflow

# Parameter tuning tips
python runner.py --tuning

# MLflow guide
python runner.py --mlflow

# DVC guide
python runner.py --dvc
```

### Method 2: Direct Commands

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run pipeline
dvc repro

# 3. View MLflow dashboard
mlflow ui

# 4. Check DVC status
dvc status

# 5. View metrics
cat metrics.json
```

### Method 3: Step-by-Step Manual Execution

```bash
# Process data
python src/process_data.py data/creditcard.csv params.yaml data/processed

# Train model
python src/train_model.py data/processed params.yaml models metrics.json

# Generate Optuna plots
python src/plot_optuna.py

# Generate learning curves
python src/plot_learning_curves.py metrics.json models/optuna_study.pkl plots
```

---

## 📊 Monitoring & Analysis

### View All Results

```bash
# 1. View metrics in terminal
cat metrics.json | python -m json.tool

# 2. View in MLflow dashboard
mlflow ui
# Open: http://localhost:5000

# 3. View plots
# Open in browser: plots/learning_curves_overview.png
#                  plots/overfitting_analysis.png
#                  plots/trials_distribution.png
```

### Metrics File Structure (metrics.json)

```json
{
    "training_metrics": {
        "accuracy": 0.9523,
        "precision": 0.9481,
        "recall": 0.9634,
        "f1_score": 0.9557
    },
    "validation_metrics": {
        "accuracy": 0.9401,
        "precision": 0.9312,
        "recall": 0.9523,
        "f1_score": 0.9417
    },
    "test_metrics": {
        "accuracy": 0.9387,
        "precision": 0.9298,
        "recall": 0.9510,
        "f1_score": 0.9403
    },
    "best_params": {
        "n_estimators": 150,
        "max_depth": 25,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "max_features": "sqrt"
    },
    "optuna_best_validation_f1": 0.9417
}
```

### Parameter Tuning Workflow

```
1. Edit params.yaml
   ├── Increase optuna.n_trials
   ├── Adjust model hyperparameters
   └── Modify data split ratios

2. Run dvc repro
   ├── Smart execution (only changed stages)
   └── New MLflow run created automatically

3. Compare in MLflow UI
   ├── View metrics side-by-side
   ├── Identify best configuration
   └── Download best model

4. Analyze learning curves
   ├── Check for overfitting
   ├── Verify convergence
   └── Decide next parameters
```

### Recommended Parameter Values

**For Quick Testing:**
```yaml
optuna:
  n_trials: 5
  timeout: 600  # 10 minutes
```

**For Good Results:**
```yaml
optuna:
  n_trials: 20
  timeout: 3600  # 1 hour
```

**For Best Results:**
```yaml
optuna:
  n_trials: 50
  timeout: 7200  # 2 hours
```

---

## 📁 Project Structure

```
dvc-project/
├── src/
│   ├── process_data.py          # Data processing & splitting
│   ├── train_model.py           # Model training & optimization
│   ├── plot_optuna.py           # Optuna visualization
│   └── plot_learning_curves.py  # Learning curves generation
├── data/
│   ├── creditcard.csv           # Raw data
│   └── processed/               # Processed data (train/val/test)
├── models/
│   ├── model.joblib             # Trained model
│   └── optuna_study.pkl         # Optuna optimization history
├── plots/
│   ├── learning_curves_overview.png
│   ├── overfitting_analysis.png
│   ├── trials_distribution.png
│   └── *.html                   # Interactive Optuna plots
├── mlruns/                      # MLflow tracking directory
├── params.yaml                  # Pipeline parameters
├── dvc.yaml                     # DVC pipeline configuration
├── metrics.json                 # Final metrics
├── requirements.txt             # Python dependencies
└── runner.py                    # Helper script with guides
```

---

## ✅ Checklist

- [ ] Install dependencies: `python runner.py --install`
- [ ] Run pipeline: `dvc repro`
- [ ] View MLflow: `mlflow ui` → http://localhost:5000
- [ ] Check metrics: `cat metrics.json`
- [ ] View plots: `plots/learning_curves_overview.png`
- [ ] Analyze results in MLflow dashboard
- [ ] Modify params.yaml for tuning
- [ ] Re-run: `dvc repro`
- [ ] Compare experiments in MLflow

---

## 🎯 Summary

This ML pipeline provides:

✅ **Data Processing**: Proper train/val/test split with SMOTE for imbalance  
✅ **Hyperparameter Optimization**: Optuna integration with validation set  
✅ **Metrics Tracking**: Train/Val/Test metrics for all models  
✅ **Experiment Management**: MLflow for tracking all runs  
✅ **Pipeline Management**: DVC for reproducibility and smart caching  
✅ **Visualization**: Learning curves and overfitting analysis  
✅ **Automation**: Complete end-to-end pipeline  

Run `python runner.py --workflow` to see a complete workflow example!
