"""
═══════════════════════════════════════════════════════════════════════════════
    CREDIT CARD FRAUD DETECTION - ML PIPELINE RUNNER
    
    This script provides instructions and helper functions to run the complete
    ML pipeline with MLflow and DVC integration.
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import subprocess
import sys

class bcolors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def print_section(title):
    """Print formatted section header"""
    print(f"\n{bcolors.HEADER}{bcolors.BOLD}{'='*80}{bcolors.ENDC}")
    print(f"{bcolors.HEADER}{bcolors.BOLD}{title:^80}{bcolors.ENDC}")
    print(f"{bcolors.HEADER}{bcolors.BOLD}{'='*80}{bcolors.ENDC}\n")

def print_step(step_num, description):
    """Print formatted step"""
    print(f"{bcolors.OKBLUE}{bcolors.BOLD}[STEP {step_num}]{bcolors.ENDC} {description}")

def print_command(cmd):
    """Print command to run"""
    print(f"{bcolors.OKCYAN}$ {cmd}{bcolors.ENDC}")

def print_success(msg):
    """Print success message"""
    print(f"{bcolors.OKGREEN}✓ {msg}{bcolors.ENDC}")

def print_warning(msg):
    """Print warning message"""
    print(f"{bcolors.WARNING}⚠ {msg}{bcolors.ENDC}")

def print_info(msg):
    """Print info message"""
    print(f"{bcolors.OKBLUE}ℹ {msg}{bcolors.ENDC}")

def run_command(cmd, description=""):
    """Run a shell command and handle errors"""
    if description:
        print_step(1, description)
    print_command(cmd)
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"{bcolors.FAIL}✗ Command failed with exit code {result.returncode}{bcolors.ENDC}")
        return False
    print_success("Command executed successfully")
    return True

def show_requirements():
    """Show required packages"""
    print_section("REQUIRED PACKAGES")
    
    requirements = [
        "pandas>=1.5.0",
        "numpy>=1.21.0",
        "scikit-learn>=1.2.0",
        "imbalanced-learn>=0.10.0",
        "mlflow>=2.0.0",
        "optuna>=3.0.0",
        "optuna[integration]>=3.0.0",
        "pyyaml>=6.0",
        "dvc>=3.0.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.12.0"
    ]
    
    for req in requirements:
        print(f"  • {req}")

def install_dependencies():
    """Install required dependencies"""
    print_section("INSTALLING DEPENDENCIES")
    
    print_info("Installing from requirements.txt...")
    print_command("pip install -r requirements.txt")
    os.system("pip install -r requirements.txt")
    
    print_info("Installing matplotlib and seaborn for learning curves...")
    print_command("pip install matplotlib seaborn")
    os.system("pip install matplotlib seaborn")

def show_pipeline_structure():
    """Show the pipeline structure"""
    print_section("PIPELINE STRUCTURE")
    
    pipeline = """
    INPUT DATA: data/creditcard.csv
         ↓
    ┌────────────────────────────────────────────┐
    │  STAGE 1: process                          │
    │  - Load data                               │
    │  - Scale Amount column                     │
    │  - Split: Train (60%) / Val (20%) / Test (20%)
    │  - Apply SMOTE to training set             │
    │  - Output: data/processed/                 │
    └────────────────────────────────────────────┘
         ↓
    ┌────────────────────────────────────────────┐
    │  STAGE 2: train                            │
    │  - Load processed data                     │
    │  - Hyperparameter optimization (Optuna)    │
    │    • Optimize on validation set            │
    │    • 5 trials (configurable)               │
    │  - Train final model on training set       │
    │  - Compute metrics for train/val/test      │
    │  - Log to MLflow                           │
    │  - Output:                                 │
    │    • models/model.joblib                   │
    │    • models/optuna_study.pkl               │
    │    • metrics.json                          │
    └────────────────────────────────────────────┘
         ↓
    ┌────────────────────────────────────────────┐
    │  STAGE 3: plot                             │
    │  - Plot Optuna optimization history        │
    │  - Output: plots/                          │
    └────────────────────────────────────────────┘
         ↓
    ┌────────────────────────────────────────────┐
    │  STAGE 4: learning_curves                  │
    │  - Generate learning curves                │
    │  - Create overfitting analysis plots       │
    │  - Output: plots/                          │
    └────────────────────────────────────────────┘
    """
    print(pipeline)

def show_quick_start():
    """Show quick start guide"""
    print_section("QUICK START GUIDE")
    
    print_step(1, "Run Full Pipeline with MLflow & DVC")
    print_command("dvc repro")
    print("""
    This will:
    • Run all pipeline stages in order
    • Track data with DVC
    • Log metrics to MLflow
    • Generate learning curves
    """)
    
    print_step(2, "View MLflow Dashboard")
    print_command("mlflow ui")
    print("""
    • Opens: http://localhost:5000
    • Explore all experiment runs
    • Compare metrics and parameters
    • Download models and artifacts
    """)
    
    print_step(3, "View DVC Pipeline Status")
    print_command("dvc dag")
    print("""
    Displays the dependency graph of all pipeline stages
    """)
    
    print_step(4, "Modify Hyperparameters and Re-run")
    print("""
    Edit params.yaml, then:
    """)
    print_command("dvc repro")
    print("""
    DVC will only re-run affected stages (smart caching)
    """)

def show_mlflow_guide():
    """Show MLflow usage guide"""
    print_section("MLflow GUIDE")
    
    print_info("What is MLflow?")
    print("""
    MLflow is an open-source platform for managing machine learning lifecycles.
    It tracks experiments, parameters, metrics, and models.
    """)
    
    print_info("Starting MLflow UI")
    print_command("mlflow ui")
    print("""
    • Launches web interface at http://localhost:5000
    • View all experiment runs
    • Compare metrics across runs
    • Visualize parameter effects
    • Download models
    """)
    
    print_info("Logged Information")
    print("""
    For each run, MLflow logs:
    
    PARAMETERS:
    • n_estimators, max_depth, min_samples_split, etc. (from Optuna)
    • optimizer: "Optuna"
    • n_trials: number of hyperparameter trials
    
    METRICS (Train/Val/Test):
    • accuracy, precision, recall, f1_score (for each set)
    • Logged separately: train_f1_score, val_f1_score, test_f1_score
    
    ARTIFACTS:
    • random_forest_model/ (trained model)
    • Saved as joblib file
    
    METRICS FILE (metrics.json):
    {
      "training_metrics": {...},
      "validation_metrics": {...},
      "test_metrics": {...},
      "best_params": {...},
      "optuna_best_validation_f1": ...
    }
    """)

def show_dvc_guide():
    """Show DVC usage guide"""
    print_section("DVC GUIDE")
    
    print_info("What is DVC?")
    print("""
    DVC (Data Version Control) is a tool for versioning data and ML models.
    It tracks data dependencies, caches pipeline stages, and ensures reproducibility.
    """)
    
    print_info("Common DVC Commands")
    
    commands = {
        "dvc repro": "Run entire pipeline (only re-runs changed stages)",
        "dvc dag": "Show pipeline dependency graph",
        "dvc status": "Check status of pipeline stages",
        "dvc plots show": "Visualize logged plots",
        "dvc metrics show": "Display metrics from metrics.json",
        "dvc data status": "Check data cache and storage",
        "dvc remote list": "List configured remote storage",
        "dvc push": "Upload data to remote storage",
        "dvc pull": "Download data from remote storage"
    }
    
    for cmd, desc in commands.items():
        print(f"\n  {bcolors.OKCYAN}{cmd}{bcolors.ENDC}")
        print(f"    → {desc}")

def show_dvc_yaml_structure():
    """Show dvc.yaml structure explanation"""
    print_section("DVC.YAML PIPELINE STRUCTURE")
    
    print("""
    stages:
      process:                    # Data processing stage
        cmd: python src/process_data.py ...
        deps:                     # Dependencies (inputs)
          - data/creditcard.csv
          - src/process_data.py
          - params.yaml
        params:                   # Parameters to track
          - train.test_size
          - train.val_size
          - train.random_state
          - preprocess.random_state
        outs:                     # Outputs to cache
          - data/processed:
              cache: true

      train:                      # Model training stage
        cmd: python src/train_model.py ...
        deps:
          - data/processed
          - src/train_model.py
          - params.yaml
        params:                   # All model hyperparams tracked
          - model.*
          - optuna.*
          - mlflow.*
        metrics:
          - metrics.json:         # Metrics file (not cached)
              cache: false
        outs:
          - models:
              cache: true

      plot:                       # Optuna plots
        cmd: python src/plot_optuna.py
        ...

      learning_curves:           # Learning curves plots
        cmd: python src/plot_learning_curves.py ...
        ...
    """)
    
    print_info("Parameter Tracking (params.yaml)")
    print("""
    DVC tracks changes to params.yaml and only re-runs stages
    when their parameters change. Edit params.yaml to:
    
    • Adjust train/val/test split sizes
    • Change number of Optuna trials
    • Modify model hyperparameters
    • Update MLflow experiment name
    """)

def show_workflow_example():
    """Show complete workflow example"""
    print_section("COMPLETE WORKFLOW EXAMPLE")
    
    workflow = """
    ┌─────────────────────────────────────────────────────────────────┐
    │                    SESSION WORKFLOW                             │
    └─────────────────────────────────────────────────────────────────┘
    
    1. PREPARE ENVIRONMENT
    ─────────────────────
    $ python runner.py --install
    
    2. RUN COMPLETE PIPELINE
    ───────────────────────
    $ dvc repro
    
      → Processes data (train/val/test split + SMOTE)
      → Runs hyperparameter optimization (Optuna)
      → Trains final model
      → Computes metrics for all three sets
      → Generates Optuna plots
      → Generates learning curves and overfitting analysis
      → Everything logged to MLflow
    
    3. MONITOR EXPERIMENT RUNS
    ──────────────────────────
    $ mlflow ui
    
      → Opens http://localhost:5000
      → Compare experiments
      → View metrics progression
      → Download models
    
    4. INSPECT RESULTS
    ──────────────────
    $ cat metrics.json                    # View metrics
    $ dvc metrics show                    # DVC metrics view
    $ dvc plots show                      # Show plots
    
    5. MODIFY AND RE-RUN
    ────────────────────
    Edit params.yaml (e.g., increase n_trials: 10)
    
    $ dvc repro
    
      → Only re-runs affected stages
      → train_model.py automatically re-runs (n_trials changed)
      → plot and learning_curves stages re-run
      → New MLflow run created automatically
      → Smart caching saves time
    
    6. COMPARE RUNS
    ───────────────
    $ mlflow ui
    
      → Compare side-by-side metrics
      → Analyze parameter effects
      → Track best configurations
    """
    print(workflow)

def show_parameter_tuning_tips():
    """Show tips for parameter tuning"""
    print_section("PARAMETER TUNING TIPS")
    
    tips = """
    OPTIMIZING HYPERPARAMETERS
    ──────────────────────────
    
    Edit params.yaml to adjust:
    
    1. OPTUNA TRIALS
       optuna:
         n_trials: 5          ← Increase for better optimization
         timeout: 3600        ← Max time per trial (seconds)
       
       Try: 10, 20, 50, 100 trials
       More trials = better model, longer runtime
    
    2. RANDOM FOREST HYPERPARAMETERS
       model:
         n_estimators: 100    ← Number of trees
         max_depth: 50        ← Tree depth limit
       
       Note: Optuna will search over these ranges:
       • n_estimators: 50-300 (step 50)
       • max_depth: 10-50 (step 5)
       • min_samples_split: 2-20
       • min_samples_leaf: 1-10
       • max_features: [sqrt, log2, None]
    
    3. DATA SPLIT
       train:
         test_size: 0.2       ← Keep at 0.2
         val_size: 0.25       ← 25% of 80% = 20% val set
         random_state: 42     ← For reproducibility
    
    4. WORKFLOW
       $ dvc repro             # Run pipeline
       $ mlflow ui             # Monitor
       $ dvc plots show        # View visualizations
       $ cat metrics.json      # Final metrics
    
    MONITORING OVERFITTING
    ─────────────────────
    
    After running, check metrics.json:
    
    Good model (low overfitting):
      train_f1: 0.95, val_f1: 0.94, test_f1: 0.93
      (differences < 5%)
    
    Possible overfitting:
      train_f1: 0.98, val_f1: 0.91, test_f1: 0.88
      (differences > 10%)
    
    If overfitting detected:
      • Reduce max_depth
      • Increase min_samples_split/min_samples_leaf
      • Increase n_trials for better regularization
      • Increase random_state seed diversity
    """
    print(tips)

def show_workflow_example():
    """Show complete workflow example"""
    workflow = """
    ┌─────────────────────────────────────────────────────────────────┐
    │                    SESSION WORKFLOW                             │
    └─────────────────────────────────────────────────────────────────┘

    1. PREPARE ENVIRONMENT
    ─────────────────────
    $ python runner.py --install

    2. RUN COMPLETE PIPELINE
    ───────────────────────
    $ dvc repro

      → Processes data (train/val/test split + SMOTE)
      → Runs hyperparameter optimization (Optuna)
      → Trains final model
      → Computes metrics for all three sets
      → Generates Optuna plots
      → Generates learning curves and overfitting analysis
      → Everything logged to MLflow

    3. START WEB INTERFACE
    ──────────────────────
    $ python run_web.py

      → Starts FastAPI backend (port 8000)
      → Starts Streamlit frontend (port 8501)
      → Opens browser automatically
      → Ready for fraud detection!

    4. MONITOR EXPERIMENT RUNS
    ──────────────────────────
    $ mlflow ui

      → Opens http://localhost:5000
      → Compare experiments
      → View metrics progression
      → Download models

    5. INSPECT RESULTS
    ──────────────────
    $ cat metrics.json                    # View metrics
    $ dvc metrics show                    # DVC metrics view
    $ dvc plots show                      # Show plots

    6. MODIFY AND RE-RUN
    ────────────────────
    Edit params.yaml (e.g., increase n_trials: 10)

    $ dvc repro

      → Only re-runs affected stages
      → train_model.py automatically re-runs (n_trials changed)
      → plot and learning_curves stages re-run
      → New MLflow run created automatically
      → Smart caching saves time

    7. COMPARE RUNS
    ───────────────
    $ mlflow ui

      → Compare side-by-side metrics
      → Analyze parameter effects
      → Track best configurations
    """
    print(workflow)

def main():
    """Main runner function"""
    if len(sys.argv) > 1:
        action = sys.argv[1].lower()
        
        if action == "--install":
            show_requirements()
            install_dependencies()
        
        elif action == "--quick":
            show_quick_start()
        
        elif action == "--mlflow":
            show_mlflow_guide()
        
        elif action == "--dvc":
            show_dvc_guide()
        
        elif action == "--pipeline":
            show_pipeline_structure()
        
        elif action == "--dvc-yaml":
            show_dvc_yaml_structure()
        
        elif action == "--workflow":
            show_workflow_example()
        
        elif action == "--tuning":
            show_parameter_tuning_tips()
        
        elif action == "--help":
            print_section("RUNNER HELP")
            print("""
    Usage: python runner.py [ACTION]
    
    ACTIONS:
    ──────────────────────────────────────────
    --install          Install dependencies
    --quick            Quick start guide
    --pipeline         Show pipeline structure
    --mlflow           MLflow usage guide
    --dvc              DVC usage guide
    --dvc-yaml         DVC.yaml explanation
    --workflow         Complete workflow example
    --tuning           Parameter tuning tips
    --all              Show all information
    --help             Show this message
    """)
        
        elif action == "--all":
            show_requirements()
            show_pipeline_structure()
            show_quick_start()
            show_mlflow_guide()
            show_dvc_guide()
            show_parameter_tuning_tips()
            show_workflow_example()
    
    else:
        # Default: Show comprehensive guide
        print_section("ML PIPELINE RUNNER - START HERE")
        
        print_info("This is a complete ML pipeline with MLflow and DVC integration")
        print()
        
        print_step(1, "Install Dependencies")
        print_command("python runner.py --install")
        print()
        
        print_step(2, "Run Complete Pipeline")
        print_command("dvc repro")
        print()
        
        print_step(3, "Launch MLflow Dashboard")
        print_command("mlflow ui")
        print()
        
        print_step(4, "Get More Information")
        print(f"""
    {bcolors.OKBLUE}python runner.py --quick{bcolors.ENDC}          Quick start guide
    {bcolors.OKBLUE}python runner.py --pipeline{bcolors.ENDC}       Pipeline structure
    {bcolors.OKBLUE}python runner.py --mlflow{bcolors.ENDC}         MLflow guide
    {bcolors.OKBLUE}python runner.py --dvc{bcolors.ENDC}            DVC guide
    {bcolors.OKBLUE}python runner.py --workflow{bcolors.ENDC}       Complete workflow
    {bcolors.OKBLUE}python runner.py --tuning{bcolors.ENDC}         Parameter tuning tips
    {bcolors.OKBLUE}python runner.py --all{bcolors.ENDC}            Show all information
    {bcolors.OKBLUE}python runner.py --help{bcolors.ENDC}           Help message
        """)
        
        print_section("NEXT STEPS")
        print(f"""
    1. Install dependencies:
       {bcolors.OKCYAN}python runner.py --install{bcolors.ENDC}
    
    2. Run the pipeline:
       {bcolors.OKCYAN}dvc repro{bcolors.ENDC}
    
    3. View MLflow dashboard:
       {bcolors.OKCYAN}mlflow ui{bcolors.ENDC}
       Then open: {bcolors.OKCYAN}http://localhost:5000{bcolors.ENDC}
    
    4. For more details:
       {bcolors.OKCYAN}python runner.py --workflow{bcolors.ENDC}
        """)

if __name__ == "__main__":
    main()
