import optuna
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier
from sentiment_analysis_model import SentimentModule
from src.utils.config import get_config
from src.utils.logger import get_logger
from src.utils.tracker import ExperimentTracker

logger = get_logger("HyperparameterTuning")

def tune_hyperparameters(n_trials: int = 10, sample_size: int = 5000):
    """Run Optuna study to optimize the Stacking Classifier hyperparameters."""
    config = get_config()
    tracker = ExperimentTracker()
    
    logger.info(f"Starting hyperparameter tuning study with {n_trials} trials...")
    
    # Initialize module and load a small subset for fast tuning
    module = SentimentModule(use_smote=False, use_transformer=False)
    module.combine_datasets(sample_size=sample_size)
    if module.df is not None and len(module.df) > sample_size:
        module.df = module.df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    module.preprocess()
    module.vectorize()

    
    X_train = module.X_train_tfidf
    y_train = module.y_train
    
    tracker.start_run(run_name=f"optuna_study_{n_trials}_trials")
    tracker.log_param("tuning_dataset_size", sample_size)
    tracker.log_param("optuna_n_trials", n_trials)
    
    def objective(trial):
        # Suggest hyperparameters
        lr_c = trial.suggest_float("lr_c", 1e-3, 100.0, log=True)
        lr_max_iter = trial.suggest_int("lr_max_iter", 500, 1500)
        nb_alpha = trial.suggest_float("nb_alpha", 1e-2, 2.0)
        svc_c = trial.suggest_float("svc_c", 1e-3, 10.0, log=True)
        
        # Build base models
        base_models = [
            ("logistic", LogisticRegression(
                max_iter=lr_max_iter, C=lr_c, class_weight="balanced"
            )),
            ("naive_bayes", MultinomialNB(alpha=nb_alpha))
        ]
        
        # Stacking architecture
        base_svm = LinearSVC(C=svc_c, max_iter=2000, class_weight="balanced")
        calibrated_svm = CalibratedClassifierCV(base_svm, cv=3)
        
        stack_cv = config.get("model.stacking.cv", 3)  # Use 3-fold inside stacking during tuning for speed
        
        model = StackingClassifier(
            estimators=base_models,
            final_estimator=calibrated_svm,
            passthrough=True, cv=stack_cv, n_jobs=-1
        )
        
        # Evaluate using Stratified 3-Fold Cross-Validation
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        
        return float(np.mean(scores))
        
    # Suppress optuna logging output to keep console logs clean
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_params
    best_val = study.best_value
    
    logger.info(f"Tuning study completed. Best Validation Accuracy: {best_val:.4f}")
    logger.info(f"Best parameters: {best_params}")
    
    # Log results to tracker
    tracker.log_metrics({f"best_val_accuracy": best_val})
    for k, v in best_params.items():
        tracker.log_param(f"best_{k}", v)
        
    tracker.end_run(status="FINISHED")
    return best_params, best_val

if __name__ == "__main__":
    tune_hyperparameters(n_trials=3, sample_size=1000)
