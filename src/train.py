from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier

from src import config
from src.data import load_dataset
from src.evaluation import (
    calculate_metrics,
    save_classification_report,
    save_evaluation_plots,
    save_json,
)
from src.model import build_search
from src.split import grouped_train_test_split


def run_training(database_path: Path | str = config.DATABASE_PATH) -> dict:
    X, y, groups = load_dataset(database_path)
    split = grouped_train_test_split(X, y, groups)

    search = build_search()
    search.fit(split.X_train, split.y_train, groups=split.groups_train)
    best_model = search.best_estimator_

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(split.X_train, split.y_train)

    best_metrics = calculate_metrics(best_model, split.X_test, split.y_test)
    baseline_metrics = calculate_metrics(baseline, split.X_test, split.y_test)

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.PLOT_DIR.mkdir(parents=True, exist_ok=True)

    cv_results = pd.DataFrame(search.cv_results_)
    cv_results = cv_results.sort_values("rank_test_score")
    cv_results.to_csv(config.GRID_RESULTS_PATH, index=False)

    comparison = pd.DataFrame(
        [
            {"model": "Majority-class baseline", "cv_f1": None, **baseline_metrics},
            {
                "model": type(best_model.named_steps["classifier"]).__name__,
                "cv_f1": float(search.best_score_),
                **best_metrics,
            },
        ]
    )
    comparison.to_csv(config.MODEL_COMPARISON_PATH, index=False)

    joblib.dump(best_model, config.BEST_MODEL_PATH)
    best_parameters = {
        name: type(value).__name__ if hasattr(value, "get_params") else value
        for name, value in search.best_params_.items()
    }
    metadata = {
        "model": type(best_model.named_steps["classifier"]).__name__,
        "target_column": config.TARGET_COLUMN,
        "positive_class": config.CLASS_NAMES[1],
        "positive_class_value": 1,
        "feature_columns": config.FEATURE_COLUMNS,
        "training_discovery_method": config.TRAINING_METHOD,
        "group_column": config.HOST_COLUMN,
        "cross_validation": "StratifiedGroupKFold",
        "cv_folds": config.N_SPLITS,
        "selection_metric": config.SCORING,
        "best_cv_f1": float(search.best_score_),
        "best_parameters": best_parameters,
        "random_state": config.RANDOM_STATE,
        "scikit_learn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
    }
    save_json(metadata, config.MODEL_METADATA_PATH)

    report = save_classification_report(
        best_model,
        split.X_test,
        split.y_test,
        config.CLASSIFICATION_REPORT_PATH,
    )
    save_evaluation_plots(best_model, split.X_test, split.y_test, config.PLOT_DIR)

    database_label = Path(database_path).resolve()
    try:
        database_label = database_label.relative_to(config.ROOT_DIR)
    except ValueError:
        pass

    results = {
        "dataset": {
            "database": str(database_label),
            "discovery_method": config.TRAINING_METHOD,
            "records": int(len(X)),
            "host_stars": int(groups.nunique()),
            "features": config.FEATURE_COLUMNS,
            "target_column": config.TARGET_COLUMN,
            "class_counts": {
                config.CLASS_NAMES[int(label)]: int(count)
                for label, count in y.value_counts().sort_index().items()
            },
        },
        "split": {
            "strategy": "StratifiedGroupKFold holdout; host stars kept together",
            "train_rows": int(len(split.X_train)),
            "test_rows": int(len(split.X_test)),
            "train_host_stars": int(split.groups_train.nunique()),
            "test_host_stars": int(split.groups_test.nunique()),
        },
        "model_selection": {
            "search": "GridSearchCV",
            "cv": "StratifiedGroupKFold",
            "cv_folds": config.N_SPLITS,
            "scoring": config.SCORING,
            "best_cv_f1": float(search.best_score_),
            "best_model": type(best_model.named_steps["classifier"]).__name__,
            "best_parameters": best_parameters,
            "candidate_fits": int(len(search.cv_results_["params"]) * config.N_SPLITS),
        },
        "held_out_test": {
            "majority_baseline": baseline_metrics,
            "tuned_model": best_metrics,
            "classification_report": report,
        },
    }
    save_json(results, config.METRICS_PATH)
    return results
