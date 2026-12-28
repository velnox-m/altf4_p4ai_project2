from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config


def build_pipeline() -> Pipeline:
    """Create one preprocessing-and-classifier pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=3000, random_state=config.RANDOM_STATE)),
        ]
    )


def build_parameter_grid():
    logistic_regression = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        solver="liblinear",
        random_state=config.RANDOM_STATE,
    )
    random_forest = RandomForestClassifier(
        class_weight="balanced_subsample",
        random_state=config.RANDOM_STATE,
        n_jobs=1,
    )

    return [
        {
            "classifier": [logistic_regression],
            "classifier__C": [0.1, 1.0, 10.0],
        },
        {
            "classifier": [random_forest],
            "classifier__n_estimators": [100],
            "classifier__max_depth": [None, 10],
            "classifier__max_features": ["sqrt"],
        },
    ]


def build_search(cv_folds: int = config.N_SPLITS) -> GridSearchCV:
    cross_validation = StratifiedGroupKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=config.RANDOM_STATE,
    )
    return GridSearchCV(
        estimator=build_pipeline(),
        param_grid=build_parameter_grid(),
        scoring=config.SCORING,
        cv=cross_validation,
        refit=True,
        n_jobs=1,
        return_train_score=True,
        error_score="raise",
    )
