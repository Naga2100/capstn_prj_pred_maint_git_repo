from pathlib import Path
import joblib
import pandas as pd
import mlflow
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, roc_auc_score
import numpy as np

# Load datasets
candidate_dirs = [Path("pred_maint_prj/model_building"), Path(".")]
data_dir = next((d for d in candidate_dirs if (d / "Xtrain.csv").exists()), None)
if data_dir is None:
    raise FileNotFoundError("Could not find splits.")

Xtrain = pd.read_csv(data_dir / "Xtrain.csv")
Xtest = pd.read_csv(data_dir / "Xtest.csv")
ytrain = pd.read_csv(data_dir / "ytrain.csv").squeeze("columns").astype(int)
ytest = pd.read_csv(data_dir / "ytest.csv").squeeze("columns").astype(int)

numeric_features = ["Engine rpm", "Lub oil pressure", "Fuel pressure", "Coolant pressure", "lub oil temp", "Coolant temp"]

# Class weight calculation for sample weighting in Gradient Boosting
pos_count = (ytrain == 1).sum()
neg_count = (ytrain == 0).sum()
class_weight = neg_count / max(pos_count, 1)
sample_weight_train = np.where(ytrain == 1, class_weight, 1.0)

preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    remainder="drop"
)

# Define our production champion Base Estimator
gb_model = GradientBoostingClassifier(random_state=42)
model_pipeline = make_pipeline(preprocessor, gb_model)

# Hyperparameter grid tuned for optimal Gradient Boosting boundaries
param_grid = {
    "gradientboostingclassifier__n_estimators": [150, 250],
    "gradientboostingclassifier__learning_rate": [0.05],
    "gradientboostingclassifier__max_depth": [3, 5],
    "gradientboostingclassifier__max_features": ["sqrt", None],
}

with mlflow.start_run(run_name="champion_production_gradient_boosting"):
    grid_search = GridSearchCV(
        model_pipeline,
        param_grid,
        cv=5,
        scoring="roc_auc",
        n_jobs=-1
    )
    grid_search.fit(Xtrain, ytrain, gradientboostingclassifier__sample_weight=sample_weight_train)

    best_model = grid_search.best_estimator_
    mlflow.log_params(grid_search.best_params_)

    # Evaluate custom threshold (0.45)
    classification_threshold = 0.45

    y_pred_test_proba = best_model.predict_proba(Xtest)[:, 1]
    y_pred_test = (y_pred_test_proba >= classification_threshold).astype(int)
    test_report = classification_report(ytest, y_pred_test, output_dict=True, zero_division=0)
    test_auc = roc_auc_score(ytest, y_pred_test_proba)

    mlflow.log_metrics({
        "test_accuracy": test_report["accuracy"],
        "test_precision": test_report["1"]["precision"],
        "test_recall": test_report["1"]["recall"],
        "test_f1-score": test_report["1"]["f1-score"],
        "test_roc_auc": test_auc
    })

model_path = "pred_maint_prj/deployment/engine_predictive_maint.joblib"
joblib.dump(best_model, model_path)
print(f"Champion Gradient Boosting Model successfully trained and saved to {model_path}")
