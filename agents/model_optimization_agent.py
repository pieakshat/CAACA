import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV, KFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (mean_squared_error, r2_score, mean_absolute_error,
                             accuracy_score, precision_score, recall_score, f1_score)
from utils import call_claude_llm, execute_code


class ModelOptimizationAgent:
    def __init__(self):
        print("ModelOptimizationAgent initialized.")

    def tune_models(self, df: pd.DataFrame, ml_recommendation_text: str,
                    dataset_summary: str, client):
        print("Generating hyperparameter tuning code using LLM...")

        llm_tuning_code_prompt = f"""You are an expert Python programmer specializing in machine learning with scikit-learn.

Dataset summary:
{dataset_summary}

ML task details and recommended models:
{ml_recommendation_text}

Generate a COMPLETE and SELF-CONTAINED Python code block for hyperparameter tuning:

IMPORTANT:
- DO NOT load or create any DataFrame. Variable `df` is already available.
- ALL imports at the top.
- Parse ml_recommendation_text to extract Task Type, Target Variable, Recommended Models.
- Use RandomizedSearchCV with n_iter=10, cv=3.
- Output ONLY raw Python code. No markdown fences.

Steps:
1. Parse Task Type, Target Variable, Recommended Models from the text.
2. Prepare X and y. Split 80/20 with random_state=42.
3. For each recommended model:
   - Instantiate the base model.
   - Define param_distributions:
     - LinearRegression: skip RandomizedSearchCV, train directly.
     - Ridge/Lasso: alpha in np.logspace(-3, 2, 10).
     - SVR: kernel=['linear','rbf'], C=np.logspace(-1, 2, 5), gamma=['scale','auto'].
     - RandomForest/GradientBoosting: n_estimators, max_depth, min_samples_split.
   - Run RandomizedSearchCV, get best_estimator_ and best_params_.
   - Evaluate on test set (MSE/RMSE/MAE/R2 for regression; accuracy/F1 for classification).
   - Print results.
   - Track the overall best model by primary metric (R2 or F1).
4. Print final best model summary."""

        tuning_code = call_claude_llm(client, llm_tuning_code_prompt)
        print("\n--- Executing LLM-generated tuning code ---")
        result_globals = execute_code(tuning_code, globals_dict={
            "df": df, "pd": pd, "np": np,
            "train_test_split": train_test_split,
            "RandomizedSearchCV": RandomizedSearchCV, "KFold": KFold,
            "LinearRegression": LinearRegression, "Ridge": Ridge, "Lasso": Lasso, "SVR": SVR,
            "RandomForestRegressor": RandomForestRegressor,
            "GradientBoostingRegressor": GradientBoostingRegressor,
            "mean_squared_error": mean_squared_error, "r2_score": r2_score,
            "mean_absolute_error": mean_absolute_error,
            "accuracy_score": accuracy_score, "precision_score": precision_score,
            "recall_score": recall_score, "f1_score": f1_score,
        }, llm_client=client, context_for_fix=llm_tuning_code_prompt)

        if result_globals:
            # Try common variable names the LLM might use
            for name in ('best_model_overall', 'best_model', 'best_estimator', 'final_model', 'tuned_model'):
                if name in result_globals and hasattr(result_globals[name], 'predict'):
                    return result_globals[name]
            # Fallback: find any fitted sklearn-like object in globals
            for val in result_globals.values():
                if hasattr(val, 'predict') and hasattr(val, 'fit') and hasattr(val, 'get_params'):
                    return val
        return None
