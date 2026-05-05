import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.metrics import (mean_squared_error, r2_score, mean_absolute_error,
                             classification_report, accuracy_score,
                             precision_score, recall_score, f1_score)
from utils import call_claude_llm, execute_code


class ModelTrainingAgent:
    def train_and_evaluate_models(self, df: pd.DataFrame, ml_recommendation_text: str,
                                  dataset_summary: str, client):
        print("Generating model training and evaluation code using LLM...")

        llm_code_prompt = f"""You are an expert Python programmer specializing in machine learning with scikit-learn.

Dataset summary:
{dataset_summary}

ML task details and recommended models:
{ml_recommendation_text}

Generate a COMPLETE and SELF-CONTAINED Python code block:

IMPORTANT:
- DO NOT load or create any DataFrame. Variable `df` is already available.
- ALL imports at the top.
- Parse ml_recommendation_text to extract Task Type, Target Variable, Recommended Models.
- Output ONLY raw Python code. No markdown fences.

Steps:
1. Parse Task Type, Target Variable, Recommended Models from the text above.
2. Prepare X (drop target) and y (target column). Split 80/20 with random_state=42.
3. For each recommended model: instantiate, train, predict on test set.
   - 'Linear Regression': LinearRegression()
   - 'Ridge Regression': Ridge(alpha=1.0, random_state=42)
   - 'Lasso Regression': Lasso(alpha=0.1, random_state=42)
   - 'Support Vector Regressor': SVR(kernel='linear')
   - Use try/except for unknown model names.
4. Evaluate each model:
   - Regression: print MSE, RMSE, MAE, R2.
   - Classification: print accuracy, precision, recall, F1, classification_report.
5. Visualize:
   - Regression: scatter plot of actual vs predicted for each model.
   - Classification: confusion matrix heatmap per model."""

        model_code = call_claude_llm(client, llm_code_prompt)
        print("\n--- Executing LLM-generated model training code ---")
        execute_code(model_code, globals_dict={
            "df": df, "pd": pd, "np": np, "plt": plt, "sns": sns,
            "train_test_split": train_test_split,
            "LinearRegression": LinearRegression, "Ridge": Ridge, "Lasso": Lasso, "SVR": SVR,
            "mean_squared_error": mean_squared_error, "r2_score": r2_score,
            "mean_absolute_error": mean_absolute_error,
            "classification_report": classification_report, "accuracy_score": accuracy_score,
            "precision_score": precision_score, "recall_score": recall_score, "f1_score": f1_score,
        }, llm_client=client, context_for_fix=llm_code_prompt)
