import pandas as pd
from utils import call_claude_llm


class ModelSelectionAgent:
    def summarize_dataframe(self, df: pd.DataFrame) -> str:
        lines = [
            f"shape: {df.shape}",
            f"columns: {list(df.columns)}",
            f"dtypes: {dict(df.dtypes)}",
            f"missing_values: {df.isnull().sum().to_dict()}",
        ]
        try:
            corr = df.select_dtypes(include=["number"]).corr().abs()
            if not corr.empty:
                top = []
                for i in range(len(corr.columns)):
                    for j in range(i + 1, len(corr.columns)):
                        top.append((corr.iloc[i, j], corr.columns[i], corr.columns[j]))
                top.sort(reverse=True)
                lines.append("top_correlations:")
                for val, c1, c2 in top[:3]:
                    lines.append(f"  - {c1} vs {c2}: {val:.3f}")
        except Exception:
            pass
        return "\n".join(lines)

    def decide_ml_model(self, use_case: str, df: pd.DataFrame, client) -> str:
        print("Deciding ML model with LLM...")
        summary = self.summarize_dataframe(df)
        prompt = f"""You are an expert machine learning engineer.

Dataset summary:
{summary}

User goal:
{use_case}

Based on the dataset structure and the user's goal:
1. Identify the ML task (Regression, Classification, Clustering, etc.)
2. Suggest the most suitable model(s)
3. Briefly explain why.

Return response in this exact format:

Task Type:
Target Variable:
Recommended Models:
Reasoning:"""

        response = call_claude_llm(client, prompt)
        print("=== Model Recommendation ===")
        print(response)
        return response
