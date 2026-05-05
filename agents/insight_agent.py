import pandas as pd
from utils import call_claude_llm, execute_code


class InsightAgent:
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

    def analyze_dataframe_basic(self, df: pd.DataFrame):
        print("=== Basic DataFrame Analysis ===")
        print("shape:", df.shape)
        print("columns:", df.columns.tolist())
        print("dtypes:\n", df.dtypes)
        print("describe():\n", df.describe(include="all"))
        print("missing values:\n", df.isnull().sum())
        print("================================")

    def generate_and_execute_insights(self, df: pd.DataFrame, client):
        print("Generating insights using LLM...")
        summary = self.summarize_dataframe(df)
        prompt = f"""You are a data analyst.

Dataset summary:
{summary}

Write Python code using pandas that finds key insights, detects correlations, and prints important statistics.
The dataframe is already loaded as variable `df`. Do NOT load any dataset. Do NOT include markdown fences."""

        model_code = call_claude_llm(client, prompt)
        execute_code(model_code, globals_dict={"df": df}, llm_client=client, context_for_fix=prompt)
