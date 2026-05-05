from utils import call_claude_llm


class ErrorFixingAgent:
    def fix_code(self, client, broken_code: str, error_message: str, context: str = "") -> str:
        print("\n--- Attempting to fix code with LLM ---")
        fix_prompt = f"""You are an expert Python programmer. Fix the broken code below.

Context:
{context}

Broken code:
```python
{broken_code}
```

Error:
```
{error_message}
```

Provide ONLY the corrected complete Python code. No markdown fences, no explanations."""

        fixed_code = call_claude_llm(client, fix_prompt)
        if fixed_code.startswith("```"):
            fixed_code = fixed_code.strip("`\n")
            if fixed_code.startswith("python"):
                fixed_code = fixed_code[len("python"):].lstrip()
        print("--- Fix received ---")
        return fixed_code
