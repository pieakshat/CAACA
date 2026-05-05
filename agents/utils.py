import pandas as pd
import anthropic
import time
import random


def call_claude_llm(client: anthropic.Anthropic, prompt: str, model: str = "claude-sonnet-4-6") -> str:
    max_total_attempts = 5
    current_attempt_count = 0
    consecutive_api_failures_current_model = 0
    consecutive_429_failures = 0
    current_model = model
    original_model = model
    backup_model = "claude-haiku-4-5-20251001"

    while current_attempt_count < max_total_attempts:
        current_attempt_count += 1
        print(f"Attempt {current_attempt_count}/{max_total_attempts} with model '{current_model}'...")

        try:
            response = client.messages.create(
                model=current_model,
                max_tokens=4096,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text

        except anthropic.RateLimitError as e:
            consecutive_api_failures_current_model += 1
            consecutive_429_failures += 1
            retry_delay = 30 * (2 ** (consecutive_429_failures - 1))
            print(f"Rate limited (429) on '{current_model}'. Retrying in {retry_delay}s...")
            time.sleep(retry_delay)

        except anthropic.APIStatusError as e:
            consecutive_api_failures_current_model += 1
            if e.status_code == 529:
                consecutive_429_failures = 0
                jitter_delay = 10 + random.uniform(0, 5)
                print(f"API overloaded (529) on '{current_model}'. Retrying in {jitter_delay:.1f}s...")
                time.sleep(jitter_delay)
            else:
                consecutive_429_failures = 0
                print(f"API error on '{current_model}': {e}. Retrying in 5s...")
                time.sleep(5)

        except Exception as e:
            print(f"Unexpected error: {e}. Aborting.")
            return ""

        if consecutive_api_failures_current_model >= 3 and current_model == original_model:
            print(f"Switching to backup model '{backup_model}'.")
            current_model = backup_model
            consecutive_api_failures_current_model = 0
            consecutive_429_failures = 0

    print(f"Failed after {max_total_attempts} attempts.")
    return ""


def execute_code(code: str, globals_dict: dict | None = None, llm_client=None, context_for_fix: str = ""):
    if not code or not code.strip():
        print("No code provided to execute.")
        return

    code_to_execute = code.strip()
    if code_to_execute.startswith("```"):
        code_to_execute = code_to_execute.strip("`\n")
        if code_to_execute.startswith("python"):
            code_to_execute = code_to_execute[len("python"):].lstrip()

    exec_globals = {"pd": pd}
    if globals_dict:
        exec_globals.update(globals_dict)

    max_fix_attempts = 3
    current_fix_attempt = 0

    while current_fix_attempt < max_fix_attempts:
        print(f"\n=== Executing generated code (attempt {current_fix_attempt + 1}/{max_fix_attempts}) ===")
        print(code_to_execute)
        print("=== Begin execution ===")

        try:
            exec(code_to_execute, exec_globals)
            print("=== Execution successful ===")
            return exec_globals

        except Exception as e:
            error_message = str(e)
            print(f"Execution error: {error_message}")
            current_fix_attempt += 1

            if current_fix_attempt < max_fix_attempts and llm_client:
                print("Attempting auto-fix...")
                from error_fixing_agent import ErrorFixingAgent  # lazy to avoid circular import
                fixed_code = ErrorFixingAgent().fix_code(llm_client, code_to_execute, error_message, context_for_fix)
                if fixed_code and fixed_code != code_to_execute:
                    code_to_execute = fixed_code
                    print("Retrying with fixed code.")
                else:
                    print("No new fix returned. Aborting.")
                    break
            else:
                print("Max fix attempts reached or no LLM client. Aborting.")
                break

    print("--- Execution failed after all attempts. ---")
