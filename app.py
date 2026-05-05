import os
import sys

AGENTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agents")
sys.path.insert(0, AGENTS_DIR)

import matplotlib
matplotlib.use("Agg")

from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import anthropic
import asyncio
import json
import io
import base64
import tempfile
import uuid
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

jobs: dict[str, asyncio.Queue] = {}
model_files: dict[str, str] = {}       # job_id -> pkl path
pipeline_meta: dict[str, dict] = {}    # job_id -> {preprocessor, columns, dtypes, unique_values, target}
executor = ThreadPoolExecutor(max_workers=2)


@app.get("/")
async def index():
    return HTMLResponse(Path("static/index.html").read_text())


@app.post("/run")
async def run(
    file: UploadFile,
    intent: str = Form(...),
    api_key: str = Form(...),
):
    job_id = str(uuid.uuid4())
    queue: asyncio.Queue = asyncio.Queue()
    jobs[job_id] = queue
    loop = asyncio.get_event_loop()
    csv_bytes = await file.read()
    loop.run_in_executor(executor, pipeline_task, job_id, csv_bytes, intent, api_key, queue, loop)
    return {"job_id": job_id}


@app.get("/stream/{job_id}")
async def stream(job_id: str):
    queue = jobs.get(job_id)
    if not queue:
        return HTMLResponse("Not found", status_code=404)

    async def gen():
        while True:
            event = await queue.get()
            yield f"data: {json.dumps(event)}\n\n"
            if event["type"] in ("done", "error"):
                break
        jobs.pop(job_id, None)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    })


@app.get("/download/{job_id}")
async def download(job_id: str):
    path = model_files.get(job_id)
    if not path or not os.path.exists(path):
        return HTMLResponse("Model not found", status_code=404)
    return FileResponse(path, filename="best_model.pkl", media_type="application/octet-stream")


@app.get("/meta/{job_id}")
async def meta(job_id: str):
    m = pipeline_meta.get(job_id)
    if not m:
        return HTMLResponse("Not found", status_code=404)
    return {
        "columns": m["columns"],
        "dtypes": m["dtypes"],
        "unique_values": m["unique_values"],
        "target": m["target"],
    }


@app.post("/predict/{job_id}")
async def predict(job_id: str, payload: dict):
    m = pipeline_meta.get(job_id)
    model_path = model_files.get(job_id)

    if not m:
        return {"error": "Session metadata not found. Re-run the pipeline."}
    if not model_path or not os.path.exists(model_path):
        return {"error": "Model file not found. Re-run the pipeline."}

    try:
        df_input = pd.DataFrame([payload])[m["columns"]]
        for col, dtype in m["dtypes"].items():
            if "float" in dtype or "int" in dtype:
                df_input[col] = pd.to_numeric(df_input[col], errors="coerce")

        X_transformed = m["preprocessor"].transform(df_input)
        model = joblib.load(model_path)
        prediction = model.predict(X_transformed)

        val = prediction[0]
        if hasattr(val, "item"):
            val = val.item()

        # Map integer index back to class label if target is categorical
        target_classes = m.get("target_classes")
        if target_classes and isinstance(val, (int, np.integer)) and 0 <= val < len(target_classes):
            val = target_classes[int(val)]

        return {"prediction": val}
    except Exception as e:
        return {"error": str(e)}


def drain_figures():
    import matplotlib.pyplot as plt
    figures = []
    for fig_num in plt.get_fignums():
        fig = plt.figure(fig_num)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
        buf.seek(0)
        figures.append(base64.b64encode(buf.read()).decode())
        plt.close(fig)
    return figures


def infer_target_column(client: anthropic.Anthropic, columns: list[str], intent: str) -> str:
    prompt = f"""You are a machine learning expert. Given these dataset columns and the user's intent, identify the single target column to predict.

Columns: {columns}
Intent: {intent}

Reply with ONLY the exact column name, nothing else."""
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=50,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text.strip()


def pipeline_task(job_id, csv_bytes, intent, api_key, queue, loop):
    def send(event):
        asyncio.run_coroutine_threadsafe(queue.put(event), loop)

    def send_log(text):
        send({"type": "log", "data": text})

    def send_step(name):
        send({"type": "step", "data": name})

    def send_figures():
        for fig_b64 in drain_figures():
            send({"type": "figure", "data": fig_b64})

    class StreamCapture:
        def __init__(self):
            self._buf = ""

        def write(self, text):
            self._buf += text
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                if line:
                    send_log(line)

        def flush(self):
            if self._buf.strip():
                send_log(self._buf)
                self._buf = ""

    old_stdout = sys.stdout
    sys.stdout = StreamCapture()

    try:
        from data_ingestion_agent import DataIngestionAgent
        from preprocessing_agent import PreprocessingAgent
        from insight_agent import InsightAgent
        from model_selection_agent import ModelSelectionAgent
        from model_training_agent import ModelTrainingAgent
        from model_optimization_agent import ModelOptimizationAgent

        claude_client = anthropic.Anthropic(api_key=api_key)

        # 1. Data Ingestion
        send_step("Data Ingestion")
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            f.write(csv_bytes)
            tmp_path = f.name
        try:
            df = DataIngestionAgent().load_dataset(tmp_path)
        finally:
            os.unlink(tmp_path)

        if df.empty:
            send({"type": "error", "data": "CSV is empty or failed to load."})
            return

        target_column = infer_target_column(claude_client, list(df.columns), intent)
        print(f"Inferred target column: {target_column}")

        # 2. Preprocessing
        send_step("Preprocessing")
        preprocessing_agent = PreprocessingAgent()
        df_preprocessed = preprocessing_agent.preprocess_dataframe(df.copy(), target_column=target_column)

        # Use the preprocessor's actual fitted columns so predict form matches the model exactly
        if preprocessing_agent.preprocessor is not None and hasattr(preprocessing_agent.preprocessor, 'feature_names_in_'):
            feature_cols = list(preprocessing_agent.preprocessor.feature_names_in_)
        else:
            feature_cols = [c for c in df.columns if c != target_column]

        dtypes = {c: str(df[c].dtype) for c in feature_cols if c in df.columns}
        unique_values = {
            c: df[c].dropna().unique().tolist()
            for c in feature_cols
            if c in df.columns and (df[c].dtype == object or str(df[c].dtype) == "category")
        }

        # Store sorted target classes for decoding label-encoded predictions
        target_classes = None
        if target_column in df.columns and (df[target_column].dtype == object or str(df[target_column].dtype) == "category"):
            target_classes = sorted(df[target_column].dropna().unique().tolist())

        pipeline_meta[job_id] = {
            "columns": feature_cols,
            "dtypes": dtypes,
            "unique_values": unique_values,
            "target": target_column,
            "target_classes": target_classes,
            "preprocessor": preprocessing_agent.preprocessor,
        }

        # 3. Insight Generation
        send_step("Insight Generation")
        insight_agent = InsightAgent()
        insight_agent.analyze_dataframe_basic(df_preprocessed)
        insight_agent.generate_and_execute_insights(df_preprocessed, claude_client)
        send_figures()

        # 4. Model Selection
        send_step("Model Selection")
        ml_recommendation_text = ModelSelectionAgent().decide_ml_model(intent, df_preprocessed, claude_client)
        if not ml_recommendation_text:
            send({"type": "error", "data": "Model selection failed — no response from LLM."})
            return

        dataset_summary = insight_agent.summarize_dataframe(df_preprocessed)

        # 5. Model Training
        send_step("Model Training")
        ModelTrainingAgent().train_and_evaluate_models(
            df_preprocessed, ml_recommendation_text, dataset_summary, claude_client
        )
        send_figures()

        # 6. Model Optimization
        send_step("Model Optimization")
        best_model = ModelOptimizationAgent().tune_models(
            df_preprocessed, ml_recommendation_text, dataset_summary, claude_client
        )
        send_figures()

        if best_model is not None:
            pkl_path = os.path.join(tempfile.gettempdir(), f"best_model_{job_id}.pkl")
            joblib.dump(best_model, pkl_path)
            model_files[job_id] = pkl_path
            send({"type": "model_ready"})

        send({"type": "done"})

    except Exception as e:
        import traceback
        send({"type": "error", "data": traceback.format_exc()})
    finally:
        sys.stdout = old_stdout
