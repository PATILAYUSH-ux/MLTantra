import io
import json
import math
import os
from datetime import date, datetime

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from inference import predict
from pipeline import run

MAX_CSV_BYTES = 4 * 1024 * 1024
MAX_ROWS = 10000
MAX_COLUMNS = 50

app=FastAPI(title="MLTantra local inference")
class Input(BaseModel):
    rows:list[dict]

async def read_csv_upload(file: UploadFile):
    content = await file.read(MAX_CSV_BYTES + 1)
    if len(content) > MAX_CSV_BYTES:
        raise HTTPException(413, "CSV files must be 4 MB or smaller on this deployment.")
    try:
        frame = pd.read_csv(io.BytesIO(content)).replace([np.inf, -np.inf], np.nan)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(400, f"Could not read CSV: {exc}") from exc
    if frame.empty or len(frame.columns) < 2:
        raise HTTPException(400, "CSV needs data and at least two columns.")
    if not frame.columns.is_unique:
        raise HTTPException(400, "CSV column names must be unique.")
    if len(frame) > MAX_ROWS:
        raise HTTPException(400, f"CSV files can contain at most {MAX_ROWS:,} rows on this deployment.")
    if len(frame.columns) > MAX_COLUMNS:
        raise HTTPException(400, f"CSV files can contain at most {MAX_COLUMNS} columns on this deployment.")
    return frame

def json_value(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value

def parse_exclude(value):
    try:
        excluded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "Excluded columns must be a JSON array.") from exc
    if not isinstance(excluded, list) or not all(isinstance(item, str) for item in excluded):
        raise HTTPException(400, "Excluded columns must be a JSON array of column names.")
    return excluded

def run_workflow(frame, task, target, date_column, horizon, exclude, use_advisor, cv_folds, test_size, random_state):
    try:
        return run(
            frame,
            task,
            target,
            date_column or None,
            horizon,
            exclude,
            use_advisor,
            cv_folds=cv_folds,
            test_size=test_size,
            random_state=random_state,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

def result_payload(result):
    return json_value({
        "task": result["task"],
        "target": result["target"],
        "best": result["best"],
        "scores": result["scores"],
        "metrics": result["metrics"],
        "importance": result["importance"],
        "predictions": result["predictions"].to_dict(orient="records"),
        "forecast": result["forecast"].to_dict(orient="records") if result["forecast"] is not None else None,
        "logs": result["logs"],
    })

@app.get("/health")
def health():
    return {"model_exists":os.path.isfile(os.getenv("ML_MODEL_PATH","model.joblib"))}

@app.post("/preview")
async def preview(file: UploadFile = File(...)):
    frame = await read_csv_upload(file)
    return json_value({
        "rows": len(frame),
        "columns": list(frame.columns),
        "types": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_cells": int(frame.isna().sum().sum()),
        "preview": frame.head(10).to_dict(orient="records"),
    })

@app.post("/run")
async def run_model(
    file: UploadFile = File(...),
    task: str = Form(...),
    target: str = Form(...),
    date_column: str = Form(""),
    horizon: int = Form(12),
    exclude: str = Form("[]"),
    use_advisor: bool = Form(False),
    cv_folds: int = Form(3),
    test_size: float = Form(0.2),
    random_state: int = Form(42),
):
    frame = await read_csv_upload(file)
    result = run_workflow(
        frame, task, target, date_column, horizon, parse_exclude(exclude),
        use_advisor, cv_folds, test_size, random_state,
    )
    return result_payload(result)

@app.post("/batch-predict")
async def predict_rows(
    file: UploadFile = File(...),
    rows: str = Form(...),
    task: str = Form(...),
    target: str = Form(...),
    date_column: str = Form(""),
    horizon: int = Form(12),
    exclude: str = Form("[]"),
    use_advisor: bool = Form(False),
    cv_folds: int = Form(3),
    test_size: float = Form(0.2),
    random_state: int = Form(42),
):
    if task == "forecasting":
        raise HTTPException(400, "Batch predictions are available for classification and regression.")
    try:
        input_rows = json.loads(rows)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "Prediction rows must be a JSON array.") from exc
    if not isinstance(input_rows, list) or not 1 <= len(input_rows) <= 100:
        raise HTTPException(400, "Provide between 1 and 100 prediction rows.")
    if not all(isinstance(row, dict) for row in input_rows):
        raise HTTPException(400, "Each prediction row must be an object.")
    frame = await read_csv_upload(file)
    result = run_workflow(
        frame, task, target, date_column, horizon, parse_exclude(exclude),
        use_advisor, cv_folds, test_size, random_state,
    )
    try:
        predictions = predict(result, pd.DataFrame(input_rows))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"predictions": json_value(predictions.tolist())}

@app.post("/predict")
def prediction(body:Input):
    if not 1<=len(body.rows)<=1000: raise HTTPException(400,"Provide 1–1000 rows.")
    try:
        # Only load bundles generated and trusted by the local operator.
        bundle=joblib.load(os.getenv("ML_MODEL_PATH","model.joblib"))
        return {"predictions":predict(bundle,pd.DataFrame(body.rows)).tolist()}
    except FileNotFoundError: raise HTTPException(503,"Model bundle not installed.")
    except ValueError as exc: raise HTTPException(400,str(exc))
