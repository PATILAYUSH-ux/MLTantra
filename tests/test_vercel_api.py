import asyncio
import io

import pytest
from fastapi import HTTPException
from starlette.datastructures import UploadFile

from api import MAX_CSV_BYTES, preview, run_model


def upload(content):
    return UploadFile(filename="sample.csv", file=io.BytesIO(content))


def test_preview_csv_returns_schema_and_sample():
    payload = asyncio.run(preview(upload(b"feature,target\n1,0\n2,1\n")))

    assert payload["rows"] == 2
    assert payload["columns"] == ["feature", "target"]
    assert payload["preview"][0] == {"feature": 1, "target": 0}


def test_run_endpoint_returns_metrics():
    csv = "feature,target\n" + "".join(f"{value},{value * 2}\n" for value in range(80))
    payload = asyncio.run(
        run_model(
            file=upload(csv.encode()),
            task="regression",
            target="target",
            date_column="",
            horizon=12,
            exclude="[]",
            use_advisor=False,
            cv_folds=2,
            test_size=0.2,
            random_state=42,
        )
    )

    assert payload["task"] == "regression"
    assert payload["target"] == "target"
    assert payload["best"] in payload["scores"]
    assert set(payload["metrics"]) == {"mae", "rmse", "r2"}


def test_preview_rejects_non_csv_data():
    with pytest.raises(HTTPException) as error:
        asyncio.run(preview(upload(b'not,a,csv\n"broken')))
    assert error.value.status_code == 400


def test_preview_rejects_csv_over_platform_size_limit():
    with pytest.raises(HTTPException) as error:
        asyncio.run(preview(upload(b"a,b\n" + b"x" * (MAX_CSV_BYTES + 1))))
    assert error.value.status_code == 413
