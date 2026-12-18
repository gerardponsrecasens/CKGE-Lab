"""Read snapshot metrics from a training summary or a saved experiment."""
import json
from pathlib import Path

import pandas as pd

ALIASES = {"mrr": "inverse_harmonic_mean_rank", "mr": "arithmetic_mean_rank",
           **{f"hits@{k}": f"hits_at_{k}" for k in (1, 3, 5, 10)}}


def _report(source):
    if isinstance(source, pd.DataFrame):
        source = source.attrs.get("ckge_report")
    if isinstance(source, (str, Path)):
        source = json.loads(Path(source).read_text(encoding="utf-8"))
    if not isinstance(source, dict) or not source.get("total_results"):
        raise ValueError("Provide a training summary, report dictionary or saved report path.")
    return source


def metric_pyramid(source, metric: str = "mrr", *, side: str = "tail",
                   rank_type: str = "realistic") -> pd.DataFrame:
    """Return training snapshots by test snapshots, leaving future cells as NaN.

    Accepts a train_CKGE summary, report dictionary or JSON path. Use mrr,
    mr, hits@K or a PyKEEN metric key present in every evaluation.
    """
    rows = _report(source)["total_results"]
    key = metric.strip().lower()
    key = ALIASES.get(key, key)
    matrix = []
    for i in range(len(rows)):
        row = rows.get(i, rows.get(str(i)))
        if not isinstance(row, list) or len(row) != i + 1:
            raise ValueError(f"Expected {i+1} test results at training snapshot {i}")
        try:
            matrix.append([float(cell[side][rank_type][key]) for cell in row])
        except KeyError as exc:
            raise ValueError(f"Unavailable metric, side or rank type at snapshot {i}: {exc}") from exc
    return pd.DataFrame(matrix).rename_axis(index="Trained through", columns="Test snapshot")
