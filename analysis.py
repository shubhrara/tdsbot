"""Validated dataframe operations used by the LLM's declarative plans."""

from __future__ import annotations

from typing import Any

import pandas as pd

from downloader import DownloadedDataset
from utils import json_safe

ALLOWED_AGGREGATIONS = {"mean", "median", "sum", "count", "min", "max", "nunique", "std"}
ALLOWED_FILTERS = {"==", "!=", ">", ">=", "<", "<=", "contains", "in"}


def describe_datasets(datasets: list[DownloadedDataset]) -> list[dict[str, Any]]:
    """Produce small schemas for LLM planning without sending full datasets."""
    return [{"index": index, "url": item.url, "rows": len(item.frame), "columns": list(item.frame.columns), "sample": json_safe(item.frame.head(3).to_dict("records"))} for index, item in enumerate(datasets)]


def _normalize_operation(op: dict[str, Any]) -> dict[str, Any]:
    allowed_ops = {
        "select", "filter", "groupby", "aggregate", "sort",
        "head", "unique", "pivot", "merge", "date_parse", "correlation"
    }
    for key in allowed_ops:
        if key in op and isinstance(op[key], dict):
            normalized = op[key].copy()
            normalized["action"] = key
            return normalized
    normalized = op.copy()
    action = normalized.get("action") or normalized.get("op") or normalized.get("operation")
    if action:
        normalized["action"] = action
    return normalized


def execute_plan(plan: dict[str, Any], datasets: list[DownloadedDataset]) -> tuple[Any, list[dict[str, Any]]]:
    """Execute only allow-listed dataframe transformations and return records."""
    if not datasets:
        return None, []
    dataset_index = int(plan.get("dataset", 0))
    if not 0 <= dataset_index < len(datasets):
        raise ValueError("Invalid dataset index")
    frame = datasets[dataset_index].frame.copy()
    steps: list[dict[str, Any]] = []
    for operation in plan.get("operations", []):
        if not isinstance(operation, dict):
            raise ValueError("Invalid operation")
        norm_op = _normalize_operation(operation)
        action = norm_op.get("action")
        frame = _apply(frame, action, norm_op, datasets)
        steps.append({"action": action, "rows": len(frame), "columns": list(frame.columns)})
    return json_safe(frame.head(1000).to_dict("records")), steps


def _columns(frame: pd.DataFrame, columns: Any) -> list[str]:
    result = [columns] if isinstance(columns, str) else list(columns or [])
    missing = set(result) - set(frame.columns)
    if missing:
        raise ValueError(f"Unknown columns: {sorted(missing)}")
    return result


def _apply(frame: pd.DataFrame, action: str, op: dict[str, Any], datasets: list[DownloadedDataset]) -> pd.DataFrame:
    if action == "select": return frame[_columns(frame, op.get("columns"))]
    if action == "filter":
        col, operator, value = op["column"], op["operator"], op.get("value")
        _columns(frame, col)
        if operator not in ALLOWED_FILTERS: raise ValueError("Unsupported filter")
        series = frame[col].astype(str) if operator == "contains" else frame[col]
        masks = {"==": series == value, "!=": series != value, ">": series > value, ">=": series >= value, "<": series < value, "<=": series <= value, "contains": series.str.contains(str(value), case=False, na=False), "in": series.isin(value if isinstance(value, list) else [value])}
        return frame[masks[operator]]
    if action == "groupby":
        by, column, agg = _columns(frame, op.get("by")), op["column"], op.get("agg", "count")
        _columns(frame, column)
        if agg not in ALLOWED_AGGREGATIONS: raise ValueError("Unsupported aggregation")
        return frame.groupby(by, dropna=False)[column].agg(agg).reset_index(name=f"{column}_{agg}")
    if action == "aggregate":
        column, agg = op["column"], op.get("agg", "count")
        _columns(frame, column)
        if agg not in ALLOWED_AGGREGATIONS: raise ValueError("Unsupported aggregation")
        return pd.DataFrame([{f"{column}_{agg}": getattr(frame[column], agg)()}])
    if action == "sort": return frame.sort_values(_columns(frame, op.get("by")), ascending=bool(op.get("ascending", True)))
    if action == "head": return frame.head(max(0, min(int(op.get("n", 10)), 1000)))
    if action == "unique":
        column = op["column"]; _columns(frame, column)
        return pd.DataFrame({column: frame[column].drop_duplicates()})
    if action == "correlation": return frame[_columns(frame, op.get("columns"))].corr(numeric_only=True).reset_index()
    if action == "pivot": return pd.pivot_table(frame, index=_columns(frame, op.get("index")), columns=op.get("columns"), values=op.get("values"), aggfunc=op.get("agg", "mean"), dropna=False).reset_index()
    if action == "date_parse":
        column = op["column"]; _columns(frame, column); frame[column] = pd.to_datetime(frame[column], format=op.get("format"), errors="coerce"); return frame
    if action == "merge":
        other_index = int(op["other_dataset"])
        if not 0 <= other_index < len(datasets): raise ValueError("Invalid merge dataset")
        return frame.merge(datasets[other_index].frame, left_on=op["left_on"], right_on=op.get("right_on", op["left_on"]), how=op.get("how", "inner"))
    raise ValueError(f"Unsupported operation: {action}")
