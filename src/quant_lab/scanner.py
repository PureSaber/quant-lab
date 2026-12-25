"""Scan research project output directories and extract run metadata."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from quant_lab.contracts_v2 import RunManifestV2, load_and_validate_standard_run
from quant_lab.ranking import is_rankable

KNOWN_MARKERS: dict[str, tuple[str, ...]] = {
    "a-share-multifactor": ("capital_curves.csv", "ic_summary.csv", "report.html"),
    "sklearn-stock-trend": ("feature_importance.csv", "report.html", "proba_signals.parquet"),
    "future_spread": ("performance/summary.csv", "daily/portfolio"),
    "quant-report-hub": ("01_nav_drawdown.png",),
    "quant-agent": ("review_manifest.json",),
}


@dataclass
class ScannedRun:
    project: str
    run_id: str
    run_path: str
    run_type: str
    metrics: dict
    config_path: str


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _metrics_from_capital_curves(path: Path) -> dict:
    # pandas renames duplicate CSV columns, which would invent strategy names.
    with path.open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
        if (
            not header
            or len(set(header)) != len(header)
            or any(not name.strip() for name in header)
        ):
            raise ValueError(f"{path}: missing or duplicate NAV column names")
        handle.seek(0)
        df = pd.read_csv(handle)
    # A non-default index means pandas inferred extra data fields before the header.
    if not isinstance(df.index, pd.RangeIndex):
        raise pd.errors.ParserError(f"{path}: unexpected extra NAV fields")
    if df.empty or "date" not in df.columns:
        return {}
    value_cols = [c for c in df.columns if c != "date"]
    if not value_cols:
        return {}
    dates = pd.to_datetime(df["date"].astype(str), errors="raise")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError(f"{path}: missing or duplicate NAV dates")
    ordered = df.assign(date=dates).sort_values("date")
    strategies = {}
    for col in value_cols:
        series = pd.to_numeric(ordered[col], errors="raise").astype(float)
        start, end = float(series.iloc[0]), float(series.iloc[-1])
        if not np.isfinite(series).all() or start <= 0 or (series < 0).any():
            raise ValueError(
                f"{path}: invalid NAV for {col}, expected positive initial NAV and finite nonnegative observations"
            )
        if len(dates) == 1:
            continue
        strategies[col] = {
            "start_value": round(start, 4),
            "end_value": round(end, 4),
            "total_return": round(end / start - 1, 6),
            "max_drawdown": round(float((series / series.cummax() - 1).min()), 6),
        }
    if len(dates) == 1:
        return {"observations": 1, "measurement_status": "insufficient_history"}
    result = {
        "strategies": strategies,
        "start_date": dates.min().isoformat(),
        "end_date": dates.max().isoformat(),
        "observations": len(dates),
    }
    # Old single-strategy callers still get their original scalar fields.
    if len(strategies) == 1:
        result.update(strategy=value_cols[0], **strategies[value_cols[0]])
    return result


def _metrics_from_summary(path: Path) -> dict:
    if not path.is_file():
        return {}
    df = pd.read_csv(path, encoding="utf-8-sig", index_col=0)
    if df.empty:
        return {}
    row = df.iloc[0].to_dict()
    return {str(k): float(v) if isinstance(v, (int, float)) else v for k, v in row.items()}


def detect_project(run_path: Path, project_hint: str = "") -> str:
    if project_hint:
        return project_hint
    parts = {p.name for p in run_path.parents}
    for name in KNOWN_MARKERS:
        if name in parts:
            return name
    if (run_path / "capital_curves.csv").is_file():
        return "a-share-multifactor"
    if (run_path / "feature_importance.csv").is_file():
        return "sklearn-stock-trend"
    if (run_path / "performance" / "summary.csv").is_file():
        return "future_spread"
    return run_path.parent.name or "unknown"


def scan_run(run_path: Path, *, project: str = "") -> ScannedRun | None:
    run_path = Path(run_path)
    if not run_path.is_dir():
        return None

    project_name = detect_project(run_path, project)
    run_id = run_path.name
    metrics: dict = {"files": [p.name for p in run_path.iterdir() if p.is_file()][:20]}
    run_type = "unknown"

    v2_dir = run_path / "standard" / "v2"
    v1_manifest = run_path / "standard" / "run_manifest.json"
    if v2_dir.exists() or v1_manifest.is_file():
        manifest = load_and_validate_standard_run(run_path)
        is_v2 = isinstance(manifest, RunManifestV2)
        metrics_path = (
            run_path / "standard" / "v2" / "metrics.json"
            if is_v2
            else run_path / "standard" / "metrics.json"
        )
        standard_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics.update(standard_metrics)
        metrics["schema_version"] = manifest.schema_version
        metrics["code_version"] = manifest.code_version
        metrics["dataset_snapshots"] = manifest.dataset_snapshots
        metrics["rankable"] = False
        try:
            from quant_lab.measurement import read_measured_run

            measured = read_measured_run(run_path)
            metrics["rankable"] = is_rankable(manifest, measured["measurement"])
        except (ValueError, TypeError, OSError) as exc:
            metrics["measurement_error"] = str(exc)
        metrics["contract"] = "standard/v2" if is_v2 else "standard/v1"
        project_name = manifest.project
        run_id = manifest.run_id
        run_type = f"standard_v2_{manifest.profile}" if is_v2 else "standard_backtest"

    cap = run_path / "capital_curves.csv"
    if cap.is_file() and run_type == "unknown":
        curves = _metrics_from_capital_curves(cap)
        if not curves:
            raise ValueError(f"{cap}: expected dates and at least one NAV column")
        metrics.update(curves)
        if run_type == "unknown":
            run_type = "equity_backtest"

    summary = run_path / "performance" / "summary.csv"
    if summary.is_file() and run_type == "unknown":
        metrics.update(_metrics_from_summary(summary))
        if run_type == "unknown":
            run_type = "spread_backtest"

    synth = run_path / "synthesis_comparison_summary.csv"
    if synth.is_file() and run_type == "unknown":
        df = pd.read_csv(synth)
        metrics["synthesis_rows"] = len(df)
        run_type = "multifactor_compare"

    fi = run_path / "feature_importance.csv"
    if fi.is_file() and run_type == "unknown":
        metrics["feature_importance_rows"] = len(pd.read_csv(fi))
        run_type = "sklearn_ml"

    review_manifest = run_path / "review_manifest.json"
    if review_manifest.is_file() and run_type == "unknown":
        metrics["review_manifest"] = True
        run_type = "agent_review"

    factor_manifest = run_path / "factor_manifest.json"
    if factor_manifest.is_file() and run_type == "unknown":
        try:
            manifest = json.loads(factor_manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
        metrics["factor_set_hash"] = manifest.get("factor_set_hash", "")
        metrics["git_sha"] = manifest.get("git_sha", "")
        metrics["factor_count"] = len(manifest.get("factors") or [])
        run_type = "factor_run"

    decision = run_path / "decision.json"
    if decision.is_file():
        card = json.loads(decision.read_text(encoding="utf-8"))
        if not isinstance(card, dict):
            raise ValueError("Expected decision JSON object")
        # Other producers use this filename for different research outputs.
        # Only the declared paper-card contract owns these status fields.
        if card.get("schema_version") == "quant.decision/v1":
            if card.get("run_id") != run_id or card.get("status") not in (
                "blocked",
                "observe",
                "paper_ready",
            ):
                raise ValueError("Invalid decision identity or status")
            metrics["decision_status"] = card["status"]
            metrics["decision_reasons"] = card.get("reasons", [])
            metrics["validation"] = card.get("validation", {})
            if run_type == "unknown":
                run_type = "decision_attempt"

    config_path = ""
    for candidate in (
        run_path / "standard" / "v2" / "config.json",
        run_path / "config.yaml",
        run_path.parent / "configs" / "default.yaml",
    ):
        if candidate.is_file():
            config_path = str(candidate)
            break

    if "rankable" not in metrics:
        metrics["rankable"] = False
        metrics["contract"] = run_type
    return ScannedRun(
        project=project_name,
        run_id=run_id,
        run_path=str(run_path.resolve()),
        run_type=run_type,
        metrics=metrics,
        config_path=config_path,
    )


def scan_outputs_root(root: Path, *, project: str = "") -> list[ScannedRun]:
    root = Path(root)
    if not root.is_dir():
        return []

    runs: list[ScannedRun] = []
    if any(
        (root / marker).exists()
        for marker in ("standard", "capital_curves.csv", "report.html", "performance")
    ):
        item = scan_run(root, project=project)
        if item and item.run_type != "unknown":
            return [item]

    for child in sorted(root.iterdir()):
        if child.is_dir() and not child.name.startswith("."):
            item = scan_run(child, project=project)
            if item and item.run_type != "unknown":
                runs.append(item)
    return runs


def load_workspace_config(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Workspace file not found: {path}")
    cfg = _read_yaml(path)
    if (
        not isinstance(cfg, dict)
        or not isinstance(cfg.get("projects"), list)
        or not cfg["projects"]
    ):
        raise ValueError(f"{path}: expected a nonempty projects list")
    return cfg


def scan_workspace(config_path: Path) -> list[ScannedRun]:
    cfg = load_workspace_config(config_path)
    projects = cfg.get("projects", [])
    all_runs: list[ScannedRun] = []
    for entry in projects:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("outputs"), str)
            or not entry["outputs"].strip()
        ):
            raise ValueError(f"{config_path}: expected project outputs path")
        root = Path(entry["outputs"])
        if not root.is_dir():
            raise FileNotFoundError(
                f"Missing outputs for {entry.get('name', 'project')}: {root.resolve()}"
            )
        project = entry.get("name", "")
        all_runs.extend(scan_outputs_root(root, project=project))
    return all_runs


def metrics_to_json(metrics: dict) -> str:
    return json.dumps(metrics, ensure_ascii=False, indent=2)
