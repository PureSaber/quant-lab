import json

import pandas as pd
import pytest

from quant_lab.contracts import write_standard_run
from quant_lab.research_v2 import write_exploratory_run_v2
from quant_lab.scanner import scan_outputs_root, scan_run
from quant_lab.store import ExperimentStore


def _standard(run, version):
    run.mkdir()
    if version == 1:
        return write_standard_run(
            run,
            project="quant-timing",
            run_id="registered-study",
            strategy="position_only",
            frames={},
            metrics={"total_return": -0.03},
            config={},
            code_version="a" * 40,
        )
    return write_exploratory_run_v2(
        run,
        project="quant-fund",
        run_id="registered-study",
        strategy_id="equal",
        currency="CNY",
        code_version="b" * 40,
        dataset_snapshots={"nav": "sha256-fixture"},
        nav=pd.DataFrame({"date": ["2026-01-02", "2026-01-05"], "nav": [100, 97]}),
        comparability="not_historical_universe",
        metrics={"total_return": -0.03},
    )


@pytest.mark.parametrize("version", [1, 2])
def test_standard_identity_comes_from_manifest_not_folder(tmp_path, version):
    run = tmp_path / "local-review-copy"
    manifest = _standard(run, version)

    record = scan_run(run, project="untrusted-folder-hint")
    assert record.run_id == manifest.run_id == "registered-study"
    assert record.project == manifest.project
    assert record.metrics["rankable"] is False
    store = ExperimentStore(tmp_path / "index.db")
    store.upsert(
        project=record.project,
        run_id=record.run_id,
        run_path=record.run_path,
        run_type=record.run_type,
        metrics=record.metrics,
    )
    assert store.get(manifest.project, manifest.run_id).run_path == str(run.resolve())


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "use", "position_scale": 0.3, "research_only": True},
        {"schema_version": "other.decision/v1", "status": "paper_ready"},
    ],
)
def test_other_decision_documents_are_not_paper_cards(tmp_path, payload):
    run = tmp_path / "registered-study"
    _standard(run, 1)
    (run / "decision.json").write_text(json.dumps(payload), encoding="utf-8")

    record = scan_run(run)
    assert record.run_type == "standard_backtest"
    assert record.metrics["total_return"] == -0.03
    assert "decision_status" not in record.metrics


def test_declared_paper_card_preserves_status_and_reasons(tmp_path):
    run = tmp_path / "registered-study"
    run.mkdir()
    payload = {
        "schema_version": "quant.decision/v1",
        "run_id": "registered-study",
        "status": "blocked",
        "reasons": ["missing prices"],
        "validation": {"passed": False},
    }
    (run / "decision.json").write_text(json.dumps(payload), encoding="utf-8")

    record = scan_run(run)
    assert record.run_type == "decision_attempt"
    assert record.metrics["decision_status"] == "blocked"
    assert record.metrics["decision_reasons"] == ["missing prices"]
    assert record.metrics["validation"] == {"passed": False}


@pytest.mark.parametrize(
    "update",
    [{"status": None}, {"status": "approved"}, {"run_id": "another-study"}],
)
def test_invalid_declared_paper_identity_or_status_is_rejected(tmp_path, update):
    run = tmp_path / "local-copy"
    _standard(run, 2)
    card = {
        "schema_version": "quant.decision/v1",
        "run_id": "registered-study",
        "status": "observe",
        **update,
    }
    (run / "decision.json").write_text(json.dumps(card), encoding="utf-8")

    with pytest.raises(ValueError, match="decision identity or status"):
        scan_run(run)


def test_report_only_root_has_no_run(tmp_path):
    (tmp_path / "report.html").write_text("overview")
    assert scan_outputs_root(tmp_path) == []


def test_report_root_discovers_immediate_standard_runs(tmp_path):
    (tmp_path / "report.html").write_text("overview")
    _standard(tmp_path / "first", 1)
    _standard(tmp_path / "second", 2)
    nested = tmp_path / "other"
    nested.mkdir()
    _standard(nested / "deeper", 1)
    records = scan_outputs_root(tmp_path)
    assert [(r.project, r.run_type) for r in records] == [
        ("quant-timing", "standard_backtest"),
        ("quant-fund", "standard_v2_research"),
    ]


def test_recognized_root_takes_precedence_over_children(tmp_path):
    root = tmp_path / "single"
    _standard(root, 2)
    _standard(root / "nested", 1)
    assert [r.project for r in scan_outputs_root(root)] == ["quant-fund"]
