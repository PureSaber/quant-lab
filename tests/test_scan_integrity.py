import pytest

from quant_lab.cli import main
from quant_lab.export_html import render_dashboard
from quant_lab.scanner import scan_run
from quant_lab.store import ExperimentStore


def test_multi_nav_sorted_before_measurement(tmp_path):
    (tmp_path / "capital_curves.csv").write_text(
        "date,alpha,beta\n2026-01-02,120,75\n2026-01-01,100,100\n"
    )
    db = tmp_path / "index.db"
    assert main(["--db", str(db), "scan", "--root", str(tmp_path)]) == 0
    metrics = scan_run(tmp_path).metrics
    assert "total_return" not in metrics
    assert metrics["strategies"]["alpha"]["total_return"] == 0.2
    assert metrics["strategies"]["beta"]["max_drawdown"] == -0.25
    page = render_dashboard(ExperimentStore(db))
    assert "20.00%" in page and "-25.00%" in page and "未纳入排名" in page


@pytest.mark.parametrize("bad", ["2026-01-01,10", "2026-01-02,inf", ",100"])
def test_bad_input_leaves_index_untouched(tmp_path, bad):
    db = tmp_path / "index.db"
    (tmp_path / "capital_curves.csv").write_text("date,value\n2026-01-01,100\n" + bad + "\n")
    assert main(["--db", str(db), "scan", "--root", str(tmp_path)]) == 2
    assert not db.exists()


def test_missing_versus_empty(tmp_path):
    args = ["--db", str(tmp_path / "lab.db"), "scan"]
    assert main(args + ["--workspace", str(tmp_path / "missing")]) == 2
    assert main(args + ["--root", str(tmp_path / "absent")]) == 2
    assert main(args + ["--root", str(tmp_path)]) == 0


@pytest.mark.parametrize(
    "content",
    [
        "date,a,a\n2026-01-01,1,2\n2026-01-02,1,3\n",
        "date,a\n2026-01-01,inf\n",
        "date,a\n1,2026-01-01,10\n2,2026-01-02,15\n",
    ],
)
def test_ambiguous_header_or_invalid_first_observation(tmp_path, content):
    (tmp_path / "capital_curves.csv").write_text(content)
    with pytest.raises(ValueError):
        scan_run(tmp_path)
