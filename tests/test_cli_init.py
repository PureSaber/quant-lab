from pathlib import Path

import yaml

from quant_lab.cli import main


def test_init_matches_packaged_workspace_and_preserves_existing_config(tmp_path):
    config = tmp_path / "workspace.yaml"
    args = ["init", "--config", str(config)]
    assert main(args) == 0
    default = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    assert yaml.safe_load(config.read_text("utf-8")) == yaml.safe_load(default.read_text("utf-8"))
    config.write_text("projects: []", encoding="utf-8")
    assert main(args) == 0
    assert config.read_text("utf-8") == "projects: []"
