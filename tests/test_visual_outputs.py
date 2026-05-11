from __future__ import annotations

import importlib.util
from pathlib import Path

from PIL import Image

from avsyncformer.visualization import FIGURE_FILES, load_result_tables


ROOT = Path(__file__).resolve().parents[1]


def _load_make_all_visuals_main():
    script_path = ROOT / "scripts/make_all_visuals.py"
    spec = importlib.util.spec_from_file_location("make_all_visuals_script", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.main


def test_make_all_visuals_generates_expected_outputs() -> None:
    main = _load_make_all_visuals_main()
    main()
    for figure_name in FIGURE_FILES:
        figure_path = ROOT / "artifacts/figures" / figure_name
        assert figure_path.exists()
        assert figure_path.stat().st_size > 1000
    image = Image.open(ROOT / "artifacts/figures/architecture_overview.png")
    assert image.size[0] > 1000
    assert image.size[1] > 500
    loaded = load_result_tables(ROOT)
    assert loaded["model_scores"].shape[0] == 5
    assert loaded["sqlite"]["metrics"].shape[0] >= 15


def test_make_all_visuals_recovers_missing_result_artifact() -> None:
    main = _load_make_all_visuals_main()
    target = ROOT / "artifacts/results/model_scores.csv"
    backup = target.read_bytes()
    target.unlink(missing_ok=True)
    try:
        main()
        assert target.exists()
        assert target.stat().st_size > 0
    finally:
        if not target.exists():
            target.write_bytes(backup)
