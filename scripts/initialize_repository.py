from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from avsyncformer.io_utils import save_json
from avsyncformer.paths import REQUIRED_PROJECT_DIRECTORIES, ensure_project_dirs


def main() -> None:
    ensure_project_dirs(ROOT)
    created_gitkeeps: list[str] = []
    for relative_directory in REQUIRED_PROJECT_DIRECTORIES:
        directory = ROOT / relative_directory
        if not any(child.name != ".gitkeep" for child in directory.iterdir()):
            gitkeep_path = directory / ".gitkeep"
            gitkeep_path.touch(exist_ok=True)
            created_gitkeeps.append(str(gitkeep_path.relative_to(ROOT)))
    manifest = {
        "project_name": "Small AVSyncFormer",
        "repository_root": str(ROOT),
        "required_directories": REQUIRED_PROJECT_DIRECTORIES,
        "gitkeep_files": sorted(created_gitkeeps),
        "core_scripts": [
            "scripts/initialize_repository.py",
            "scripts/create_artifacts.py",
            "scripts/build_demo_data.py",
            "scripts/train_demo_model.py",
            "scripts/evaluate_demo_model.py",
            "scripts/make_all_visuals.py",
            "scripts/validate_repository.py",
        ],
    }
    save_json(ROOT / "artifacts/results/repository_manifest.json", manifest)


if __name__ == "__main__":
    main()

