"""Locate the supplied fleet and prepare the official services for local launch."""
import json
import os
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
MATERIALS = ROOT / "007_хакатон_ИИ"
PACKAGE = "neurodvs_hackathon_mock_2026-11-16"


def mock_directory():
    if os.getenv("MOCK_DIR"):
        return Path(os.environ["MOCK_DIR"]).resolve()
    supplied = MATERIALS / PACKAGE
    if (supplied / "data" / "vehicles.json").is_file():
        return supplied
    target = ROOT / ".runtime" / PACKAGE
    with ZipFile(MATERIALS / f"{PACKAGE}.zip") as archive:
        for name in ("mock_ml/app.py", "mock_ml/__init__.py", "mock_toir/app.py",
                     "mock_toir/__init__.py", "data/vehicles.json", "data/fault_types.json"):
            path = target / name
            data = archive.read(f"{PACKAGE}/{name}")
            if not path.exists() or path.read_bytes() != data:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    return target


def load_fleet():
    path = mock_directory() / "data" / "vehicles.json"
    return json.loads(path.read_text(encoding="utf-8"))["vehicles"]
