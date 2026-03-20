from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
RUNTIME_DATA_DIR = BACKEND_DIR / "data"
PROJECTS_DIR = RUNTIME_DATA_DIR / "projects"
UPLOADS_DIR = RUNTIME_DATA_DIR / "uploads"
EXPORTS_DIR = RUNTIME_DATA_DIR / "exports"
ACTIVE_PROJECT_JSON = PROJECTS_DIR / "active_project.json"
DEMO_DATA_DIR = ROOT_DIR / "data"


def ensure_runtime_dirs() -> None:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
