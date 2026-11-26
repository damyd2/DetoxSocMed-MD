

"""
DetoxSocMed-MD project configuration.

All project paths are resolved relative to config.py.
This prevents attempts to write to /processed.
"""

from pathlib import Path

# Project root: /workspaces/liar2-main
PROJECT_DIR = Path(__file__).resolve().parent

# Input and output directories
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "processed"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

def setup_directories():
    """Create writable project output directories."""

    directories = [
        OUTPUT_DIR,
        MODEL_DIR,
        RESULTS_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Directory ready: {directory}")

    print(f"Project root: {PROJECT_DIR}")
    print(f"Input data: {DATA_DIR}")

    return {
        "project": PROJECT_DIR,
        "data": DATA_DIR,
        "processed": OUTPUT_DIR,
        "models": MODEL_DIR,
        "results": RESULTS_DIR,
    }


if __name__ == "__main__":
    setup_directories()

