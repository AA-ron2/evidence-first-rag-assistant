import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw"
ARTIFACTS_DIR = ROOT / "artifacts"

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct")

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
MIN_CHUNK_CHARS = 100

TOP_K = 3

# Calibrated on the v0.1 policy corpus; recalibrate on the papers (M2).
ABSTENTION_THRESHOLD = 0.8418