# conftest.py inside examples/
# Insert the project root onto sys.path so tier1_ajgt and preprocess are
# importable as plain modules without going through the root __init__.py.
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = Path(__file__).resolve().parent

for p in (str(EXAMPLES_DIR), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
