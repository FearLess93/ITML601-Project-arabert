# conftest.py — project-level pytest configuration
#
# The root __init__.py uses a relative import (from .preprocess import ...)
# that fails when pytest collects it as a standalone module rather than as
# part of an installed package.  collect_ignore tells pytest to skip it.

collect_ignore = ["__init__.py"]
