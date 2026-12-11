# coding=utf-8
# Guard the relative import so this file is safe when the project root is on
# sys.path as a plain directory (e.g. during pytest collection or script runs)
# rather than installed as the 'arabert' package.
try:
    from .preprocess import ArabertPreprocessor
except ImportError:
    pass

__version__ = "1.0.1"
