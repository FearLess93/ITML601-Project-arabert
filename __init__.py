# coding=utf-8
# Guard the relative import so this file is safe when the project root is on
# sys.path as a plain directory (for example when a script is run from the project root)
# rather than installed as the 'arabert' package.
try:
    from .preprocess import ArabertPreprocessor
except ImportError:
    pass

__version__ = "1.0.1"
