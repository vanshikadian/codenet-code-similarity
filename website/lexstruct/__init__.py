"""lexstruct: API-aware lexical-structural retrieval for Python800.

Modules
-------
features  : per-program token streams and AST feature bags (baseline + new views)
extract   : parallel extraction of all views into compact hashed arrays
tfidf     : n-gram hashing and TF-IDF fitting on the retrieval corpus only
metrics   : evaluation plan, P@k / R@k / MRR / MAP, paired cluster bootstrap
retrieval : scoring, multi-view fusion, query expansion and graph diffusion
"""

__version__ = "0.1.0"
