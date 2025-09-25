"""
Chameleo: Two-tower neural networks for user-content relevance prediction.

This package provides a flexible two-tower architecture where user and content
embeddings are computed separately and then compared using various similarity
functions for relevance prediction, with support for conversion modeling.
"""

__version__ = "0.1.0"

from .models import *
from .metrics import *
from .data import *
from .benchmarks import *
from .conversion import *
