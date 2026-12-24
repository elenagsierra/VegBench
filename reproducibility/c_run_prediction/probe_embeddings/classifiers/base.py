"""Small common interface implemented by every probing method."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


BuildFunction = Callable[[dict, int, int], object]
FitFunction = Callable[
    [object, np.ndarray, np.ndarray, np.ndarray, np.ndarray], object
]
SearchFunction = Callable[[int], list[dict]]


def standard_fit(
    model: object,
    x_train: np.ndarray,
    y_train: np.ndarray,
    _x_val: np.ndarray,
    _y_val: np.ndarray,
) -> object:
    """Fit an estimator that does not consume a validation set internally."""
    return model.fit(x_train, y_train)


@dataclass(frozen=True)
class ProbeDefinition:
    """Factory, fitting policy, and validation search space for one probe."""

    name: str
    display_name: str
    description: str
    search: SearchFunction
    build: BuildFunction
    fit: FitFunction = standard_fit
    build_preprocessed: BuildFunction | None = None
