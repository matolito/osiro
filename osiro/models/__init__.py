"""Osiro recommender systems models."""

from .base import BaseModel
from .random import RandomModel
from .most_popular import MostPopularModel

__all__ = [
    "BaseModel",
    "RandomModel", 
    "MostPopularModel",
]
