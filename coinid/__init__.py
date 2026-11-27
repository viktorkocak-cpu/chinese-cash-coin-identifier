"""coinid: identify Chinese cast cash coins from photos."""
from .catalog import Catalog, CatalogEntry
from .pipeline import identify, Identification
from .providers import OpenAICompatVision, make_vision
from .reader import ClaudeVision, CoinReading

__all__ = ["Catalog", "CatalogEntry", "identify", "Identification", "ClaudeVision", "OpenAICompatVision",
           "make_vision", "CoinReading"]
