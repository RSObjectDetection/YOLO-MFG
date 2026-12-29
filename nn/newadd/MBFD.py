"""Compatibility imports for models saved before MBFD was renamed to MGSA."""

from .MGSA import GA, LA, MRLA, MGSA as MBFD, ShuffleAttn

__all__ = ["MBFD"]
