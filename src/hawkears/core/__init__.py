"""Core analysis services."""

from importlib import import_module

__all__ = ["analyzer"]


def __getattr__(name: str):
    # Keep the public analyzer export without loading the scientific libraries
    # before the GUI can show its startup window.
    if name == "analyzer":
        return import_module(".analyzer", __name__)
    raise AttributeError(name)
