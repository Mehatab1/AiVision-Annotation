"""
AI detection. The model code (PyTorch, Ultralytics) is imported only
when it is used, so src.ai_detection.prompts works without it.
"""

__all__ = ["load_model", "detect_image"]


def __getattr__(name):
    if name in __all__:
        from . import detector

        return getattr(detector, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
