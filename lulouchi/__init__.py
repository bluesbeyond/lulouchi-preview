"""Public PyTorch training APIs, loaded on demand."""
__version__ = "0.8.1"
__build__ = 2

__all__ = ["open_pool", "parallelize", "parallelize_layers"]


def __getattr__(name):
    if name in __all__:
        from . import training
        return getattr(training, name)
    raise AttributeError(name)
