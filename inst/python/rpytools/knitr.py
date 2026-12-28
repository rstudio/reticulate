import inspect
from collections.abc import Callable


def notebook_repr(value: object, *formats: str) -> "tuple[str, str] | None":
    """Return the first available notebook representation without its metadata."""
    for kind in formats:
        method = getattr(value, "_repr_" + kind + "_", None)
        if not callable(method):
            continue
        data = method()
        if isinstance(data, tuple):
            data, _ = data
        if data is not None:
            return kind, data
    return None


def can_call_without_args(method: Callable) -> bool:
    """Check the bound method without running the exporter."""
    try:
        inspect.signature(method).bind()
    except (TypeError, ValueError):
        # Required arguments or no inspectable signature.
        return False
    return True
