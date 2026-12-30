from rpycall import call_r_function


class R:
    """The R session proxy. Reticulate installs the getters and setters."""

    def __reduce__(self) -> str:
        # Resolve aliases to the current session's proxy when unpickling.
        return "r"


r = R()


class RPrimitive:
    """Call an R primitive from Python and return the original on conversion."""

    __slots__ = ("_capsule", "__weakref__")
    __name__ = "r_primitive"

    def __init__(self, capsule: object) -> None:
        self._capsule = capsule

    def __call__(*args, **kwargs) -> object:
        # Keep the instance positional so R can receive a keyword named self.
        return call_r_function(args[0]._capsule, *args[1:], **kwargs)


def make_python_function(f, name=None):
    def python_function(*args, **kwargs):
        return call_r_function(f, *args, **kwargs)

    if name is not None:
        python_function.__name__ = name

    return python_function
