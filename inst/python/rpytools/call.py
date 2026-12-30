from rpycall import call_r_function


class R:
    """The R session proxy. Reticulate installs the getters and setters."""

    def __reduce__(self) -> str:
        # Resolve aliases to the current session's proxy when unpickling.
        return "r"


r = R()


def make_python_function(f, name=None):
    def python_function(*args, **kwargs):
        return call_r_function(f, *args, **kwargs)

    if name is not None:
        python_function.__name__ = name

    return python_function
