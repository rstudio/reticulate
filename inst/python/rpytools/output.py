import builtins
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from io import StringIO


def _setStream(handler, stream):
    setStream = getattr(handler, "setStream", None)
    if setStream is not None:
        return setStream(stream)
    old_stream = handler.stream
    handler.stream = stream
    return old_stream


def _override_logger_streams(
    capture_stdout,
    old_stdout,
    new_stdout,
    capture_stderr,
    old_stderr,
    new_stderr,
):
    import logging

    overridden_streams = []

    # capture root handlers
    root = getattr(logging, "root", None)
    if root is not None:
        handlers = getattr(root, "handlers", [])
        for handler in handlers:

            stream = getattr(handler, "stream", None)
            if stream is None:
                continue
            if capture_stdout and stream is old_stdout:
                _setStream(handler, new_stdout)
                overridden_streams.append((handler, stream))
            elif capture_stderr and stream is old_stderr:
                _setStream(handler, new_stderr)
                overridden_streams.append((handler, stream))
    # capture loggers registered with the default manager
    loggers = getattr(logging.Logger.manager, "loggerDict", {})
    for logger in loggers.values():
        handlers = getattr(logger, "handlers", [])
        for handler in handlers:
            stream = getattr(handler, "stream", None)
            if stream is None:
                continue
            if capture_stdout and stream is old_stdout:
                _setStream(handler, new_stdout)
                overridden_streams.append((handler, stream))
            elif capture_stderr and stream is old_stderr:
                _setStream(handler, new_stderr)
                overridden_streams.append((handler, stream))

    return overridden_streams


class OutputCaptureContext:
    def __init__(self, capture_stdout, capture_stderr):
        self._capture_stdout = bool(capture_stdout)
        self._capture_stderr = bool(capture_stderr)
        self._capturing_stream = None

    def __enter__(self):
        # Each snippet in a knitr chunk gets its own stream.
        self._capturing_stream = StringIO()
        if self._capture_stdout:
            self._prev_stdout = sys.stdout
            sys.stdout = self._capturing_stream

        if self._capture_stderr:
            self._prev_stderr = sys.stderr
            sys.stderr = self._capturing_stream

        self._overridden_streams = _override_logger_streams(
            capture_stdout=self._capture_stdout,
            new_stdout=sys.stdout if self._capture_stdout else None,
            old_stdout=self._prev_stdout if self._capture_stdout else None,
            capture_stderr=self._capture_stderr,
            new_stderr=sys.stderr if self._capture_stderr else None,
            old_stderr=self._prev_stderr if self._capture_stderr else None,
        )

    def __exit__(self, *args):
        if self._capture_stdout:
            sys.stdout = self._prev_stdout
        if self._capture_stderr:
            sys.stderr = self._prev_stderr

        # stdout and stderr share a capture buffer. Restore their saved streams
        # only if the handler has not been explicitly redirected during capture.
        for handler, stream in self._overridden_streams:
            if handler.stream is self._capturing_stream:
                _setStream(handler, stream)

    def collect_output(self, clear=True):
        output = self._capturing_stream.getvalue()
        if clear:
            self._capturing_stream.truncate(0)
            self._capturing_stream.seek(0)
        return output


def is_matplotlib_output(value: object) -> bool:
    artist = sys.modules.get("matplotlib.artist")
    if artist is None:
        return False
    container = sys.modules.get("matplotlib.container")
    types = (artist.Artist, container.Container) if container else (artist.Artist,)
    if isinstance(value, types):
        return True
    # plot() returns a list of artists and hist() ends with a container.
    if isinstance(value, (list, tuple)) and len(value) > 0:
        return isinstance(value[0], types) or isinstance(value[-1], types)
    return False


# A saved sys.displayhook must not retain a chunk's capture or callbacks.
_display = sys.__displayhook__


def _knitr_displayhook(value: object) -> None:
    _display(value)


@contextmanager
def knitr_capture(
    render_pandas: "Callable[[object], bool] | None",
) -> "Iterator[OutputCaptureContext]":
    """Install a display hook for the chunk's own output captures."""
    global _display
    capture = OutputCaptureContext(True, True)
    previous, outer = sys.displayhook, _display

    def display(value: object) -> None:
        if value is None or sys.stdout is not capture._capturing_stream:
            return sys.__displayhook__(value)
        if is_matplotlib_output(value):
            builtins._ = value
            return

        pandas = sys.modules.get("pandas")
        if (
            render_pandas is not None
            and pandas is not None
            and isinstance(value, pandas.DataFrame)
        ):
            # Match the default hook while computing a representation.
            builtins._ = None
            if render_pandas(value):
                builtins._ = value
                return
        sys.__displayhook__(value)

    # Nested chunks share the hook but each owns its display function.
    _display = display
    if previous is sys.__displayhook__:
        sys.displayhook = _knitr_displayhook
    try:
        yield capture
    finally:
        _display = outer
        if sys.displayhook is _knitr_displayhook:
            sys.displayhook = previous


_TEXT_STREAM_DEFAULTS = {"encoding": "utf-8", "errors": "strict", "closed": False}


class OutputRemap(object):

    def __init__(self, target, handler, tty=True):
        self.target = target
        self.handler = handler
        self.tty = tty

    def write(self, message):
        return self.handler(message)

    def isatty(self):
        return self.tty

    def __getattr__(self, attr):
        # Python has no output streams in Rgui on Windows. Libraries still
        # expect a text stream there.
        if self.target is None and attr in _TEXT_STREAM_DEFAULTS:
            return _TEXT_STREAM_DEFAULTS[attr]
        return getattr(self.target, attr)

    def close(self):
        return None

    def flush(self):
        return None


def _remap_output_streams(r_stdout, r_stderr, tty):
    sys.stdout = OutputRemap(sys.stdout, r_stdout, tty)
    sys.stderr = OutputRemap(sys.stderr, r_stderr, tty)


class RemapOutputStreams:
    def __init__(self, r_stdout, r_stderr, tty):
        self.r_stdout = r_stdout
        self.r_stderr = r_stderr
        self.tty = tty
        self._stdout = sys.stdout
        self._stderr = sys.stderr

    def __enter__(self):
        # It's possible that __enter__ does not execute before __exit__ in some
        # special cases. We also store _stdout and _stderr when creating the context.
        self._stdout = sys.stdout
        self._stderr = sys.stderr

        _remap_output_streams(self.r_stdout, self.r_stderr, self.tty)

    def __exit__(self, *args):
        if isinstance(sys.stdout, OutputRemap):
            sys.stdout = self._stdout
        if isinstance(sys.stderr, OutputRemap):
            sys.stderr = self._stderr
