import sys
import queue as queue
from rpycall import call_r_function, schedule_python_function_on_main_thread


def safe_call_r_function(args: tuple, kwargs: dict) -> tuple:
    try:
        return call_r_function(*args, **kwargs), None
    except BaseException as e:
        # Interrupts and SystemExit must reach the waiting worker too.
        return None, e


def safe_call_r_function_on_main_thread(*args: object, **kwargs: object) -> tuple:
    # Keep the callback capsule in args so every keyword belongs to the R call.
    result = queue.Queue()
    schedule_python_function_on_main_thread(
        lambda: result.put(safe_call_r_function(args, kwargs)),
        None,
    )
    return result.get()
