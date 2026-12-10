# Windows CPython before 3.7.2 starts with the R executable in sys.executable.
# Give the standard site module the venv executable before it reads pyvenv.cfg.
import os
import sys

sys.executable = os.environ.pop("__PYVENV_LAUNCHER__")
# Remove this directory from the import path and the path inherited by children.
sys.path.remove(os.path.dirname(__file__))
os.environ["PYTHONPATH"] = os.environ["PYTHONPATH"].split(os.pathsep, 1)[1]
del sys.modules["site"]
import site
