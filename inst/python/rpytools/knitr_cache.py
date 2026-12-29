"""Python bindings saved with knitr's cached chunk output."""

import ast
import datetime
import io
import marshal
import sys
import warnings
from collections.abc import Iterator
from importlib import import_module
from importlib.util import MAGIC_NUMBER
from types import CodeType, FunctionType, ModuleType

import dill

import __main__

# types.CapsuleType is only available since Python 3.13.
CapsuleType = type(datetime.datetime_CAPI)

# Check the cache format and Python bytecode version before unpickling.
CACHE_HEADER = b"reticulate\x02" + MAGIC_NUMBER


class ChunkPickler(dill.Pickler):
    def __init__(self, stream: io.BytesIO, definitions: dict) -> None:
        super().__init__(stream, recurse=False)
        self.definitions = definitions

    def persistent_id(self, obj: object) -> "str | bytes | list[str] | None":
        if issubclass(type(obj), ModuleType):
            # dill can copy a module's entire namespace, including __main__.
            # Restore imports without replacing the current session's state.
            if sys.modules.get(obj.__name__) is not obj:
                raise TypeError(f"Cannot cache unregistered module {obj.__name__!r}")
            return obj.__name__
        if type(obj) is CapsuleType:
            # dill would save native pointers, including R callbacks, by address.
            raise TypeError("Cannot cache a Python capsule")
        if issubclass(type(obj), io.IOBase) and not isinstance(
            obj, (io.BytesIO, io.StringIO)
        ):
            # dill reopens even a closed file in its original mode, including "w".
            raise TypeError("Cannot cache a file handle")
        if type(obj) is CodeType:
            # Use Python's bytecode format. dill 0.4.1 still reads co_lnotab,
            # which was removed in Python 3.15.
            return marshal.dumps(obj)
        aliases = self.definitions.get(id(obj))
        if aliases is not None:
            return aliases
        if (
            type(obj) is type
            and obj.__base__ is tuple
            and "_fields" in vars(obj)
            and obj.__module__ == "__main__"
        ):
            # dill rebuilds named tuples from their fields, losing methods
            # and annotations. Instances can refer to an earlier definition.
            raise TypeError(f"Define named tuple {obj.__name__} in an uncached chunk.")
        return None


class ChunkUnpickler(dill.Unpickler):
    def persistent_load(self, data: "str | bytes | list[str]") -> object:
        if isinstance(data, str):
            return import_module(data)
        if isinstance(data, bytes):
            return marshal.loads(data)
        # cache.vars may restore only one alias. Another name can still
        # refer to a different definition from an earlier chunk.
        namespace = vars(__main__)
        matches = [namespace[name] for name in data if name in namespace]
        if not matches or any(obj is not matches[0] for obj in matches):
            reason = "Ambiguous" if matches else "Missing"
            raise dill.UnpicklingError(
                f"{reason} Python definition: {', '.join(data)}. "
                "Cache the definition and its uses together."
            )
        return matches[0]


def target_names(target: ast.AST) -> "Iterator[str]":
    # Subscripts and attributes change an object without binding a name.
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List, ast.Starred)):
        for child in ast.iter_child_nodes(target):
            yield from target_names(child)


def direct_bindings(statements: "list[ast.stmt]") -> "Iterator[str]":
    # A direct assignment or repeated import can bind the same object again.
    # For control flow, rely on changes to the namespace during execution.
    for node in statements:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    yield alias.asname or alias.name.partition(".")[0]
                elif node.module in sys.modules:
                    module = vars(sys.modules[node.module])
                    public = (key for key in module if not key.startswith("_"))
                    yield from module.get("__all__", public)
        elif (
            isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign))
            and node.value is not None
        ):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                yield from target_names(target)


def import_paths(statements: "list[ast.stmt]") -> "Iterator[str]":
    # A submodule mentioned inside a function or branch may have been
    # loaded by another chunk. Only inspect top-level imports here.
    for node in statements:
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
            for alias in node.names:
                yield f"{node.module}.{alias.name}"


def loaded_submodules(statements: "list[ast.stmt]", bindings: dict) -> list:
    # "import a.b" and "from a import b" can load b even if only a
    # (or an alias for a) is selected for caching.
    selected = {id(value) for value in bindings.values()}
    modules = []
    for path in import_paths(statements):
        if path not in sys.modules:
            continue
        parent = path
        while "." in parent:
            parent = parent.rpartition(".")[0]
            if parent in sys.modules and id(sys.modules[parent]) in selected:
                modules.append(sys.modules[path])
                break
    return modules


class Chunk:
    def __init__(self, tree: ast.Module) -> None:
        self.before = vars(__main__).copy()
        self.statements = tree.body

    def failed(self, first: int, last: int) -> None:
        # Only keep changes we can observe for a failed snippet.
        self.statements = [
            node for node in self.statements if not first <= node.lineno <= last
        ]

    def dump(self, names: "list[str] | None") -> bytearray:
        # Release the old bindings when this call returns, even if R still
        # holds the Chunk object.
        before = self.before
        del self.before
        namespace = vars(__main__)
        if names is None:
            assigned = set(direct_bindings(self.statements))
            values = {
                name: value
                for name, value in namespace.items()
                if name in assigned or name not in before or before[name] is not value
            }
        else:
            values = {name: namespace[name] for name in names if name in namespace}
        modules = loaded_submodules(
            self.statements, namespace if names is None else values
        )

        # Refer back to earlier definitions so instances and their classes
        # still share the same type when restored from separate chunks.
        selected = {id(value) for value in values.values()}
        definitions = {}
        for name, value in before.items():
            if id(value) in selected or namespace.get(name) is not value:
                continue
            if (
                issubclass(type(value), (type, FunctionType))
                and value.__module__ == "__main__"
            ):
                definitions.setdefault(id(value), []).append(name)
        stream = io.BytesIO()
        stream.write(CACHE_HEADER)
        try:
            # A warning can mean dill wrote a reference to a definition
            # that will not exist in a fresh session.
            with warnings.catch_warnings():
                warnings.simplefilter("error", dill.PicklingWarning)
                ChunkPickler(stream, definitions).dump((modules, values))
        except Exception as error:
            # Serializers can invoke user code, including deferred annotations.
            raise dill.PicklingError(
                f"{error}\nUse cache.vars to select serializable variables "
                "or set cache = FALSE."
            ) from error
        return bytearray(stream.getbuffer())


def load_chunk(data: bytearray) -> None:
    stream = io.BytesIO(data)
    if stream.read(len(CACHE_HEADER)) != CACHE_HEADER:
        raise ValueError(
            "This cache is incompatible with the current version of Python or reticulate. "
            "Rebuild it with cache.rebuild = TRUE."
        )
    _, values = ChunkUnpickler(stream).load()
    vars(__main__).update(values)
