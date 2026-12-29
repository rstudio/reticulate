context("objects")

test_that("$ releases converted attributes but keeps explicit Python references", {
  skip_if_no_python()
  raw <- py_eval("type('Box', (), {'data': [1, 2, 3]})()", convert = FALSE)
  box <- py_to_r(raw)
  data <- py_get_attr(box, "data")
  refcount <- import("sys")$getrefcount

  before <- refcount(data)
  result <- box$data
  expect_identical(refcount(data), before)
  expect_identical(result, 1:3)

  expect_identical(py_id(raw$data), py_id(data))
})

test_that("attribute access finds py_to_r methods local to the caller", {
  skip_if_no_python()
  module <- import("types")$ModuleType("example")
  module$child <- py_eval("type('AttrValue', (), {'value': 42})()")
  py_to_r.__main__.AttrValue <- function(x) x$value

  expect_identical(module$child, 42L)
  expect_identical(module[["child"]], 42L)
})

test_that("brackets read a property only when the item is missing", {
  skip_if_no_python()
  x <- py_run_string("
class Example:
    reads = 0
    lookups = 0
    items = {'value': None}
    @property
    def value(self):
        self.reads += 1
        return self.reads
    @property
    def __getitem__(self):
        self.lookups += 1
        return self.items.__getitem__
x = Example()
", local = TRUE)$x

  expect_null(x[["value"]])
  expect_identical(x$reads, 0L)
  expect_identical(x$lookups, 1L)
  x$items <- dict()
  expect_identical(x[["value"]], 1L)
  expect_identical(x["value"], 2L)
  expect_error(x[["missing"]], class = "python.builtin.KeyError")
})

test_that("brackets pass character vectors to Python as item keys", {
  skip_if_no_python()
  x <- py_run_string("
class Example:
    reads = 0
    @property
    def value(self):
        self.reads += 1
        return self.reads
    def __getitem__(self, key):
        if 'value' in key:
            raise KeyError(key)
        return repr(key)
x = Example()
", local = TRUE)$x

  expect_identical(x[c("a", "b")], "['a', 'b']")
  expect_identical(x[[c("a", "b")]], "['a', 'b']")
  expect_identical(x[c(first = "a", second = "b")], "['a', 'b']")
  expect_identical(x[[c(first = "a", second = "b")]], "['a', 'b']")
  expect_identical(x[character()], "[]")
  expect_identical(x[[character()]], "[]")

  # A single string, including NA, stays a scalar key.
  expect_identical(x["a"], "'a'")
  expect_identical(x[["a"]], "'a'")
  expect_identical(x[NA_character_], "'NA'")
  expect_identical(x[[NA_character_]], "'NA'")

  # Only a single string can fall back to an attribute.
  expect_error(x[c("value", "a")], class = "python.builtin.KeyError")
  expect_error(x[[c("value", "a")]], class = "python.builtin.KeyError")
  expect_identical(x$reads, 0L)
  expect_identical(x["value"], 1L)
  expect_identical(x[["value"]], 2L)

  object <- py_eval("object()")
  expect_error(object[c("a", "b")], class = "python.builtin.TypeError")
  expect_error(object[[c("a", "b")]], class = "python.builtin.TypeError")
})

test_that("indexing a Python class binds its item getter once", {
  skip_if_no_python()
  cls <- py_run_string("
class Meta(type):
    @property
    def __getitem__(cls):
        cls.calls += 1
        return lambda key: cls.calls
class Example(metaclass=Meta):
    calls = 0
", local = TRUE)$Example

  expect_identical(cls[["key"]], 1L)
})

test_that("brackets preserve the value of numeric keys", {
  skip_if_no_python()
  x <- py_run_string("
class Echo:
    def __getitem__(self, key):
        return repr(key)
x = Echo()
", local = TRUE)$x

  expect_key <- function(key, expected) {
    expect_no_warning(actual <- c(x[key], x[[key]]))
    expect_identical(actual, c(expected, expected))
  }

  # whole numbers become Python integers
  expect_key(2L, "2")
  expect_key(2, "2")
  expect_key(0, "0")
  expect_key(-0.0, "0")
  expect_key(-1, "-1")
  expect_key(c(0L, 2L), "[0, 2]")
  expect_key(c(1, 2), "[1, 2]")
  expect_key(.Machine$integer.max, "2147483647")
  expect_key(2^31, "2147483648")
  expect_key(2^80, "1208925819614629174706176")
  expect_key(-1e10, "-10000000000")
  expect_key(array(1e10), "10000000000")
  expect_key(array(1:2), "[1, 2]")

  # other doubles are unchanged
  expect_key(0.5, "0.5")
  expect_key(-1.5, "-1.5")
  expect_key(c(1, 1.5), "[1.0, 1.5]")
  expect_key(NA_real_, "nan")
  expect_key(NaN, "nan")
  expect_key(Inf, "inf")
  expect_key(-Inf, "-inf")
  expect_key(c(1, NA), "[1.0, nan]")
  expect_key(c(1e10, 2e10), "[10000000000.0, 20000000000.0]")
  expect_key(numeric(), "[]")

  # Classed numeric keys and explicit item access keep their usual coercions.
  expect_key(structure(1.5, class = "key"), "1")
  expect_identical(py_to_r(py_get_item(x, 2)), "2.0")

  # tuples and slices
  expect_identical(x[0, 0.5], "(0, 0.5)")
  expect_identical(x[, 1], "(slice(None, None, None), 1)")
  expect_identical(x[0:2], "slice(0, 2, None)")
})

test_that("py_list_attributes() marks non-ASCII names as UTF-8", {
  skip_if_no_python()
  obj <- py_eval("type('Example', (), {'__dir__': lambda self: ['caf\\u00e9']})()")
  attrs <- py_list_attributes(obj)
  expect_identical(attrs, "caf\u00e9")
  expect_identical(Encoding(attrs), "UTF-8")
})

test_that("the length of a Python object can be computed", {
  skip_if_no_python()

  m <- py_eval("[1, 2, 3]", convert = FALSE)
  expect_equal(length(m), 3L)

  x <- py_eval("None", convert = FALSE)
  expect_identical(length(x), 0L)
  expect_identical(py_bool(x), FALSE)
  expect_error(py_len(x), "'NoneType' has no len()")

  x <- py_eval("object()", convert = FALSE)
  expect_identical(length(x), 1L)
  expect_identical(py_bool(x), TRUE)
  expect_error(py_len(x), "'object' has no len()")

})

test_that("python objects with a __setitem__ method can be used", {
  skip_if_no_python()

  library(reticulate)
  py_run_string('
class M:
  def __getitem__(self, k):
    return "M"
')

  m <- py_eval('M()', convert = TRUE)
  expect_equal(m[1], "M")

  m <- py_eval('M()', convert = FALSE)
  expect_equal(m[1], r_to_py("M"))

})


test_that("py_id() returns unique strings; #1216", {
  skip_if_no_python()

  pypy_id <- py_eval("lambda x: str(id(x))")
  o <- py_eval("object()")
  id <- pypy_id(o)
  expect_identical(py_id(o), pypy_id(o))
  expect_identical(py_id(o), id)

  expect_false(py_id(py_eval("object()")) == py_id(py_eval("object()")))
  expect_true(py_id(py_eval("object")) == py_id(py_eval("object")))
})



test_that("subclassed lists can be converted", {
  skip_if_no_python()

  # modeled after tensorflow ListWrapper() class,
  # automatically applied to all keras and tf modules and models
  # which may contain trackable resources (tensors)
  # https://github.com/tensorflow/tensorflow/blob/r2.12/tensorflow/python/trackable/data_structures.py#L452-L456
  List <- py_run_string("
from collections.abc import Sequence
class List(Sequence, list):
  def __init__(self, *args):
    self._storage = list(args)

  def __getitem__(self, x):
    return self._storage[x]

  def __len__(self):
    return len(self._storage)
")$List

  expect_contains(class(List(1,2,3)),
                  c("__main__.List",
                    "collections.abc.Sequence",
                    "python.builtin.list",
                    "python.builtin.object"))

  py_bt_list <- import_builtins()$list
  expect_identical(py_bt_list(List(1, 2, "3")), list(1, 2, "3"))

})


test_that("wrapt.ProxyObject dicts can be converted", {
  skip_if_no_python()
  skip_if(!py_module_available("wrapt"))

  # something similar to tensorflow _DictWrapper() class
  # https://github.com/tensorflow/tensorflow/blob/r2.12/tensorflow/python/trackable/data_structures.py#L784
  Dict <- py_run_string("

import wrapt
class Dict(wrapt.ObjectProxy):
  pass

assert isinstance(Dict({}), dict)

")$Dict

  classes <- class(Dict(dict()))
  # This unit test is somewhat clunky because in Python 3.13, the precedence
  # between class data descriptors and regular attributes has changed. This has
  # consequences for classes like wrapt.ObjectProxy that use metaclasses in
  # __new__ in two ways:
  #
  # 1. Dict.__module__ fails to resolve correctly
  # 2. inspect.getmro(Dict) return value changes.
  #
  # Python < 3.13:
  # - Dict.__module__ returns "__main__" correctly.
  # - inspect.getmro(type(Dict({})) does not contain `NewBase`
  # - We can build an R class vector as:
  #     classes <- c("__main__.Dict", "ObjectProxy", "python.builtin.object")
  #
  # Python >= 3.13:
  # - Dict.__module__ returns <property object at 0x133f7e5c0>
  # - Dict(dict()).__module__ raises:
  #     AttributeError: 'dict' object has no attribute '__module__'. Did you mean:
  #     '__reduce__'?
  # - Note: dict.__module__ still returns 'builtins', the above Exceptoin is a
  #   metaclass/ObjectProxy issue
  # - So for metaclasses like this we do the best we can and try to resolve
  #   __module__ from the type(type(cls)) and build an R class vector as:
  #      classes <- c("wrapt.wrappers.Dict", "wrapt.wrappers.ObjectProxy", "wrapt.wrappers.NewBase",
  #                   "python.builtin.object")
  #   (we could instead fail earlier and instead build:
  #      classes <- c("Dict", "ObjectProxy", "NewBase", "python.builtin.object")
  #    it's not clear which is a better approach)

  expect_true(grepl("Dict$", classes[1]))
  expect_true(grepl("ObjectProxy$", classes[2]))
  expect_equal(tail(classes, 1), "python.builtin.object")

  x <- list("abc" = 1:3)
  py_bt_dict <- import_builtins()$dict
  expect_identical(py_bt_dict(Dict(x)), x)

})


test_that("capsules can be freed by other threads", {
  skip_if_no_python()

  free_py_capsule_on_other_thread <- py_run_string("
import threading
capsule = None

def free_py_capsule_on_other_thread():
  def free():
    global capsule
    del capsule
  t = threading.Thread(target=free)
  t.start()
  t.join()

  ", convert = FALSE)$free_py_capsule_on_other_thread

  e <- new.env(parent = emptyenv())
  e_finalized <- FALSE
  reg.finalizer(e, function(e) { e_finalized <<- TRUE })
  py$capsule <- reticulate:::py_capsule(e)
  remove(e)
  gc()

  expect_false(e_finalized)

  expect_no_error({
    # gctorture()

    py_call(free_py_capsule_on_other_thread)

    gc()
    # gctorture(FALSE)
  })

  expect_true(e_finalized)

})


test_that("py_to_r() generics are found from R functions called in Python", {
  skip_if_no_python()


  py_new_callback_caller <- py_run_string("
def py_new_callback_caller(callback):
    def callback_caller(*args, **kwargs):
        callback(*args, **kwargs)
    return callback_caller
", local = TRUE)$py_new_callback_caller

  r_callback <- function(x) {
    expect_false(is_py_object(x))
    expect_identical(x, list(a = 42))
    x
  }
  callback_caller <- py_new_callback_caller(r_callback)


  # simple type conversion handled in py_to_r_cpp
  d <- list(a = 42)
  callback_caller(d) # list() -> dict() -> list()

  # conversion via package S3 method
  od <- import("collections", convert = FALSE)$OrderedDict(d)
  callback_caller(od)

  # conversion via user S3 method
  # ideally we would test by just defining `py_to_r.__main__.MyFoo` in the calling
  # env like this:
  #   (function() {
  #     py_to_r.__main__.MyFoo <- function(x) list(a = 42)
  #     callback_caller(new_MyFoo())
  #   })()
  #
  # unfortunately, our ability to infer the userenv needs a little work.
  # we register the S3 method directly as an alternative.
  new_MyFoo <- py_eval("type('MyFoo', (), {})")
  registerS3method("py_to_r", "__main__.MyFoo", function(x) list(a = 42),
                   asNamespace("reticulate"))
  new_MyFoo <- py_eval("type('MyFoo', (), {})")
  callback_caller(new_MyFoo())

})
