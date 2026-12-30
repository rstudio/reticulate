context("closures")

test_that("R functions are converted to Python closures", {
  skip_if_no_python()
  func <- function(x, y) x - y
  pyfunc <- test$reflect(func)
  expect_equal(func(10,15), test$callFunc(pyfunc, 10,15))
})

test_that("R functions can accept named arguments from Python", {
  skip_if_no_python()
  func <- function(x, y) x - y
  pyfunc <- test$reflect(func)
  expect_equal(func(x = 15, y = 10), test$callFunc(pyfunc, y = 10, x = 15))

  invoke <- py_eval("lambda callback: callback(10, f=3)")
  expect_identical(test$invokeOnThread(invoke, function(x, f) x - f), 7L)
})

test_that("Python calls respect the random seed restored by an R callback", {
  skip_if_no_python()
  invoke <- py_eval("lambda f: f()")
  withr::local_seed(1)
  invoke(function() withr::with_seed(2, runif(1)))
  expect_identical(runif(1), withr::with_seed(1, runif(1)))
})

test_that("property access respects the random seed restored by an R callback", {
  skip_if_no_python()
  make <- py_eval("lambda f: type('Box', (), {'value': property(lambda self: f())})()")
  box <- make(function() withr::with_seed(2, runif(1)))
  withr::local_seed(1)

  expect_true(py_has_attr(box, "value"))
  expect_identical(box$value, withr::with_seed(2, runif(1)))
  expect_identical(runif(1), withr::with_seed(1, runif(1)))
})

test_that("R callbacks receive positional and keyword arguments with either conversion setting", {
  skip_if_no_python()
  invoke <- py_eval("lambda f: f(1, 2.5, label='\\u00fc\\U0001f40d')",
                    convert = FALSE)
  invoke_empty <- py_eval("lambda f: f()", convert = FALSE)

  for (convert in c(TRUE, FALSE)) {
    received <- NULL
    callback <- r_to_py(function(...) {
      received <<- list(...)
      NULL
    }, convert = convert)

    expect_true(py_is_none(invoke(callback)))
    if (!convert) {
      expect_true(all(vapply(received, is_py_object, logical(1))))
      received <- lapply(received, py_to_r)
    }
    expect_identical(received, list(1L, 2.5, label = "\u00fc\U0001f40d"))

    expect_true(py_is_none(invoke_empty(callback)))
    expect_identical(received, list())
  }
})

test_that("R callbacks reject keyword names that R cannot represent", {
  skip_if_no_python()
  invoke <- py_eval("lambda f: f(**{chr(0x1f40d): 1, '<U+0001F40D>': 2})")
  withr::local_locale(c(LC_CTYPE = "C"))
  for (convert in c(TRUE, FALSE)) {
    callback <- r_to_py(function(...) NULL, convert = convert)
    expect_error(invoke(callback), "keyword.*native encoding")
  }
})

test_that("R callbacks propagate errors converting keyword names and release the traceback", {
  skip_if_no_python()
  invoke <- py_run_string("
def invoke(f, error=ValueError):
    import weakref
    class Key(str):
        def __str__(self):
            raise error('keyword conversion failed')
    key = Key('x')
    try:
        f(**{key: 1})
    except ValueError as exc:
        return str(exc), weakref.ref(key)
    except KeyboardInterrupt:
        return 'interrupted'
", local = TRUE)$invoke
  callback <- r_to_py(function(...) NULL, convert = FALSE)
  result <- invoke(callback)
  expect_identical(result[[1L]], "keyword conversion failed")

  py_clear_last_error()
  gc()
  import("gc")$collect()
  expect_null(result[[2L]]())

  expect_identical(invoke(callback, import_builtins()$KeyboardInterrupt), "interrupted")
})

test_that("Python can catch embedded NULs in R callback arguments", {
  skip_if_no_numpy()
  invoke <- py_run_string("
def invoke(f):
    import numpy as np
    try:
        f(np.bytes_(b'a\\x00b'))
    except RuntimeError as exc:
        return str(exc)
", local = TRUE)$invoke
  expect_match(invoke(function(x) x), "Embedded NUL")
})

test_that("Python can catch callback conversion errors and release the arguments", {
  skip_if_no_numpy()
  invoke <- py_run_string("
def invoke(f, collect):
    from collections import OrderedDict
    from sys import getrefcount
    import numpy as np

    error = ValueError()
    error.call = np.bytes_(b'\\xe9')
    messages, refs = [], []
    for arg in (lambda x=chr(0): x, error, OrderedDict([(error.call, 1)])):
        before = getrefcount(arg)
        try:
            f(arg)
        except RuntimeError as exc:
            messages.append(str(exc))
        finally:
            collect()
            refs.append(getrefcount(arg) - before)
    return dict(messages=messages, refs=refs)
", local = TRUE)$invoke
  result <- invoke(function(x) NULL, function() {
    gc()
    NULL
  })
  expect_match(result$messages[1], "Embedded NUL")
  expect_match(result$messages[2:3], "Invalid UTF-8", all = TRUE)
  expect_identical(result$refs, c(0L, 0L, 0L))

  make <- py_eval("lambda: object()")
  py_to_r.python.builtin.object <- function(x) 42L
  expect_identical(make(), 42L)
})

test_that("R primitive functions can be called from Python", {
  skip_if_no_python()

  expect_identical(py_eval("r.sum(1, 2, 3)"), 6L)
  expect_identical(py_eval("r.sum(self=1, other=2)"), 3L)
  expect_identical(py_eval("r.log(100, base=10)"), 2)
  expect_identical(py_eval("lambda f: list(map(f, [-1, 2]))")(abs), 1:2)
  expect_identical(test$invokeOnThread(sum, 1L, 2L), 3L)
  expect_error(py_eval("r.sqrt('a')"), class = "python.builtin.RuntimeError")
})

test_that("Python returns the original R primitive on a round trip", {
  skip_if_no_python()

  expect_identical(py_to_r(r_to_py(sum)), sum)
  expect_identical(py_to_r(r_to_py(return, convert = TRUE)), return)
  expect_identical(py_to_r(r_to_py(list(f = sum)))$f, sum)
  expect_identical(test$reflect(sum), sum)

  box <- import("types")$SimpleNamespace(f = sum)
  expect_identical(box$f(c(TRUE, NA)), NA_integer_)
  increment <- py_eval("lambda f: lambda x: f(x) + 1")
  expect_identical(increment(sum)(2L), 3L)
})

test_that("Calling R control-flow functions from Python doesn't crash", {
  skip_if_no_python()

  call <- py_eval("lambda f, *args: f(*args)")
  expect_identical(call(return, 42L), 42L)
  expect_null(call(on.exit))
  expect_error(call(on.exit, quote(stop("on.exit error"))), "on.exit error",
               class = "python.builtin.RuntimeError")
  expect_identical(call(sum, quote(return(10L))), 10L)
  expect_error(call(missing, 1L), class = "python.builtin.RuntimeError")
  if (getRversion() >= "4.4.0")
    expect_identical(call(get("Tailcall", baseenv()), abs, -5L), 5L)
})
