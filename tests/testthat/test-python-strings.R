context("strings")

test_that("py_unicode preserves Unicode strings", {
  skip_if_no_python()
  value <- "\u00fc\U0001f40d"
  converted <- py_unicode(value)
  expect_s3_class(converted, "python.builtin.str")
  expect_identical(py_to_r(converted), value)
})

test_that("r_to_py() reports invalid UTF-8 and clears the Python error", {
  skip_if_no_python()
  bad <- rawToChar(as.raw(0xff))
  Encoding(bad) <- "UTF-8"
  expect_error(r_to_py(bad), class = "python.builtin.UnicodeDecodeError")
  expect_error(r_to_py(c("ok", bad, bad)), class = "python.builtin.UnicodeDecodeError")
  invoke <- py_eval("lambda f: f()")
  expect_error(invoke(function() bad), class = "python.builtin.UnicodeDecodeError")
  expect_identical(py_eval("1 + 1"), 2L)
})

test_that("r_to_py() reuses repeated strings and preserves missing values", {
  skip_if_no_numpy()
  latin1 <- iconv("caf\u00e9", "UTF-8", "latin1")
  x <- rep(c(latin1, latin1, "\u03bb", "", "NA", NA_character_), 100L)
  shared <- py_eval("lambda x: x[0] is x[1]")

  values <- r_to_py(x)
  expect_true(shared(values))
  expect_identical(py_to_r(values), replace(x, is.na(x), "NA"))

  values <- r_to_py(array(x))
  expect_true(shared(values))
  expect_identical(py_to_r(values), array(x))
})

test_that("Unicode strings are handled by py_str", {
  skip_if_no_python()
  skip_on_cran()
  skip_on_os("windows")
  main <- py_run_string("x = u'\\xfc'", convert = FALSE)
  expect_equal(py_str(main$x), "ü")
})

test_that("py_str() uses Python's representation of NumPy bytes", {
  skip_if_no_numpy()
  np <- import("numpy", convert = FALSE)
  x <- np$bytes_(as.raw(c(0x61, 0, 0xff)))
  expect_identical(py_str(x), "b'a\\x00\\xff'")
})

test_that("subclassed strings convert", {
  skip_if_no_python()
  skip_on_cran()

  # https://github.com/rstudio/reticulate/issues/1348
  # https://github.com/fastai/fastcore/blob/master/fastcore/basics.py#L1015
  strings <- py_run_string("
class PrettyString(str):
    def __str__(self): return 'formatted'
    def __repr__(self): return self
class Command(PrettyString):
    def __call__(self): return 1
x = PrettyString('abc_xyz')
command = Command('run')
nul = Command('a\\x00b')
", local = TRUE, convert = FALSE)
  expect_identical(py_str(strings$x), "formatted")
  expect_identical(py_repr(strings$x), "abc_xyz")
  expect_identical(as.character(strings$x), "abc_xyz")
  expect_identical(as.character(strings$command), "run")
  expect_error(as.character(strings$nul), "Embedded NUL")

  # Automatic conversion of a call result must keep the command callable.
  command <- py_eval("lambda x: x")(strings$command)
  expect_identical(command(), 1L)
})

test_that("a Python float NaN is a missing value in an array of strings", {
  skip_if_no_numpy()
  arrays <- py_run_string("
import numpy as np, pickle
nans = [np.nan, pickle.loads(pickle.dumps(np.nan)), np.float64('nan')]
strings = []
for x in nans:
    strings.append(np.array(['a', x, 'b'], dtype=object))
numbers = np.array([1, nans[1]], dtype=object)
", local = TRUE)
  for (x in arrays$strings)
    expect_identical(x, array(c("a", NA, "b")))
  expect_identical(arrays$numbers, array(list(1L, NaN)))
})

test_that("unpickled pandas string columns convert to character vectors", {
  skip_if_no_pandas()
  df <- py_run_string("
import pandas as pd, pickle
df = pd.DataFrame({'x': pd.Series(['a', float('nan')], dtype='object')})
df = pickle.loads(pickle.dumps(df))
", local = TRUE)$df
  expect_identical(df$x, c("a", NA))
})
