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

test_that("non-singleton scalar NaNs allow string object arrays to simplify", {
  skip_if_no_numpy()
  objs <- py_run_string("
import decimal, math
import numpy as np

class SubFloat(float):
    pass

class RaiseOnNe:
    def __ne__(self, other):
        raise RuntimeError('__ne__ must not be called')

class BadFloat64(np.float64):
    def __float__(self):
        raise RuntimeError('__float__ must not be called')
    def __ne__(self, other):
        raise RuntimeError('__ne__ must not be called')

nans = [
    np.nan,
    float('nan'),
    math.nan,
    np.float64('nan'),
    np.float32('nan'),
    np.float16('nan'),
    np.longdouble('nan'),
    BadFloat64('nan'),
    None,
]
str_arrays = [np.array(['a', v, 'b'], dtype=object) for v in nans]
only_npnan = np.array([np.nan, np.nan], dtype=object)
only_fnan = np.array([float('nan'), float('nan')], dtype=object)
int_nan = np.array([1, float('nan'), 2], dtype=object)
dbl_nan = np.array([1.5, float('nan'), 2.5], dtype=object)

non_simplifying = [
    np.array(['a', complex(float('nan'), 0.0)], dtype=object),
    np.array(['a', np.datetime64('NaT')], dtype=object),
    np.array(['a', decimal.Decimal('sNaN')], dtype=object),
    np.array(['a', SubFloat('nan')], dtype=object),
    np.array(['a', np.array([1, 2])], dtype=object),
    np.array(['a', RaiseOnNe()], dtype=object),
]
", local = TRUE, convert = FALSE)

  expected <- array(c("a", NA_character_, "b"))
  for (i in seq_len(py_len(objs$str_arrays))) {
    expect_identical(py_to_r(objs$str_arrays[[i - 1L]]), expected)
  }

  expect_identical(py_to_r(objs$only_npnan), array(c(NA_character_, NA_character_)))
  expect_identical(py_to_r(objs$only_fnan), array(c(NA_character_, NA_character_)))
  expect_identical(py_to_r(objs$int_nan), array(list(1L, NaN, 2L)))
  expect_identical(py_to_r(objs$dbl_nan), array(list(1.5, NaN, 2.5)))

  for (i in seq_len(py_len(objs$non_simplifying))) {
    res <- py_to_r(objs$non_simplifying[[i - 1L]])
    expect_identical(typeof(res), "list")
    expect_identical(res[[1L]], "a")
  }
})

test_that("unpickled pandas string columns with NaN convert to character", {
  skip_if_no_pandas()
  objs <- py_run_string("
import pickle
import numpy as np
import pandas as pd

df_default_pkl = pickle.loads(pickle.dumps(pd.DataFrame({'s': ['a', np.nan, 'b']})))
df_obj_pkl = pickle.loads(pickle.dumps(
    pd.DataFrame({'s': pd.Series(['a', np.nan, 'b'], dtype='object')})
))
df_all_nan_obj = pd.DataFrame({'s': pd.Series([np.nan, np.nan], dtype='object')})
df_all_nan_pkl = pickle.loads(pickle.dumps(df_all_nan_obj))
df_int_nan = pd.DataFrame({'x': pd.Series([1, float('nan'), 2], dtype='object')})
arr_pd_na = np.array(['a', pd.NA, float('nan'), None], dtype=object)
arr_nat = np.array(['a', pd.NaT], dtype=object)

df_py_str_pkl = None
s_py_str_pkl = None
has_py_str_nan = False
try:
    dtype = pd.StringDtype('python', na_value=np.nan)
    s_py_str = pd.Series(['a', np.nan, 'b'], dtype=dtype)
    s_py_str_pkl = pickle.loads(pickle.dumps(s_py_str))
    df_py_str_pkl = pickle.loads(pickle.dumps(pd.DataFrame({'s': s_py_str})))
    has_py_str_nan = True
except TypeError:
    pass
", local = TRUE, convert = FALSE)

  expect_identical(py_to_r(objs$df_default_pkl)$s, c("a", NA_character_, "b"))
  expect_identical(py_to_r(objs$df_obj_pkl)$s, c("a", NA_character_, "b"))
  expect_identical(py_to_r(objs$df_all_nan_obj)$s, c(NA_character_, NA_character_))
  expect_identical(py_to_r(objs$df_all_nan_pkl)$s, c(NA_character_, NA_character_))
  expect_identical(py_to_r(objs$df_int_nan)$x, list(1L, NaN, 2L))
  expect_identical(py_to_r(objs$arr_pd_na), array(c("a", NA_character_, NA_character_, NA_character_)))
  expect_identical(typeof(py_to_r(objs$arr_nat)), "list")

  if (py_to_r(objs$has_py_str_nan)) {
    expect_identical(py_to_r(objs$df_py_str_pkl)$s, c("a", NA_character_, "b"))
    expect_identical(
      py_to_r(objs$s_py_str_pkl),
      setNames(array(c("a", NA_character_, "b")), as.character(0:2))
    )
  }
})

