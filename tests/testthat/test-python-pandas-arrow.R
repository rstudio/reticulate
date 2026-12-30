arrow_series <- function(values, type, ...) {
  pd <- import("pandas", convert = FALSE)
  pa <- import("pyarrow", convert = FALSE)
  array <- pa$array(py_eval(values, convert = FALSE), type = type, from_pandas = FALSE)
  pd$Series(pd$arrays$ArrowExtensionArray(array), ...)
}

skip_if_no_arrow_dtype <- function() {
  skip_if_no_pandas()
  skip_if_not(py_module_available("pyarrow"))
  skip_if_not(py_has_attr(import("pandas"), "ArrowDtype"))
}

test_that("Arrow-backed pandas columns convert to R vectors", {
  skip_if_no_arrow_dtype()
  pd <- import("pandas", convert = FALSE)
  pa <- import("pyarrow", convert = FALSE)

  check <- function(values, type, expected) {
    series <- arrow_series(values, type)
    expect_identical(py_to_r(series$to_frame("x"))$x, expected)
    expect_identical(as.vector(py_to_r(series)), expected)
  }

  for (type in c("int8", "int16", "int32", "int64",
                 "uint8", "uint16", "uint32", "uint64"))
    check("[None, 1, 2]", type, c(NA, 1L, 2L))
  check("[None, True, False]", "bool", c(NA, TRUE, FALSE))
  for (type in c("string", "large_string"))
    check("[None, '', '\\u03bb']", type, c(NA, "", "\u03bb"))

  # A real NaN differs from a missing value.
  for (type in c("float32", "float64"))
    check("[1.5, None, float('nan'), float('inf')]", type, c(1.5, NA, NaN, Inf))
  np <- import("numpy", convert = FALSE)
  # A NaN with the same bits as R's NA is still a NaN.
  nan <- pa$array(np$array(c(NA_real_, 1)), from_pandas = FALSE)
  nan <- pd$Series(pd$arrays$ArrowExtensionArray(nan))
  expect_identical(is.nan(py_to_r(nan$to_frame("x"))$x), c(TRUE, FALSE))

  # Integers that don't fit in an R integer become doubles.
  check("[1, None, -2**31]", "int32", c(1, NA, -2^31))
  check("[2**53, None]", "int64", c(2^53, NA))
  check("[2**64 - 1]", "uint64", 2^64)

  # Empty columns, without any chunks
  empty <- pa$chunked_array(list(), type = "int64")
  empty <- pd$Series(pd$arrays$ArrowExtensionArray(empty))
  expect_identical(py_to_r(empty$to_frame("x"))$x, integer())
})

test_that("Arrow-backed pandas columns keep names, slices, and chunks", {
  skip_if_no_arrow_dtype()
  pd <- import("pandas", convert = FALSE)

  named <- arrow_series("[1, None]", "int64", index = c("a", "b"))
  expect_identical(py_to_r(named), c(a = 1L, b = NA))

  for (case in list(list("[1, 2, None, 3]", "int64", c(2L, NA, NA, 3L)),
                    list("[0, 1.5, float('nan'), 2]", "float64", c(1.5, NaN, NaN, 2)),
                    list("[True, False, True, False]", "bool", c(FALSE, TRUE, TRUE, FALSE)),
                    list("['a', 'b', None, 'c']", "string", c("b", NA, NA, "c")))) {
    series <- arrow_series(case[[1]], case[[2]])
    chunked <- pd$concat(list(series$iloc[py_eval("slice(1, 3)", convert = FALSE)],
                              series$iloc[py_eval("slice(2, None)", convert = FALSE)]))
    expect_identical(py_to_r(chunked$to_frame("x"))$x, case[[3]])
  }
})

test_that("other Arrow types, indexes, and categories are unchanged", {
  skip_if_no_arrow_dtype()
  pd <- import("pandas", convert = FALSE)

  expect_true(is_py_object(py_to_r(arrow_series("[b'a', None]", "binary")$to_frame("x"))$x))

  # Extension types with integer storage, and subclasses without chunks
  other <- py_run_string("
import pandas as pd, pyarrow as pa
class Metric(pa.ExtensionType):
    def __init__(self):
        import pyarrow as pa
        super().__init__(pa.int64(), 'reticulate.metric')
    def __arrow_ext_serialize__(self): return b''
    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type, serialized): return cls()
    def to_pandas_dtype(self):
        import numpy as np
        return np.dtype('int64')
class Contiguous(pd.arrays.ArrowExtensionArray):
    def __arrow_array__(self, type=None):
        return super().__arrow_array__(type).combine_chunks()
metric = pa.ExtensionArray.from_storage(Metric(), pa.array([1, None]))
df = pd.DataFrame({
    'metric': pd.arrays.ArrowExtensionArray(metric),
    'number': Contiguous(pa.array([1, None])),
    'string': Contiguous(pa.array(['a', None])),
})
", local = TRUE, convert = FALSE)$df
  for (column in as.list(py_to_r(other)))
    expect_true(is_py_object(column))

  # Labels keep every digit of integers above 2^53.
  index <- pd$Index(arrow_series("[2**53 + 1, 2**53 + 3]", "int64"))
  labels <- c("9007199254740993", "9007199254740995")
  expect_named(py_to_r(pd$Series(c(1, 2), index = index)), labels)
  expect_identical(
    levels(py_to_r(pd$Categorical$from_codes(c(0L, 1L), categories = index))),
    labels
  )
})
