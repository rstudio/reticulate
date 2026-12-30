# bit64::integer64 stores the bits of a C int64 in each double. Compare
# Python results with exact decimal text, never rounded R doubles.
int64 <- function(x, dim = NULL) {
  x <- bit64::as.integer64(x)
  dim(x) <- dim
  x
}

int64_text <- c("1", "-1", "0", NA, "1567447722123456785",
                "1567447722123456786", "-9223372036854775807",
                "9223372036854775807")
int64_repr <- paste0("[1, -1, 0, -9223372036854775808, 1567447722123456785, ",
                     "1567447722123456786, -9223372036854775807, ",
                     "9223372036854775807]")

expect_repr <- function(object, expected) {
  expect_identical(py_repr(object), expected)
}

test_that("integer64 vectors and arrays convert to exact Python ints", {
  skip_if_no_numpy()
  skip_if_not_installed("bit64")

  expect_repr(r_to_py(int64(int64_text)), int64_repr)
  expect_repr(r_to_py(list(a = int64(NA))), "{'a': -9223372036854775808}")
  expect_repr(r_to_py(int64(character())), "[]")

  array <- np_array(int64(int64_text))
  expect_identical(py_to_r(array$dtype$name), "int64")
  expect_repr(array$tolist(), int64_repr)
  expect_false(py_to_r(array$flags$writeable))

  m <- int64(c("1", "2", "1567447722123456785", NA), dim = c(2L, 2L))
  expected <- "[[1, 1567447722123456785], [2, -9223372036854775808]]"
  expect_repr(r_to_py(m)$tolist(), expected)
  expect_repr(np_array(m, order = "C")$tolist(), expected)
})

test_that("integer64 converts without loading bit64", {
  skip_if_no_numpy()
  skip_on_cran()

  result <- in_fresh_r({
    library(reticulate)
    # The int64 values 1 and -1 written as two 32-bit halves.
    halves <- c(1L, 0L, -1L, -1L)
    if (.Platform$endian == "big")
      halves <- c(0L, 1L, -1L, -1L)
    x <- structure(readBin(writeBin(halves, raw()), "double", 2L),
                   class = "integer64")
    a <- np_array(x)
    list(py_repr(r_to_py(x)), py_to_r(a$dtype$name), py_to_r(a$tolist()),
         isNamespaceLoaded("bit64"))
  })
  expect_identical(result, list("[1, -1]", "int64", c(1L, -1L), FALSE))
})

test_that("integer64 data frame columns become int64 pandas columns", {
  skip_if_no_pandas()
  skip_if_not_installed("bit64")

  x <- int64(c("-1", NA, "1567447722123456785"))
  m <- int64(c("-1", NA, "1567447722123456785"), dim = c(3L, 1L))
  df <- data.frame(x = x, ix = I(x), im = I(m))
  df$m <- m
  for (nullable in c(FALSE, TRUE)) {
    withr::local_options(reticulate.pandas_use_nullable_dtypes = nullable)
    py <- r_to_py(df)
    for (col in names(df)) {
      expect_identical(py_to_r(py[[col]]$dtype$name),
                       if (nullable) "Int64" else "int64", info = col)
      expect_repr(py[[col]]$astype("object")$tolist(), if (nullable)
        "[-1, <NA>, 1567447722123456785]" else
        "[-1, -9223372036854775808, 1567447722123456785]")
    }
  }
})

test_that("integer64 data frame columns keep S3 methods", {
  skip_if_no_pandas()
  skip_if_not_installed("bit64")

  methods <- asNamespace("reticulate")[[".__S3MethodsTable__."]]
  withr::defer(rm(
    list = intersect(c("r_to_py.my_int64", "r_to_py.integer64", "r_to_py.AsIs"),
                     ls(methods)),
    envir = methods
  ))
  custom <- function(x, convert = FALSE) np_array(rep("custom", length(x)))
  registerS3method("r_to_py", "my_int64", custom)
  x <- structure(int64(c("1", "2")), class = c("my_int64", "integer64"))
  df_sub <- data.frame(x = seq_along(x))
  df_sub$x <- x
  expect_repr(r_to_py(df_sub)$x$tolist(), "['custom', 'custom']")

  registerS3method("r_to_py", "AsIs", custom)
  df_asis <- data.frame(
    x = I(int64(c("1", "2"))),
    m = I(int64(c("1", "2"), dim = 2:1))
  )
  expect_repr(r_to_py(df_asis)$values$tolist(),
              "[['custom', 'custom'], ['custom', 'custom']]")
  rm(list = "r_to_py.AsIs", envir = methods)

  registerS3method("r_to_py", "integer64", custom)
  df <- data.frame(x = int64(c("1", "2")))
  df$m <- int64(c("1", "2"), dim = 2:1)
  expect_repr(r_to_py(df)$values$tolist(),
              "[['custom', 'custom'], ['custom', 'custom']]")
})

test_that("integer64 keys and slices stay exact", {
  skip_if_no_numpy()
  skip_if_not_installed("bit64")

  # A single integer64 with a dim is still a scalar key.
  x <- r_to_py(list("a", "b", "c"))
  for (i in list(int64("1"), int64("1", dim = 1L))) {
    expect_identical(py_to_r(x[i]), "b")
    expect_identical(py_to_r(x[[i]]), "b")
    expect_repr(x[i:2], "['b']")
  }
  expect_identical(py_to_r(x[[int64("-1")]]), "c")

  big <- int64("1567447722123456785", dim = 1L)
  big2 <- int64("1567447722123456786")
  for (d in list(py_eval("{}", convert = FALSE),
                 import("collections", convert = FALSE)$UserDict())) {
    d[big] <- "a"
    d[big2] <- "b"
    expect_identical(py_to_r(d[big]), "a")
    expect_identical(py_to_r(d[[big]]), "a")
    expect_identical(py_to_r(d[[big2]]), "b")
    d[big2] <- NULL
    expect_repr(if (inherits(d, "python.builtin.dict")) d else d$data,
                "{1567447722123456785: 'a'}")
    d[big] <- NULL
    expect_identical(length(d), 0L)
  }

  expect_repr(py_slice(int64("1"), big, int64("-1")),
              "slice(1, 1567447722123456785, -1)")
  expect_repr(np_array(0:9)[int64("2"):int64("8"):int64("3")]$tolist(), "[2, 5]")
})

# expect_identical() compares integer64 as doubles, where NA is -0 and equals
# 0. Compare missing values and exact text instead.
expect_int64 <- function(actual, expected, dim = NULL) {
  expect_s3_class(actual, "integer64")
  expect_identical(dim(actual), dim)
  expect_identical(as.vector(is.na(actual)), is.na(expected))
  expect_identical(as.vector(as.character(actual)), expected)
}

test_that("Python ints can convert to integer64", {
  skip_if_no_python()
  skip_if_not_installed("bit64")
  withr::local_options(reticulate.int64_as_bit64 = TRUE)

  # Ints that fit in an R integer are unchanged, and -2^31 stays missing.
  expect_identical(py_eval("[2**31 - 1, -2**31]"), c(.Machine$integer.max, NA))
  expect_int64(py_eval("-2**31 - 1"), "-2147483649")
  expect_int64(py_eval("2**53 + 1"), "9007199254740993")
  expect_int64(py_eval("[-2**31, 2**63 - 1, -2**63 + 1]"),
               c(NA, "9223372036854775807", "-9223372036854775807"))

  # Outside the range of integer64, where -2^63 is NA, ints stay doubles.
  expect_identical(py_eval("[2**63, -2**63]"), c(2^63, -2^63))
  expect_identical(py_eval("[-2**31, 2**40, -2**63]"), c(NA, 2^40, -2^63))
  expect_error(py_eval("[2**40, 10**400]"), "OverflowError")

  withr::local_options(reticulate.int64_as_bit64 = FALSE)
  expect_identical(py_eval("[1, 2**40]"), c(1, 2^40))
})

test_that("NumPy int64 can convert to integer64", {
  skip_if_no_numpy()
  skip_if_not_installed("bit64")
  withr::local_options(reticulate.int64_as_bit64 = TRUE)
  np <- function(code) py_eval(paste0("__import__('numpy').", code), convert = FALSE)

  expect_int64(py_to_r(np("array([1, 0, -2**63, 2**63 - 1])")),
               c("1", "0", NA, "9223372036854775807"), dim = 4L)
  expect_int64(py_to_r(np("array([], dtype='int64')")), character(), dim = 0L)
  expect_int64(py_to_r(np("longlong(-2**63 + 1)")), "-9223372036854775807")

  m <- np("arange(6, dtype='int64').reshape(2, 3) + 2**53")
  expected <- as.character(int64("9007199254740992") + c(0L, 3L, 1L, 4L, 2L, 5L))
  expect_int64(as.vector(m), expected)
  expect_identical(as.vector(m, "character"), expected)
  small <- np("arange(3, dtype='int64')")
  expect_identical(as.vector(small, "integer"), 0:2)
  expect_identical(as.vector(small, "double"), c(0, 1, 2))

  for (array in list(m, m$copy(order = "F"), m$astype(">i8")))
    expect_int64(py_to_r(array), expected, dim = 2:3)
  expect_int64(py_to_r(py_get_item(m, tuple(py_slice(), py_slice(NULL, NULL, 2L)))),
               expected[c(1, 2, 5, 6)], dim = c(2L, 2L))
  expect_identical(py_to_r(np("array([2**64 - 1], dtype='uint64')")), array(2^64))
})

test_that("NumPy dimensions and lengths stay numeric with integer64 enabled", {
  skip_if_no_numpy()
  skip_if_not_installed("bit64")
  skip_if(.Machine$sizeof.pointer < 8L)
  withr::local_options(reticulate.int64_as_bit64 = TRUE)

  # Broadcasting uses one scalar, even for a long array.
  x <- py_eval("__import__('numpy').broadcast_to(0, (2**31, 1))", convert = FALSE)
  expect_identical(length(x), 2^31)
  expect_identical(dim(x), c(2^31, 1))
  expect_match(capture.output(str(x)), "shape(2147483648,1)", fixed = TRUE)
})

test_that("pandas int64 values and labels can convert to integer64", {
  skip_if_no_pandas()
  skip_if_not_installed("bit64")
  withr::local_options(reticulate.int64_as_bit64 = TRUE)

  py <- py_run_string(local = TRUE, convert = FALSE, "
import pandas as pd
big = [1567447722123456785, 1567447722123456786]
df = pd.DataFrame({
  'plain': big,
  'nullable': pd.array([big[0], None], dtype='Int64'),
  'unsigned': pd.array([2**64 - 1, None], dtype='UInt64'),
}, index=big)
s = pd.Series(big, index=['a', 'b'])
")
  big <- c("1567447722123456785", "1567447722123456786")
  df <- py_to_r(py["df"])
  expect_int64(df$plain, big)
  expect_int64(df$nullable, c(big[1], NA))
  expect_identical(df$unsigned, c(2^64, NA))
  expect_identical(rownames(df), big)
  expect_int64(py_to_r(py["df"]$iloc[0:0])$nullable, character())
  expect_int64(unname(py_to_r(py["s"])), big, dim = 2L)

  # Labels stay exact, including -2^63, which pandas doesn't mark missing,
  # and shifted range labels past 2^63 - 1. Default, small, duplicate and
  # missing labels give the usual row names.
  pd <- import("pandas", convert = FALSE)
  row_names <- function(index) {
    index <- py_eval(paste0("__import__('pandas').", index), convert = FALSE)
    .row_names_info(py_to_r(pd$DataFrame(dict(x = 1:2), index = index)), 0L)
  }
  expect_identical(row_names("RangeIndex(2)"), c(NA, -2L))
  expect_identical(row_names("RangeIndex(5, 7)"), c("6", "7"))
  expect_identical(row_names("Index([99999, 100002])"), c(99999L, 100002L))
  expect_identical(row_names("Index([2**40, 2**40])"), c(NA, -2L))
  expect_identical(row_names("Index([-2**63, 1])"), c("-9223372036854775808", "1"))
  expect_identical(row_names("RangeIndex(2**63 - 2, 2**63)"),
                   c("9223372036854775807", "9223372036854775808"))
  expect_identical(row_names("Index([2**53 + 1, 2**53 + 2], dtype='Int64')"),
                   c("9007199254740993", "9007199254740994"))
  expect_identical(row_names("Index([2**53 + 1, None], dtype='Int64')"), c(NA, -2L))
})

test_that("Arrow int64 can convert to integer64", {
  skip_if_no_pandas()
  skip_if_not(py_module_available("pyarrow"))
  skip_if_not_installed("bit64")
  withr::local_options(reticulate.int64_as_bit64 = TRUE)

  py <- py_run_string(local = TRUE, convert = FALSE, "
import pandas as pd
df = pd.DataFrame({
  'x': pd.array([1567447722123456785, None], dtype='int64[pyarrow]'),
  'u': pd.array([2**64 - 1, None], dtype='uint64[pyarrow]'),
}, index=pd.Index([2**53 + 1, 2**53 + 2], dtype='int64[pyarrow]'))
")
  df <- py_to_r(py["df"])
  expect_int64(df$x, c("1567447722123456785", NA))
  expect_identical(df$u, c(2^64, NA))
  expect_identical(rownames(df), c("9007199254740993", "9007199254740994"))
})

test_that("integer64 conversion loads bit64 without attaching it", {
  skip_if_no_python()
  skip_if_not_installed("bit64")
  skip_on_cran()

  result <- in_fresh_r({
    library(reticulate)
    options(reticulate.int64_as_bit64 = TRUE)
    x <- py_eval("2**40")
    list(format(x), isNamespaceLoaded("bit64"), "package:bit64" %in% search())
  })
  expect_identical(result, list("1099511627776", TRUE, FALSE))
})

test_that("integer64 conversion explains that it needs bit64", {
  skip_if_no_pandas()
  skip_on_cran()

  result <- in_fresh_r({
    library(reticulate)
    options(reticulate.int64_as_bit64 = TRUE)
    pd <- import("pandas", convert = FALSE)
    main <- py_run_string("
def call(f):
    out = []
    try:
        f(2**40)
    except Exception as e:
        out.append(str(e))
    finally:
        out.append('finally')
    return out
")
    # Hide bit64 once Python and pandas are loaded.
    .libPaths(.Library)
    if (requireNamespace("bit64", quietly = TRUE))
      return(NULL)
    error <- function(expr) tryCatch(expr, error = conditionMessage)
    list(py_eval("2**31 - 1"), error(py_eval("2**40")), main$call(identity),
         error(py_to_r(pd$DataFrame(index = pd$Index(c(55L, 99L))))))
  })
  skip_if(is.null(result), "bit64 is installed in R's own library")
  expect_identical(result[[1]], .Machine$integer.max)
  expect_identical(result[[3]][[2]], "finally")
  for (message in c(result[[2]], result[[3]][[1]], result[[4]]))
    expect_match(message, "requires the `bit64` package", fixed = TRUE)
})
