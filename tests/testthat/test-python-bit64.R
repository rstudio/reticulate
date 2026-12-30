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
    list(py_repr(r_to_py(x)), py_repr(np_array(x)), isNamespaceLoaded("bit64"))
  })
  expect_identical(result, list("[1, -1]", "array([ 1, -1])", FALSE))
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
  expect_repr(r_to_py(data.frame(x = x))$x$tolist(), "['custom', 'custom']")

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
