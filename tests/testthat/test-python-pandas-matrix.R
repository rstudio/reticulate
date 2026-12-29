test_that("one-column matrices in data frames convert like vectors", {
  skip_if_no_pandas()

  df <- data.frame(id = 1:3)
  df$x <- scale(cbind(score = c(1, 2, 3)))
  before <- unserialize(serialize(df, NULL))
  expect_identical(py_to_r(r_to_py(df))$x, c(-1, 0, 1))
  expect_identical(dim(r_to_py(df$x)), c(3L, 1L))
  # The dimensions, dimnames and scaling attributes stay on the R column.
  expect_identical(df, before)

  # data.frame() expands a plain matrix, but `$<-` and I() keep it.
  expect_identical(py_to_r(r_to_py(data.frame(x = matrix(1:3))))$x, 1:3)

  empty <- data.frame(id = integer())
  empty$x <- matrix(numeric(), ncol = 1L)
  expect_identical(py_to_r(r_to_py(empty))$x, numeric())

  bytes <- as.raw(c(0, 255))
  actual <- r_to_py(data.frame(x = I(matrix(bytes))))
  expect_true(py_to_r(actual$equals(r_to_py(data.frame(x = bytes)))))

  # Nullable strings need pandas 1.5.
  pandas_version <- numeric_version(import("pandas")$`__version__`)
  for (nullable in c(FALSE, if (pandas_version >= "1.5") TRUE)) {
    withr::local_options(reticulate.pandas_use_nullable_dtypes = nullable)
    for (values in list(c(NA, 1.5), c(NA, 1L), c(NA, TRUE), c(NA, "a"))) {
      for (n in 1:2) {
        expected <- data.frame(id = seq_len(n))
        expected$x <- values[seq_len(n)]
        expected <- r_to_py(expected)
        for (wrap in list(identity, I)) {
          actual <- data.frame(id = seq_len(n))
          actual$x <- wrap(matrix(values[seq_len(n)], ncol = 1L))
          actual <- r_to_py(actual)
          info <- paste(typeof(values), n, nullable, class(wrap(1))[[1L]])
          expect_true(py_to_r(actual$equals(expected)), info = info)
          # NumPy integers and booleans can't represent missing values.
          if (nullable || is.double(values) || is.character(values))
            expect_identical(py_to_r(actual$x$isna()$tolist()),
                             c(TRUE, FALSE)[seq_len(n)], info = info)
        }
      }
    }
  }
})

test_that("one-column matrices convert when NumPy loads after initialization", {
  skip_if_no_pandas()
  values <- in_fresh_r({
    library(reticulate)
    df <- data.frame(id = 1:3)
    df$x <- scale(df$id)
    py_to_r(r_to_py(df)$x$tolist())
  }, python = py_exe(), delay_numpy = TRUE)
  expect_identical(values, c(-1, 0, 1))
})

test_that("other two-dimensional data frame columns are not flattened", {
  skip_if_no_pandas()
  withr::local_options(reticulate.pandas_use_nullable_dtypes = FALSE)

  df <- data.frame(id = 1:3)
  for (x in list(matrix(1:6, ncol = 2L), matrix(raw(6), ncol = 2L),
                 data.frame(y = 1:3))) {
    df$x <- x
    expect_error(r_to_py(df), "1-dimensional")
  }

  withr::local_options(reticulate.pandas_use_nullable_dtypes = TRUE)
  df$x <- matrix(1:6, ncol = 2L)
  expect_error(r_to_py(df), class = "python.builtin.ValueError")

  # Methods for matrix subclasses still receive the original dimensions.
  registerS3method("r_to_py", "reticulate_test_matrix", function(x, convert = FALSE) {
    np_array(paste(dim(x), collapse = "x"))
  })
  on.exit({
    rm(list = "r_to_py.reticulate_test_matrix",
       envir = environment(r_to_py)$.__S3MethodsTable__.)
  }, add = TRUE)
  df <- data.frame(id = 1L)
  df$x <- structure(matrix(1), class = "reticulate_test_matrix")
  expect_identical(py_to_r(r_to_py(df))$x, "1x1")
  df$x <- I(df$x)
  expect_identical(py_to_r(r_to_py(df))$x, "1x1")
})
