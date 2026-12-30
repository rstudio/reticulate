context("polars")

test_that("head and tail select rows of a Polars DataFrame", {
  skip_if_not(py_module_available("polars"))

  pl <- import("polars", convert = FALSE)
  df <- pl$DataFrame(dict(x = 1:12, y = 13:24))
  values <- function(x) py_to_r(x$get_column("x")$to_list())

  expect_identical(values(head(df)), 1:6)
  expect_identical(values(tail(df)), 7:12)
  expect_identical(values(head(df, -2)), 1:10)
  expect_identical(values(tail(df, -2)), 3:12)
  expect_equal(py_len(tail(df, 0)), 0L)
  expect_equal(py_len(head(df, Inf)), 12L)
  expect_equal(py_len(tail(df, -Inf)), 0L)
  expect_equal(py_len(head(df, 2^31)), 12L)
  expect_equal(py_len(head(df, FALSE)), 0L)
  expect_identical(values(tail(df, TRUE)), 12L)
})
