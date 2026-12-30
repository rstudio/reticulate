test_that("integer pandas indexes retain integer R row names", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  np <- import("numpy", convert = FALSE)
  convert <- function(labels, dtype) {
    index <- pd$Index(np$array(labels, dtype = dtype))
    frame <- pd$DataFrame(dict(x = 10 * seq_along(labels)), index = index)
    expect_no_warning(actual <- py_to_r(frame))
    actual
  }
  row_names <- function(...) as.vector(attr(convert(...), "row.names"))
  expect_identical(row_names(integer(), "int64"), integer())
  expect_identical(row_names(c(1L, 2L, 4L), "int32"), c(1L, 2L, 4L))
  expect_identical(row_names(c(3, 7), "uint64"), c(3L, 7L))

  actual <- convert(c(99999, 100000, 100002), "int64")
  expect_identical(attr(actual, "row.names"), c(99999L, 100000L, 100002L))
  expect_identical(actual["100000", "x"], 20)
  index <- r_to_py(actual)$index$tolist()
  expect_identical(py_to_r(index), c(99999L, 100000L, 100002L))

  # Float labels and labels that don't fit in an R integer stay text.
  expect_identical(row_names(c(1, 2), "float64"), c("1", "2"))
  expect_identical(row_names(c(-2^31, 1), "int64"), c("-2147483648", "1"))
  expect_type(row_names(c(3e9, 1), "int64"), "character")
})

test_that("shifted RangeIndex labels format as whole numbers", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  frame <- pd$DataFrame(dict(x = c(10, 20)), index = pd$RangeIndex(99999L, 100001L))
  expect_identical(attr(py_to_r(frame), "row.names"), c("100000", "100001"))
})
