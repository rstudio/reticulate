context("scipy sparse matrix")

library(methods)
library(Matrix)

# https://github.com/r-lib/testthat/issues/1556
if (!is(t, "genericFunction"))
  setGeneric("t")

check_matrix_conversion <- function(r_matrix, python_matrix) {
  # check that the conversion to python works
  expect_true(all(py_to_r(python_matrix$toarray()) == as.matrix(r_matrix)))
  # check that the conversion to r works
  expect_true(all(py_to_r(python_matrix) == r_matrix))
  # check that S3 methods work
  expect_equal(dim(python_matrix), dim(r_matrix))
  expect_equal(length(python_matrix), length(r_matrix))
}

test_that("Conversion to scipy sparse matrix S3 methods behave with null pointers", {
  skip_on_cran()
  skip_if_no_scipy()

  N <- 1000
  x <- sparseMatrix(
    i = sample(N, N),
    j = sample(N, N),
    x = runif(N),
    dims = c(N, N))
  result <- r_to_py(x)
  temp_file <- file.path(tempdir(), "sparse_matrix.rds")
  saveRDS(result, temp_file)
  result <- readRDS(temp_file)

  # check that S3 methods behave with null pointers
  expect_true(is(result, "scipy.sparse.csc.csc_matrix") || is(result, "scipy.sparse._csc.csc_matrix"))
  expect_true(is.null(dim(result)))
  expect_true(length(result) == 0L)
  file.remove(temp_file)
})

test_that("Conversion between Matrix::dgCMatrix and Scipy sparse CSC matrix works", {
  skip_on_cran()
  skip_if_no_scipy()

  N <- 1000
  x <- sparseMatrix(
    i = sample(N, N),
    j = sample(N, N),
    x = runif(N),
    dims = c(N, N))
  result <- r_to_py(x)

  # check that we are testing the right classes
  expect_true(is(result, "scipy.sparse.csc.csc_matrix") || is(result, "scipy.sparse._csc.csc_matrix"))
  expect_true(is(py_to_r(result), "dgCMatrix"))
  check_matrix_conversion(x, result)
})

test_that("Conversion between a small Matrix::dgCMatrix and Scipy sparse CSC matrix works", {
  skip_on_cran()
  skip_if_no_scipy()

  N <- 1
  x <- sparseMatrix(
    i = sample(N, N),
    j = sample(N, N),
    x = runif(N),
    dims = c(N, N))
  result <- r_to_py(x)

  # check that we are testing the right classes
  expect_true(is(result, "scipy.sparse.csc.csc_matrix") || is(result, "scipy.sparse._csc.csc_matrix"))
  expect_true(is(py_to_r(result), "dgCMatrix"))
  check_matrix_conversion(x, result)
})

test_that("Conversion between Matrix::dgRMatrix and Scipy sparse CSR matrix works", {
  skip_on_cran()
  skip_if_no_scipy()

  N <- 1000
  x <- sparseMatrix(
    i = sample(N, N),
    j = sample(N, N),
    x = runif(N),
    dims = c(N, N))
  x <- as(x, "RsparseMatrix")
  result <- r_to_py(x)

  # check that we are testing the right classes
  expect_true(is(result, "scipy.sparse.csr.csr_matrix") || is(result, "scipy.sparse._csr.csr_matrix"))
  expect_true(is(py_to_r(result), "dgRMatrix"))
  check_matrix_conversion(x, result)
})

test_that("Conversion between a small Matrix::dgRMatrix and Scipy sparse CSR matrix works", {
  skip_on_cran()
  skip_if_no_scipy()

  N <- 1
  x <- sparseMatrix(
    i = sample(N, N),
    j = sample(N, N),
    x = runif(N),
    dims = c(N, N))
  x <- as(x, "RsparseMatrix")
  result <- r_to_py(x)

  # check that we are testing the right classes
  expect_true(is(result, "scipy.sparse.csr.csr_matrix") || is(result, "scipy.sparse._csr.csr_matrix"))
  expect_true(is(py_to_r(result), "dgRMatrix"))
  check_matrix_conversion(x, result)
})

test_that("Conversion between Matrix::dgTMatrix and Scipy sparse COO matrix works", {
  skip_on_cran()
  skip_if_no_scipy()

  N <- 1000
  x <- sparseMatrix(
    i = sample(N, N),
    j = sample(N, N),
    x = runif(N),
    dims = c(N, N))
  x <- as(x, "TsparseMatrix")
  result <- r_to_py(x)

  # check that we are testing the right classes
  expect_true(is(result, "scipy.sparse.coo.coo_matrix") || is(result, "scipy.sparse._coo.coo_matrix"))
  expect_true(is(py_to_r(result), "dgTMatrix"))
  check_matrix_conversion(x, result)
})

test_that("Conversion between a small Matrix::dgTMatrix and Scipy sparse COO matrix works", {
  skip_on_cran()
  skip_if_no_scipy()

  N <- 1
  x <- sparseMatrix(
    i = sample(N, N),
    j = sample(N, N),
    x = runif(N),
    dims = c(N, N))
  x <- as(x, "TsparseMatrix")
  result <- r_to_py(x)

  # check that we are testing the right classes
  expect_true(is(result, "scipy.sparse.coo.coo_matrix") || is(result, "scipy.sparse._coo.coo_matrix"))
  expect_true(is(py_to_r(result), "dgTMatrix"))
  check_matrix_conversion(x, result)
})

test_that("Conversion between Scipy sparse matrices without specific conversion functions works", {
  skip_on_cran()
  skip_if_no_scipy()

  N <- 1000
  x <- sparseMatrix(
    i = sample(N, N),
    j = sample(N, N),
    x = runif(N),
    dims = c(N, N))
  result <- r_to_py(x)$tolil()

  # check that we are testing the right classes
  expect_true(is(result, "scipy.sparse.lil.lil_matrix") || is(result, "scipy.sparse._lil.lil_matrix"))
  expect_true(is(py_to_r(result), "dgCMatrix"))
  check_matrix_conversion(x, result)
})

test_that("Conversion between R sparse matrices without specific conversion functions works", {
  skip_on_cran()
  skip_if_no_scipy()

  N <- 1000

  x <- sparseMatrix(
    i = sample(N, N),
    j = sample(N, N),
    x = runif(N),
    dims = c(N, N))
  # symmetrize
  x <- x + t(x)
  x <- as(x, "symmetricMatrix")
  result <- r_to_py(x)

  # check that we are testing the right classes
  expect_true(is(x, "dsCMatrix"))
  expect_true(is(result, "scipy.sparse.csc.csc_matrix") || is(result, "scipy.sparse._csc.csc_matrix"))
  check_matrix_conversion(x, result)
})

test_that("Conversion with unsorted values works in csc", {
  skip_on_cran()
  skip_if_no_scipy()

  sp <- import("scipy.sparse", convert = FALSE)

  # Test data
  indices <- c(1L, 0L, 2L, 1L, 0L)
  indptr <- c(0L, 3L, 5L)
  data <- c(2, 1, 3, 5, 4)

  # create csr matrix and try to convert
  mat_py <- sp$csc_matrix(
    tuple(
      np_array(data),
      np_array(indices),
      np_array(indptr),
      convert = FALSE
    ),
    shape = c(3L, 2L)
  )

  mat_py_to_r <- py_to_r(mat_py)

  mat_r <- Matrix::sparseMatrix(
    i = indices + 1,
    p = indptr,
    x = data,
    dims = c(3L, 2L)
  )

  expect_equal(as.matrix(mat_py_to_r), as.matrix(mat_r))
})

test_that("Conversion with unsorted values works in csr", {
  skip_on_cran()
  skip_if_no_scipy()

  sp <- import("scipy.sparse", convert = FALSE)

  # Test data
  indices <- c(1L, 0L, 2L, 1L, 0L)
  indptr <- c(0L, 3L, 5L)
  data <- c(2, 1, 3, 5, 4)

  # create csr matrix and try to convert
  mat_py <- sp$csr_matrix(
    tuple(
      np_array(data),
      np_array(indices),
      np_array(indptr),
      convert = FALSE
    ),
    shape = c(2L, 3L)
  )

  mat_py_to_r <- py_to_r(mat_py)

  mat_r <- Matrix::sparseMatrix(
    j = indices + 1,
    p = indptr,
    x = data,
    dims = c(2L, 3L)
  )

  expect_equal(as.matrix(mat_py_to_r), as.matrix(mat_r))
})


test_that("Conversion with unsorted values works in coo", {
  skip_on_cran()
  skip_if_no_scipy()

  sp <- import("scipy.sparse", convert = FALSE)

  # Test data
  row <- c(1L, 0L, 2L, 1L, 0L)
  col <- c(1L, 0L, 0L, 0L, 1L)
  data <- c(5, 1, 3, 2, 4)

  # create csr matrix and try to convert
  mat_py <- sp$coo_matrix(
    tuple(
      np_array(data),
      tuple(
        np_array(row),
        np_array(col)
      ),
      convert = FALSE
    ),
    shape = c(3L, 2L)
  )

  mat_py_to_r <- py_to_r(mat_py)

  mat_r <- as.matrix(Matrix::sparseMatrix(
    i = row + 1,
    j = col + 1,
    x = data,
    dims = c(3L, 2L)
  ))
  dimnames(mat_r) <- NULL
  expect_equal(as.matrix(mat_py_to_r), mat_r)
})

test_that("Boolean and integer Scipy sparse matrices convert to numeric matrices", {
  skip_on_cran()
  skip_if_no_scipy()

  sp <- import("scipy.sparse", convert = FALSE)
  classes <- c(csc = "dgCMatrix", csr = "dgRMatrix", coo = "dgTMatrix")
  row <- c(0L, 1L, 0L, 1L)
  col <- c(0L, 0L, 1L, 2L)
  # Each includes a stored zero. float32 and float64 are controls.
  values <- list(
    bool = c(1, 0, 1, 1),
    int8 = c(-128, 0, 1, 127),
    uint8 = c(1, 0, 128, 255),
    int16 = c(-32768, 0, 1, 32767),
    int32 = c(-2147483648, 0, -1, 2147483647),
    int64 = c(-2^53, 0, -2147483648, 2^53),
    float32 = c(-1.5, 0, 0.25, 2),
    float64 = c(-1.5, 0, 0.1, 2)
  )

  for (format in names(classes)) {
    for (dtype in names(values)) {
      info <- paste(format, dtype)
      data <- values[[dtype]]
      x <- sp$coo_matrix(
        tuple(np_array(data, dtype), tuple(np_array(row), np_array(col))),
        shape = tuple(2L, 3L)
      )$asformat(format)
      expected <- matrix(0, 2, 3)
      expected[cbind(row, col) + 1] <- data

      result <- py_to_r(x)
      expect_true(is(result, classes[[format]]), info = info)
      expect_identical(sort(result@x), sort(data), info = info)
      expect_identical(unname(as.matrix(result)), expected, info = info)
      expect_identical(py_to_r(x$dtype$name), dtype, info = info)

      empty <- py_to_r(sp$coo_matrix(tuple(2L, 3L), dtype = dtype)$asformat(format))
      expect_true(is(empty, classes[[format]]), info = info)
      expect_identical(empty@x, numeric(), info = info)
      expect_identical(dim(empty), c(2L, 3L), info = info)
    }
  }
})

test_that("Repeated sparse entries are combined in the original SciPy dtype", {
  skip_on_cran()
  skip_if_no_scipy()

  sp <- import("scipy.sparse", convert = FALSE)
  # The first and third values share a position. The fourth value is their sum in
  # the original type.
  cases <- list(
    bool = c(1, 1, 1, 1),
    int8 = c(127, 5, 1, -128),
    uint8 = c(255, 5, 1, 0),
    float64 = c(1.25, 5, 0.75, 2)
  )

  for (dtype in names(cases)) {
    values <- cases[[dtype]]
    data <- np_array(values[1:3], dtype)
    indices <- np_array(c(2L, 0L, 2L))
    # Converting COO to CSC or CSR would combine duplicates before py_to_r().
    compressed <- tuple(data, indices, np_array(c(0L, 0L, 0L, 3L)))
    matrices <- list(
      dgTMatrix = sp$coo_matrix(tuple(data, tuple(indices, indices))),
      dgCMatrix = sp$csc_matrix(compressed),
      dgRMatrix = sp$csr_matrix(compressed)
    )
    for (cls in names(matrices)) {
      x <- matrices[[cls]]
      info <- paste(cls, dtype)
      dense <- unname(as.matrix(py_to_r(x$toarray())))
      storage.mode(dense) <- "double"
      expect_identical(dense[3, 3], values[4], info = info)

      result <- py_to_r(x)
      expect_true(is(result, cls), info = info)
      expect_identical(unname(as.matrix(result)), dense, info = info)

      # The Python matrix keeps its repeated entries.
      expect_equal(py_to_r(x$nnz), 3, info = info)
      expect_false(py_to_r(x$has_canonical_format), info = info)
      expect_equal(as.numeric(py_to_r(x$data)), values[1:3], info = info)
    }
  }
})

test_that("Sparse conversion uses the current coordinates after reassignment", {
  skip_on_cran()
  skip_if_no_scipy()

  sp <- import("scipy.sparse", convert = FALSE)
  data <- np_array(matrix(c(127, 1), nrow = 1L), "int8")
  coo <- sp$coo_matrix(data)
  csr <- sp$csr_matrix(data)
  # SciPy can cache this flag even when the indices subsequently change.
  invisible(csr$has_canonical_format)
  coo$col <- np_array(c(0L, 0L))
  csr$indices <- np_array(c(0L, 0L))
  for (x in list(coo, csr))
    expect_identical(as.matrix(py_to_r(x))[1, 1], -128)
})

test_that("Complex Scipy sparse matrices are still rejected", {
  skip_on_cran()
  skip_if_no_scipy()

  sp <- import("scipy.sparse", convert = FALSE)
  x <- sp$coo_matrix(np_array(matrix(c(1 + 2i, 0, 0, 3 - 1i), 2)))
  for (format in c("csc", "csr", "coo"))
    expect_error(py_to_r(x$asformat(format)), info = format)
})
