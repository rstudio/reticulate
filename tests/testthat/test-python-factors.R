context("factors")

test_that("R factors are converted to character", {
  skip_if_no_python()

  before <- iris$Species
  after <- py_to_r(r_to_py(before))
  expect_equal(as.character(before), after)
})


test_that("missing factor levels become missing values in pandas", {
  skip_if_no_pandas()

  # The missing level comes first, last, or next to a real "NA".
  x <- c("a", NA, "b", "NA")
  before <- data.frame(
    first = factor(x, levels = c(NA, "b", "a", "NA"), exclude = NULL),
    last = addNA(factor(x, levels = c("b", "a", "NA"), ordered = TRUE))
  )
  after <- py_to_r(r_to_py(before))
  expect_identical(after$first, factor(x, levels = c("b", "a", "NA")))
  expect_identical(after$last, factor(x, levels = c("b", "a", "NA"), ordered = TRUE))

  before <- data.frame(x = factor(c(NA, NA), exclude = NULL))
  expect_identical(is.na(py_to_r(r_to_py(before))$x), c(TRUE, TRUE))
})
