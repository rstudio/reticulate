context("lists")

test_that("R named lists become Python dictionaries", {
  skip_if_no_python()
  l <- list(a = 1, b = 2, c = 3)
  reflected <- test$reflect(l)
  expect_equal(l$a, reflected$a)
  expect_equal(l$b, reflected$b)
  expect_equal(l$c, reflected$c)
})

test_that("Python dictionaries become R named lists", {
  skip_if_no_python()
  l <- list(a = 1, b = 2, c = 3)
  dict <- test$makeDict()
  expect_equal(length(dict), length(l))
  expect_equal(dict$a, l$a)
  expect_equal(dict$b, l$b)
  expect_equal(dict$c, l$c)
})

test_that("R unnamed lists become Python lists", {
  skip_if_no_python()
  l <- list(1L, 2L, 3L)
  expect_equal(test$asString(l), "[1, 2, 3]")
})

test_that("Python unnamed tuples become R unnamed lists", {
  skip_if_no_python()
  l <- list(1, 2, 3)
  tuple1 <- test$makeTuple()
  expect_equal(tuple1, l)

  expect_equal(length(tuple(l)), length(l))
})


test_that("length method for Python lists works", {
  skip_if_no_python()
  py <- import_builtins(convert = FALSE)
  l <- py$list()
  l$append(1)
  l$append(2)
  l$append(3)
  expect_equal(length(l), 3)
})

test_that("tuples are converted recursively just like lists", {
  skip_if_no_python()
  t <- test$makeTupleWithOrderedDict()
  expect_equal(class(t[[2]]), "list")
})

test_that("converting recursive Python containers reports an error", {
  skip_if_no_python()

  obj <- py_run_string("
x = []
x.append(x)
long_cycle = link = []
for _ in range(1000):
    link = [link]
long_cycle.append(link)
d = {}
d['back'] = (d,)
a = [[[1, 2]]] * 2
", local = TRUE, convert = FALSE)
  expect_error(py_to_r(obj$x), "recursive Python")
  # A small C stack can run out of room before the cycle repeats.
  expect_error(py_to_r(obj$long_cycle),
               "Use convert = FALSE to keep it as a Python object.", fixed = TRUE)
  expect_error(py_to_r(obj$d), "recursive Python")
  expect_identical(py_to_r(obj$a), list(list(1:2), list(1:2)))
})
