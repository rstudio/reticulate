context("classes")

test_that("Python class variables are accessible via $", {
  skip_if_no_python()
  expect_equal(test$PythonClass$FOO, 1)
})

test_that("Python class members can be called via $", {
  skip_if_no_python()
  expect_equal(test$PythonClass$class_method(), 1)
})


test_that("py_has_method()", {
  # in python2, unbound methods are still methods
  # in python3, only bound, user-defined, functions are methods
  skip_if(py_version() < "3")
  Fraction <- import("fractions")$Fraction

  expect_false(py_has_method(Fraction, "conjugate"))
  expect_true(py_has_method(Fraction(), "conjugate"))
})


if(getRversion() >= "4.3.0")
test_that("nameOfClass()", {

  numpy <- import("numpy")
  x <- r_to_py(array(1:3))
  expect_true(inherits(x, numpy$ndarray))

  io <- import("io")
  builtins <- import_builtins()

  with(builtins$open(tempfile(), "wb") %as% f, {
    expect_true(inherits(f, io$BufferedWriter))
    expect_false(f$closed)
  })
  expect_true(f$closed)

})


if(getRversion() >= "4.3.0")
test_that("nameOfClass() matches builtin classes", {
  skip_if_no_python()

  builtins <- import_builtins()
  OrderedDict <- import("collections", convert = FALSE)$OrderedDict

  x <- dict(a = 1)
  expect_true(inherits(x, builtins$dict))
  expect_true(inherits(x, "python.builtin.dict"))
  expect_false(inherits(x, builtins$list))
  expect_false(inherits(x, OrderedDict))

  # a non-builtin class that extends a builtin class
  x <- OrderedDict()
  expect_true(inherits(x, OrderedDict))
  expect_true(inherits(x, builtins$dict))

  e <- tryCatch(py_eval("[][0]"), error = identity)
  expect_true(inherits(e, builtins$IndexError))
  expect_true(inherits(e, builtins$LookupError))
  expect_true(inherits(e, "python.builtin.IndexError"))
  expect_false(inherits(e, builtins$KeyError))
})
