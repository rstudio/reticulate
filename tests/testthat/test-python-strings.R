context("strings")

test_that("py_unicode preserves Unicode strings", {
  skip_if_no_python()
  value <- "\u00fc\U0001f40d"
  converted <- py_unicode(value)
  expect_s3_class(converted, "python.builtin.str")
  expect_identical(py_to_r(converted), value)
})

test_that("Unicode strings are handled by py_str", {
  skip_if_no_python()
  skip_on_cran()
  skip_on_os("windows")
  main <- py_run_string("x = u'\\xfc'", convert = FALSE)
  expect_equal(py_str(main$x), "ü")
})

test_that("py_str() uses Python's representation of NumPy bytes", {
  skip_if_no_numpy()
  np <- import("numpy", convert = FALSE)
  x <- np$bytes_(as.raw(c(0x61, 0, 0xff)))
  expect_identical(py_str(x), "b'a\\x00\\xff'")
})

test_that("subclassed strings convert", {
  skip_if_no_python()
  skip_on_cran()

  # https://github.com/rstudio/reticulate/issues/1348
  # https://github.com/fastai/fastcore/blob/master/fastcore/basics.py#L1015
  strings <- py_run_string("
class PrettyString(str):
    def __str__(self): return 'formatted'
    def __repr__(self): return self
class Command(PrettyString):
    def __call__(self): return 1
x = PrettyString('abc_xyz')
command = Command('run')
nul = Command('a\\x00b')
", local = TRUE, convert = FALSE)
  expect_identical(py_str(strings$x), "formatted")
  expect_identical(py_repr(strings$x), "abc_xyz")
  expect_identical(as.character(strings$x), "abc_xyz")
  expect_identical(as.character(strings$command), "run")
  expect_error(as.character(strings$nul), "Embedded NUL")

  # Automatic conversion of a call result must keep the command callable.
  command <- py_eval("lambda x: x")(strings$command)
  expect_identical(command(), 1L)
})

