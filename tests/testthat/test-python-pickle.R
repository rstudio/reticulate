context("pickle")

test_that("Objects can be saved and loaded with pickle", {
  skip_if_no_python()
  x <- dict()
  x$a <- 1
  x$b <- 2
  py_save_object(x, "x.pickle")
  on.exit(unlink("x.pickle"), add = TRUE)
  y <- py_load_object("x.pickle")
  expect_identical(y, list(a = 1, b = 2))
  expect_true(py_bool(x == y))
  y <- py_load_object("x.pickle", convert = FALSE)
  expect_s3_class(y, "python.builtin.dict")
  expect_true(py_to_r(x == y))
})

test_that("py_save_object() honors explicit and default pickle protocols", {
  skip_if_no_python()

  pickle <- import("pickle", convert = TRUE)
  x <- dict(a = 1L, b = "hello")
  path <- tempfile(fileext = ".pickle")
  on.exit(unlink(path), add = TRUE)

  check_save <- function(proto, ...) {
    py_save_object(x, path, ...)
    expect_identical(readBin(path, "raw", 2L), as.raw(c(0x80, proto)))
    expect_identical(py_load_object(path), list(a = 1L, b = "hello"))
  }

  check_save(pickle$HIGHEST_PROTOCOL)
  check_save(pickle$HIGHEST_PROTOCOL, fix_imports = FALSE)
  check_save(2L, protocol = 2L)
  check_save(4L, protocol = 4L)
  check_save(2L, "pickle", 2L)
  check_save(2L, protocol = 2L, fix_imports = FALSE)
  check_save(pickle$DEFAULT_PROTOCOL, protocol = NULL)
  check_save(pickle$DEFAULT_PROTOCOL, "pickle", NULL)

  sys <- import("sys", convert = FALSE)
  mod_name <- "_reticulate_test_pickle"
  mod <- py_run_string(paste(
    "def _make():",
    "    import types",
    "    m = types.ModuleType('_reticulate_test_pickle')",
    "    m.HIGHEST_PROTOCOL, m.calls = 3, []",
    "    def dump(obj, handle, protocol=None, fail=False, **kw):",
    "        m.calls.append((handle, protocol, kw))",
    "        if fail: raise RuntimeError('dump failed')",
    "    m.dump = dump",
    "    return m",
    "mod = _make()",
    sep = "\n"
  ), local = TRUE, convert = FALSE)$mod
  py_set_item(sys$modules, mod_name, mod)
  on.exit(sys$modules$pop(mod_name, NULL), add = TRUE)

  py_save_object(x, path, pickle = mod_name, protocol = NULL, fix_imports = FALSE)
  expect_error(py_save_object(x, path, pickle = mod_name, fail = TRUE), "dump failed")
  calls <- py_to_r(mod$calls)
  expect_true(isTRUE(py_to_r(calls[[1L]][[1L]]$closed)) && is.null(calls[[1L]][[2L]]))
  expect_identical(calls[[1L]][[3L]], list(fix_imports = FALSE))
  expect_true(isTRUE(py_to_r(calls[[2L]][[1L]]$closed)) && identical(calls[[2L]][[2L]], 3L))
})
