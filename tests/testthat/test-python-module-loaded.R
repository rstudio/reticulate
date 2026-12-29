context("module-loaded")

test_that("py_module_loaded() checks sys.modules without converting its values", {
  skip_if_no_python()

  py_mod_loaded <- reticulate:::py_module_loaded
  ns <- py_run_string(
    "class _RetModLoadedProbe:\n    pass\nprobe = _RetModLoadedProbe()",
    local = TRUE,
    convert = FALSE
  )
  probe <- ns[["probe"]]
  cls <- class(probe)[[1L]]

  convert_calls <- 0L
  registerS3method("py_to_r", cls, function(x) {
    convert_calls <<- convert_calls + 1L
    x
  }, asNamespace("reticulate"))
  on.exit(
    rm(
      list = paste0("py_to_r.", cls),
      envir = get(".__S3MethodsTable__.", envir = asNamespace("reticulate"))
    ),
    add = TRUE
  )

  sys_modules <- import("sys", convert = FALSE)$modules
  temp_keys <- c(
    "reticulate_test_probe",
    "_reticulate_private_mod",
    "reticulate_caf\u00e9_mod",
    "reticulate_none_mod",
    "__contains__"
  )
  on.exit({
    for (k in temp_keys) {
      if (isTRUE(py_to_r(sys_modules$`__contains__`(k))))
        py_del_item(sys_modules, k)
    }
  }, add = TRUE)

  py_set_item(sys_modules, "reticulate_test_probe", probe)
  py_set_item(sys_modules, "_reticulate_private_mod", import("sys", convert = FALSE))
  py_set_item(sys_modules, "reticulate_caf\u00e9_mod", import("sys", convert = FALSE))
  py_set_item(sys_modules, "reticulate_none_mod", py_none())
  py_set_item(sys_modules, "__contains__", py_none())

  expect_true(py_mod_loaded("sys"))
  expect_true(py_mod_loaded("os.path"))
  expect_true(py_mod_loaded("reticulate_test_probe"))
  expect_true(py_mod_loaded("_reticulate_private_mod"))
  expect_true(py_mod_loaded("reticulate_caf\u00e9_mod"))
  expect_true(py_mod_loaded("reticulate_none_mod"))
  expect_true(py_mod_loaded("__contains__"))
  expect_false(py_mod_loaded("reticulate_missing_module_xyz"))
  expect_false(py_mod_loaded(""))

  py_del_item(sys_modules, "_reticulate_private_mod")
  expect_false(py_mod_loaded("_reticulate_private_mod"))

  # Immediate hook for an already-loaded module runs once without converting probe
  hook_calls <- 0L
  py_register_load_hook("sys", function() hook_calls <<- hook_calls + 1L)
  expect_identical(hook_calls, 1L)
  expect_identical(convert_calls, 0L)
})

test_that("py_module_loaded() does not import unloaded modules and deferred hooks fire once", {
  skip_if_no_python()

  py_mod_loaded <- reticulate:::py_module_loaded
  sys <- import("sys", convert = FALSE)
  tmpdir <- tempfile("reticulate-modloaded-")
  dir.create(tmpdir, recursive = TRUE)
  mod_name <- "reticulate_test_deferred_mod"
  marker <- file.path(tmpdir, "imported.txt")
  hook_name <- paste("reticulate", mod_name, "load", sep = "::")

  writeLines(
    c(
      "from pathlib import Path",
      "Path(__file__).with_name('imported.txt').write_text('loaded')"
    ),
    file.path(tmpdir, paste0(mod_name, ".py"))
  )

  sys$path$insert(0L, tmpdir)
  on.exit({
    setHook(hook_name, NULL, action = "replace")
    if (isTRUE(py_to_r(sys$modules$`__contains__`(mod_name))))
      py_del_item(sys$modules, mod_name)
    if (isTRUE(py_to_r(sys$path$`__contains__`(tmpdir))))
      sys$path$remove(tmpdir)
    unlink(tmpdir, recursive = TRUE)
  }, add = TRUE)

  deferred_calls <- 0L
  expect_false(py_mod_loaded(mod_name))
  py_register_load_hook(mod_name, function() deferred_calls <<- deferred_calls + 1L)
  expect_false(file.exists(marker))
  expect_identical(deferred_calls, 0L)

  import(mod_name)
  expect_true(file.exists(marker))
  expect_true(py_mod_loaded(mod_name))
  expect_identical(deferred_calls, 1L)
  expect_length(getHook(hook_name), 0L)

  import(mod_name)
  expect_identical(deferred_calls, 1L)
})

test_that("py_module_loaded() preserves fallback, encoding, subclass, and pre-init semantics", {
  skip_if_no_python()

  py_mod_loaded <- reticulate:::py_module_loaded

  # Vector, empty, NA, attributed, and non-string inputs
  expect_identical(py_mod_loaded(character()), logical())
  expect_identical(py_mod_loaded(c("sys", "reticulate_missing_xyz")), c(TRUE, FALSE))
  expect_identical(py_mod_loaded(NA_character_), FALSE)
  expect_identical(py_mod_loaded(NULL), logical())
  expect_identical(py_mod_loaded(1:2), c(FALSE, FALSE))
  expect_identical(py_mod_loaded(factor("sys")), TRUE)
  expect_identical(py_mod_loaded(c(a = "sys")), TRUE)

  # Invalid UTF-8 and bytes-marked strings must not crash or error
  bad_utf8 <- rawToChar(as.raw(c(0x62, 0xff)))
  expect_identical(py_mod_loaded(bad_utf8), FALSE)
  bytes_str <- "caf\u00e9"
  Encoding(bytes_str) <- "bytes"
  expect_identical(py_mod_loaded(bytes_str), FALSE)

  # Classed string whose is.na() or length() method throws must still succeed
  cls_str <- structure("sys", class = "reticulate_test_bad_s3")
  registerS3method("is.na", "reticulate_test_bad_s3", function(x) stop("boom"), baseenv())
  registerS3method("length", "reticulate_test_bad_s3", function(x) stop("boom"), baseenv())
  registerS3method("mtfrm", "reticulate_test_bad_s3", function(x) unclass(x), baseenv())
  on.exit(
    rm(
      list = c("is.na.reticulate_test_bad_s3", "length.reticulate_test_bad_s3", "mtfrm.reticulate_test_bad_s3"),
      envir = get(".__S3MethodsTable__.", envir = baseenv())
    ),
    add = TRUE
  )
  expect_identical(py_mod_loaded(cls_str), TRUE)

  # sys.modules dict subclass overriding __contains__ falls back safely
  sys <- import("sys", convert = FALSE)
  orig_modules <- sys$modules
  sub_dict <- py_run_string(
    "import sys\nclass _SubDict(dict):\n    def __contains__(self, k):\n        return None\nsub = _SubDict(sys.modules)",
    local = TRUE,
    convert = FALSE
  )[["sub"]]
  sys$modules <- sub_dict
  on.exit(sys$modules <- orig_modules, add = TRUE)
  expect_identical(py_mod_loaded("sys"), TRUE)
  expect_identical(py_mod_loaded("reticulate_missing_xyz"), FALSE)

  # Pre-initialization semantics remain lazy
  res <- in_fresh_r({
    py_mod_loaded <- reticulate:::py_module_loaded
    hook_calls <- 0L
    reticulate::py_register_load_hook("colorsys", function() hook_calls <<- hook_calls + 1L)
    out <- list(
      scalar = py_mod_loaded("sys"),
      empty = py_mod_loaded(character()),
      vec = py_mod_loaded(c("sys", "os")),
      uninit = !reticulate:::is_python_initialized(),
      before = hook_calls
    )
    reticulate::import("colorsys")
    out$after <- hook_calls
    out$loaded <- py_mod_loaded("colorsys")
    out
  })
  expect_identical(res$scalar, FALSE)
  expect_identical(res$empty, logical())
  expect_identical(res$vec, c(FALSE, FALSE))
  expect_true(res$uninit)
  expect_identical(res$before, 0L)
  expect_identical(res$after, 1L)
  expect_true(res$loaded)
})
