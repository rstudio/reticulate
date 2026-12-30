test_that("use_python() keeps Python's LD_LIBRARY_PATH out of the launching shell", {
  skip_if_not(is_linux())
  prefix <- withr::local_tempdir(pattern = "python with spaces")
  lib <- file.path(prefix, "lib")
  python <- file.path(prefix, "bin", "python")
  dir.create(lib)
  dir.create(dirname(python))
  writeLines(c("#!/bin/sh", 'printf "%s\\n" "$LD_LIBRARY_PATH" > "$0.ldpath"',
               paste("exec", shQuote(py_exe()), '"$@"')), python)
  Sys.chmod(python, "0755")

  paths <- in_fresh_r({
    before <- Sys.getenv("LD_LIBRARY_PATH")
    launch <- base::system2
    testthat::with_mocked_bindings(
      reticulate::use_python(Sys.getenv("RETICULATE_PYTHON"), required = TRUE),
      system2 = function(...) {
        shell <<- Sys.getenv("LD_LIBRARY_PATH")
        launch(...)
      },
      .package = "base"
    )
    list(before = before, shell = shell)
  }, python = python)

  expect_identical(paths$shell, paths$before)
  expected <- c(normalizePath(lib), paths$before[nzchar(paths$before)])
  expect_identical(readLines(paste0(python, ".ldpath")), paste(expected, collapse = ":"))
})
