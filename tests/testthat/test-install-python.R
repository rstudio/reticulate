testthat::test_that("install_python() respects pyenv build options", {
  skip_on_cran()
  skip_on_os("windows")

  root <- withr::local_tempdir()
  pyenv <- file.path(root, "pyenv")
  python <- file.path(root, "versions", "3.12.0", "bin", "python")
  dir.create(dirname(python), recursive = TRUE)
  # Keep pyenv update offline.
  dir.create(file.path(root, "plugins", "pyenv-update"), recursive = TRUE)
  writeLines(c("#!/bin/sh", "echo 3.12.0"), python)
  writeLines(c(
    "#!/bin/sh",
    'case "$1" in',
    '  root) echo "$PYENV_ROOT" ;;',
    '  install) printf "%s\\n" "$PYTHON_CONFIGURE_OPTS" "$PYTHON_CFLAGS" > "$PYENV_ROOT/flags" ;;',
    "esac"
  ), pyenv)
  Sys.chmod(c(pyenv, python), "0755")
  withr::local_options(reticulate.pyenv = pyenv)
  withr::local_envvar(PYENV_ROOT = root)

  flags <- function(configure = NA, cflags = NA, ...) {
    withr::local_envvar(PYTHON_CONFIGURE_OPTS = configure, PYTHON_CFLAGS = cflags)
    expect_warning(install_python("3.12.0", ...), "optimized")
    readLines(file.path(root, "flags"))
  }
  opts <- "--enable-shared --enable-optimizations"
  expect_identical(flags(opts), c(opts, ""))
  expect_identical(flags(cflags = "-O2"), c("--enable-shared", "-O2"))
  expect_identical(flags("--with-pydebug", "-O2", optimized = FALSE),
                   c("--with-pydebug", "-O2"))
})
