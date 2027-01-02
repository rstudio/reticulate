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

testthat::test_that("install_python() and use_python_version() resolve :latest safely", {
  skip_on_cran()
  skip_on_os("windows")

  root <- withr::local_tempdir()
  pyenv <- file.path(root, "pyenv")
  args_file <- file.path(root, "install_args")
  dir.create(file.path(root, "plugins", "pyenv-update"), recursive = TRUE)
  available <- c("3.1.5", "3.10.12", "3.11.9", "3.11.10", "3.11.11rc1", "3.12.8", "3.110.0")
  installed <- c("3.1.4", "3.10.11", "3.11.8", "3.11.9", "3.11.10a1", "3.12.7")
  for (v in installed) {
    py <- file.path(root, "versions", v, "bin", "python")
    dir.create(dirname(py), recursive = TRUE)
    writeLines(c("#!/bin/sh", sprintf("echo %s", v)), py)
    Sys.chmod(py, "0755")
  }
  writeLines(c(
    "#!/bin/sh",
    'case "$1" in',
    '  root) echo "$PYENV_ROOT" ;;',
    sprintf('  versions) printf "%%s\\n" %s ;;', paste(installed, collapse = " ")),
    '  install)',
    '    if [ "$2" = "--list" ]; then',
    sprintf('      printf "%%s\\n" "Available versions:" %s', paste(sprintf('"  %s"', available), collapse = " ")),
    '    else',
    '      printf "%s\\n" "$*" > "$PYENV_ROOT/install_args"',
    '      [ "$3" = "NA" ] && exit 1',
    '      mkdir -p "$PYENV_ROOT/versions/$3/bin"',
    '      printf "#!/bin/sh\\necho %s\\n" "$3" > "$PYENV_ROOT/versions/$3/bin/python"',
    '      chmod 0755 "$PYENV_ROOT/versions/$3/bin/python"',
    '    fi ;;',
    "esac"
  ), pyenv)
  Sys.chmod(pyenv, "0755")
  withr::local_options(reticulate.pyenv = pyenv)
  withr::local_envvar(PYENV_ROOT = root)
  old_versions <- .globals$use_python_versions
  withr::defer({ .globals$use_python_versions <- old_versions })

  expect_error(install_python("3.99:latest"), "Python release version '3.99' not found")
  expect_false(file.exists(args_file))
  expect_error(use_python_version("3.99", required = FALSE), "Python release version '3.99' not found")

  use_python_version("3.1", required = FALSE)
  use_python_version("3.11", required = FALSE)
  expect_true(any(endsWith(.globals$use_python_versions, "/versions/3.1.4/bin/python")))
  expect_true(any(endsWith(.globals$use_python_versions, "/versions/3.11.9/bin/python")))
  expect_false(any(endsWith(.globals$use_python_versions, "/versions/3.12.7/bin/python")))

  last_install <- function(version) {
    unlink(args_file)
    install_python(version)
    readLines(args_file)
  }
  expect_identical(last_install("3.1:latest"), "install --skip-existing 3.1.5")
  expect_identical(last_install("3.11:latest"), "install --skip-existing 3.11.10")
  expect_identical(last_install("3.11.:latest"), "install --skip-existing 3.11.10")
  expect_identical(last_install("3:latest"), "install --skip-existing 3.110.0")
  expect_identical(last_install("3.:latest"), "install --skip-existing 3.110.0")
})
