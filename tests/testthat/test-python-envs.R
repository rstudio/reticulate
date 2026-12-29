context("envs")

python_is_free_threaded_via_vv <- function(python) {
  output <- tryCatch(
    system2(python, c("-E", "-VV"), stdout = TRUE, stderr = TRUE),
    error = identity
  )
  if (inherits(output, "error"))
    return(FALSE)

  status <- attr(output, "status") %||% 0L
  if (status != 0L || !length(output))
    return(FALSE)

  any(grepl("free-thread(?:ed|ing) build", output, ignore.case = TRUE))
}

test_that("conda_create distinguishes Python from packages with a python prefix", {
  captured <- NULL
  testthat::local_mocked_bindings(
    check_forbidden_install = function(...) NULL,
    conda_binary = identity,
    local_conda_paths = function(...) NULL,
    system2t = function(command, args) {
      captured <<- args
      0L
    },
    conda_python = function(...) "python"
  )

  conda_create("test", "python-dateutil", python_version = "3.10")
  expect_true(all(c(shQuote("python=3.10"), "python-dateutil") %in% captured))

  for (spec in c("python>=3.11", "PYTHON", " python=3.11 ", " conda-forge::Python=3.11 ")) {
    conda_create("test", spec, python_version = "3.10")
    expect_true(maybe_shQuote(spec) %in% captured)
    expect_false(shQuote("python=3.10") %in% captured)
  }
})

test_that("conda utility functions work as expected", {
  # TODO: reenable these tests
  skip_if_no_test_environments()

  binary <- conda_binary()
  expect_type(binary, "character")
  expect_length(binary, 1)

  conda_remove('reticulate-testthat')
  conda_create('reticulate-testthat')
  expect_true('reticulate-testthat' %in% conda_list()$name)

  conda_install('reticulate-testthat', 'Pillow')
  conda_remove('reticulate-testthat', 'Pillow')

  conda_remove('reticulate-testthat')
  expect_false('reticulate-testthat' %in% conda_list()$name)

  conda_create('reticulate-testthat', forge = TRUE)
  expect_true(all(grepl("conda-forge", conda_list_packages("reticulate-testthat")$channel)))
  conda_remove('reticulate-testthat')

  conda_create('reticulate-testthat', channel = c("anaconda"))
  expect_true(all(grepl("anaconda", conda_list_packages("reticulate-testthat")$channel)))
  conda_remove('reticulate-testthat')

})

test_that("virtualenv utility functions work as expected", {
  skip_if_no_test_environments()

  expect_error(
    virtualenv_remove('reticulate-testthat', confirm = FALSE),
    'Virtual environment \'reticulate-testthat\' does not exist.'
  )

  virtualenv_create('reticulate-testthat')
  virtualenv_remove('reticulate-testthat', confirm = FALSE)

  virtualenv_install('reticulate-testthat', 'Pillow')
  virtualenv_install('reticulate-testthat', 'Pillow', ignore_installed = TRUE)

  expect_true('reticulate-testthat' %in% virtualenv_list())

  virtualenv_remove('reticulate-testthat', confirm = FALSE)

  expect_false('reticulate-testthat' %in% virtualenv_list())

})

test_that("py_list_packages() works for virtualenv-created environments when uv is installed", {
  skip_if_no_test_environments()
  skip_if(is.null(uv_binary(bootstrap_install = FALSE)), "uv not installed")

  envname <- tempfile("reticulate-py-list-packages-venv")
  on.exit(virtualenv_remove(envname, confirm = FALSE), add = TRUE)

  virtualenv_create(envname)
  virtualenv_install(envname, "numpy")

  pkgs <- py_list_packages(python = virtualenv_python(envname))

  expect_true(all(c("numpy", "pip") %in% pkgs$package))
})

test_that("Python version checker support a 'x.x.*' pattern", {
  check <- as_version_constraint_checkers("==3.12.*")
  expect_false(check[[1]]("3.9"))
  expect_true(check[[1]]("3.12"))
})

test_that("Python version checker returns expected error message", {
  check <- as_version_constraint_checkers("==3.12.-")
  expect_error(check[[1]]("3.12"), "Version `==3.12.-` is not valid.")
})

test_that("Python version checker does not support pattern 'x.*.x'", {
  check <- as_version_constraint_checkers(">=3.*.11")
  expect_false(check[[1]]("3.12"))
  expect_false(check[[1]]("4.1"))
})

test_that("python_is_free_threaded matches interpreter config", {
  skip_if_no_python()

  python <- Sys.which("python3")
  if (!nzchar(python))
    python <- Sys.which("python")
  if (!nzchar(python))
    skip("No python interpreter available for testing")

  expect_identical(
    python_is_free_threaded(python),
    python_is_free_threaded_via_vv(python)
  )
})

test_that("virtualenv_starter excludes free-threaded Python builds", {
  skip_if_no_python()

  starters <- virtualenv_starter(all = TRUE)
  if (!nrow(starters))
    skip("No virtualenv starters found")

  is_free_threaded <- vapply(
    starters$path,
    python_is_free_threaded_via_vv,
    logical(1),
    USE.NAMES = FALSE
  )
  expect_false(any(is_free_threaded))
})

test_that("virtualenv_starter rejects explicitly requested free-threaded Python", {
  candidates <- c(
    Sys.glob("~/.pyenv/versions/*t*/bin/python*"),
    Sys.glob("~/.pyenv/versions/*t*/python*.exe")
  )
  candidates <- candidates[grep("^python[0-9.]*(\\.exe)?$", basename(candidates))]
  candidates <- candidates[utils::file_test("-x", candidates)]
  candidates <- candidates[utils::file_test("-f", candidates)]
  candidates <- unique(normalizePath(candidates, winslash = "/", mustWork = FALSE))
  candidates <- candidates[vapply(
    candidates, python_is_free_threaded_via_vv, logical(1), USE.NAMES = FALSE
  )]

  if (!length(candidates))
    skip("No free-threaded Python installations found")

  expect_null(virtualenv_starter(candidates[[1L]]))
})

test_that("virtualenv_starter rejects an explicitly requested Python that cannot run", {
  # Only Windows starters are run to check their architecture.
  skip_if_not(is_windows())

  python <- file.path(withr::local_tempdir(), "python.exe")
  file.create(python)
  expect_null(suppressWarnings(virtualenv_starter(python)))
})

test_that("virtualenv_starter ignores Python modules in the working directory", {
  skip_if_no_python()

  withr::local_dir(withr::local_tempdir())
  starter <- virtualenv_starter()
  if (is.null(starter))
    skip("No virtualenv starters found")

  writeLines("raise ImportError('shadowed')", "sysconfig.py")
  expect_identical(virtualenv_starter(), starter)
})

test_that("virtualenv_starter respects RETICULATE_VIRTUALENV_STARTER paths", {
  skip_if_no_python()

  python <- Sys.which("python3")
  if (!nzchar(python))
    python <- Sys.which("python")
  if (!nzchar(python))
    skip("No python interpreter available for testing")
  if (python_is_free_threaded_via_vv(python))
    skip("Python interpreter is a free-threaded build")
  if (python_is_incompatible_arch(python))
    skip("Python interpreter was built for a different architecture than R")

  python <- normalizePath(python, winslash = "/", mustWork = TRUE)
  if (is_windows() && is_windows_app_store_python(python))
    skip("Python interpreter is a Windows App Store alias")

  # An absolute path, which on Windows starts with a drive letter and colon.
  # Precede it with a path that does not exist, to check that entries are
  # separated by `.Platform$path.sep`.
  missing <- file.path(tempfile("no-python-"), "python")
  starter <- paste(missing, python, sep = .Platform$path.sep)

  withr::local_envvar(RETICULATE_VIRTUALENV_STARTER = starter)
  expect_identical(virtualenv_starter(), python)

  withr::local_envvar(RETICULATE_VIRTUALENV_STARTER = NA)
  withr::local_options(reticulate.virtualenv.starter = python)
  expect_identical(virtualenv_starter(), python)
})

test_that("conda_run2 stops with activation failure status on Unix", {
  skip_on_os("windows")
  skip_if(!nzchar(Sys.which("bash")), "bash not available")
  withr::local_envvar(PATH = Sys.getenv("PATH"))

  root <- withr::local_tempdir("fake-conda-")
  dir.create(file.path(root, "bin"), recursive = TRUE)
  dir.create(file.path(root, "envs", "good", "bin"), recursive = TRUE)
  dir.create(file.path(root, "envs", "good", "etc", "conda", "activate.d"), recursive = TRUE)

  write_exec <- function(path, lines) {
    writeLines(lines, path)
    Sys.chmod(path, "0755")
  }

  write_exec(file.path(root, "bin", "python"), c("#!/bin/sh", "echo WRONG_BASE_PYTHON"))
  write_exec(file.path(root, "envs", "good", "bin", "python"), c("#!/bin/sh", "echo GOOD_ENV_PYTHON"))
  conda_bin <- file.path(root, "bin", "conda")
  write_exec(conda_bin, c("#!/bin/sh", "echo stub-conda"))

  # Real conda-forge activate.d hooks can execute commands that return nonzero
  # and end with a nonzero test before __conda_hashr runs `hash -r`.
  hook_sh <- file.path(root, "envs", "good", "etc", "conda", "activate.d", "hook.sh")
  write_exec(hook_sh, c(
    "false",
    '[ -n "" ] && export UNUSED=1'
  ))

  activate_sh <- file.path(root, "bin", "activate")
  write_exec(activate_sh, c(
    sprintf('export PATH="%s:$PATH"', file.path(root, "bin")),
    "conda() {",
    '  if [ "$1" = "activate" ]; then',
    '    case "$2" in',
    '      good)',
    '        echo "WARNING: activate stderr warning" >&2',
    sprintf('        export PATH="%s:$PATH"', file.path(root, "envs", "good", "bin")),
    sprintf('        . %s', shQuote(hook_sh)),
    "        \\hash -r",
    "        ;;",
    '      warn-stdout)',
    '        echo "WARNING: activate stdout warning"',
    sprintf('        export PATH="%s:$PATH"', file.path(root, "envs", "good", "bin")),
    "        \\hash -r",
    "        ;;",
    '      "env with spaces")',
    sprintf('        export PATH="%s:$PATH"', file.path(root, "envs", "good", "bin")),
    "        \\hash -r",
    "        ;;",
    "      *)",
    '        echo "EnvironmentNameNotFound: $2" >&2',
    "        return 2",
    "        ;;",
    "    esac",
    "  fi",
    "}"
  ))

  marker <- file.path(root, "ran.marker")

  # Missing env stops with activation failure status and never runs cmd_line,
  # including compound shell commands using ';' or '||'.
  status <- conda_run2(
    cmd_line = sprintf("touch %s; python", shQuote(marker)),
    conda = conda_bin,
    envname = "missing-env",
    intern = FALSE,
    echo = FALSE
  )
  expect_identical(status, 2L)
  expect_false(file.exists(marker))

  status_or <- conda_run2(
    cmd_line = sprintf("false || touch %s", shQuote(marker)),
    conda = conda_bin,
    envname = "missing-env",
    intern = FALSE,
    echo = FALSE
  )
  expect_identical(status_or, 2L)
  expect_false(file.exists(marker))

  # intern = TRUE returns activation failure status and does not run wrong python.
  out_missing <- suppressWarnings(
    conda_run2("python", conda = conda_bin, envname = "missing-env", intern = TRUE)
  )
  expect_identical(attr(out_missing, "status"), 2L)
  expect_length(out_missing, 0L)

  # echo = TRUE echoes activation steps cleanly and does not echo cmd_line after failure.
  out_echo_fail <- suppressWarnings(
    conda_run2("python", conda = conda_bin, envname = "missing-env", intern = TRUE, echo = TRUE)
  )
  expect_identical(attr(out_echo_fail, "status"), 2L)
  expect_true(any(grepl("^\\+ \\. ", out_echo_fail)))
  expect_true(any(grepl("^\\+ conda activate ", out_echo_fail)))
  expect_false(any(grepl("python", out_echo_fail, fixed = TRUE)))
  expect_false(any(grepl("_reticulate_status", out_echo_fail, fixed = TRUE)))

  # Successful activation keeps stderr warnings and nonzero-ending activate.d hooks working.
  out_good <- conda_run2("python", conda = conda_bin, envname = "good", intern = TRUE)
  expect_null(attr(out_good, "status"))
  expect_identical(out_good, "GOOD_ENV_PYTHON")

  # Successful activation preserves stdout warnings and echo = TRUE behavior.
  out_warn <- conda_run2("python", conda = conda_bin, envname = "warn-stdout", intern = TRUE)
  expect_null(attr(out_warn, "status"))
  expect_identical(out_warn, c("WARNING: activate stdout warning", "GOOD_ENV_PYTHON"))

  out_echo_ok <- conda_run2("python", conda = conda_bin, envname = "good", intern = TRUE, echo = TRUE)
  expect_null(attr(out_echo_ok, "status"))
  expect_false(any(grepl("_reticulate_status", out_echo_ok, fixed = TRUE)))
  expect_identical(out_echo_ok[length(out_echo_ok)], "GOOD_ENV_PYTHON")

  # Multi-command cmd_line with a failing first command still runs (no set -e leak).
  out_multi <- conda_run2(cmd_line = "false; python", conda = conda_bin, envname = "good", intern = TRUE)
  expect_null(attr(out_multi, "status"))
  expect_identical(out_multi, "GOOD_ENV_PYTHON")

  # Failing bin/activate itself stops before cmd_line (including envname = "base").
  broken <- withr::local_tempdir("broken-conda-")
  dir.create(file.path(broken, "bin"), recursive = TRUE)
  broken_conda <- file.path(broken, "bin", "conda")
  write_exec(broken_conda, c("#!/bin/sh", "echo stub-conda"))
  write_exec(file.path(broken, "bin", "activate"), c("return 3"))
  broken_marker <- file.path(broken, "ran.marker")

  status_base <- conda_run2(
    cmd_line = sprintf("touch %s", shQuote(broken_marker)),
    conda = broken_conda,
    envname = "base",
    intern = FALSE,
    echo = FALSE
  )
  expect_identical(status_base, 3L)
  expect_false(file.exists(broken_marker))

  # A sourced activation script using `set -e` still aborts on error (errexit not suppressed).
  errexit <- withr::local_tempdir("errexit-conda-")
  dir.create(file.path(errexit, "bin"), recursive = TRUE)
  errexit_conda <- file.path(errexit, "bin", "conda")
  write_exec(errexit_conda, c("#!/bin/sh", "echo stub-conda"))
  write_exec(file.path(errexit, "bin", "activate"), c("set -e", "false", "export READY=1"))
  errexit_marker <- file.path(errexit, "ran.marker")

  status_errexit <- conda_run2(
    cmd_line = sprintf("touch %s", shQuote(errexit_marker)),
    conda = errexit_conda,
    envname = "base",
    intern = FALSE,
    echo = FALSE
  )
  expect_identical(status_errexit, 1L)
  expect_false(file.exists(errexit_marker))

  # Conda installation path and envname containing spaces both work.
  spaced <- file.path(withr::local_tempdir("spaced-conda-"), "my conda")
  dir.create(file.path(spaced, "bin"), recursive = TRUE)
  spaced_conda <- file.path(spaced, "bin", "conda")
  write_exec(spaced_conda, c("#!/bin/sh", "echo stub-conda"))
  file.copy(activate_sh, file.path(spaced, "bin", "activate"))
  Sys.chmod(file.path(spaced, "bin", "activate"), "0755")

  out_spaced <- conda_run2(
    "python",
    conda = spaced_conda,
    envname = "env with spaces",
    intern = TRUE
  )
  expect_null(attr(out_spaced, "status"))
  expect_identical(out_spaced, "GOOD_ENV_PYTHON")
})

test_that("python_munge_path falls back when conda activation fails", {
  skip_on_os("windows")
  skip_if(!nzchar(Sys.which("bash")), "bash not available")

  root <- withr::local_tempdir("munge-conda-")
  dir.create(file.path(root, "bin"), recursive = TRUE)
  write_exec <- function(path, lines) {
    writeLines(lines, path)
    Sys.chmod(path, "0755")
  }

  conda_bin <- file.path(root, "bin", "conda")
  write_exec(conda_bin, c("#!/bin/sh", "echo stub-conda"))

  env_warn <- file.path(root, "envs", "fail-warn")
  env_silent <- file.path(root, "envs", "fail-silent")
  env_127 <- file.path(root, "envs", "fail-127")
  env_ok <- file.path(root, "envs", "ok")
  for (env in c(env_warn, env_silent, env_127, env_ok)) {
    dir.create(file.path(env, "bin"), recursive = TRUE)
    dir.create(file.path(env, "conda-meta"), recursive = TRUE)
    write_exec(file.path(env, "bin", "python"), c("#!/bin/sh", 'echo "$PATH"'))
    writeLines(sprintf("# cmd: %s create -n %s", conda_bin, basename(env)),
               file.path(env, "conda-meta", "history"))
  }

  norm_warn <- normalizePath(env_warn)
  norm_silent <- normalizePath(env_silent)
  norm_127 <- normalizePath(env_127)
  norm_ok <- normalizePath(env_ok)
  ok_bin <- normalizePath(file.path(env_ok, "bin"))

  write_exec(file.path(root, "bin", "activate"), c(
    "conda() {",
    '  if [ "$1" = "activate" ]; then',
    '    case "$2" in',
    sprintf('      %s)', shQuote(norm_warn)),
    '        echo "WARNING: activation failed"',
    "        return 2",
    "        ;;",
    sprintf('      %s)', shQuote(norm_silent)),
    "        return 2",
    "        ;;",
    sprintf('      %s)', shQuote(norm_127)),
    "        return 127",
    "        ;;",
    sprintf('      %s)', shQuote(norm_ok)),
    '        echo "WARNING: harmless stdout warning"',
    sprintf('        export PATH="%s:$PATH"', ok_bin),
    "        return 0",
    "        ;;",
    "    esac",
    "  fi",
    "}"
  ))

  orig_path <- Sys.getenv("PATH")
  orig_norm <- unique(normalizePath(
    strsplit(orig_path, .Platform$path.sep, fixed = TRUE)[[1L]],
    mustWork = FALSE
  ))
  withr::defer(Sys.setenv(PATH = orig_path))

  # Failed activation with stdout warning must not clobber PATH with the warning.
  old1 <- suppressWarnings(python_munge_path(file.path(env_warn, "bin", "python")))
  expect_true(all(orig_norm %in% strsplit(old1, .Platform$path.sep, fixed = TRUE)[[1L]]))
  parts1 <- strsplit(Sys.getenv("PATH"), .Platform$path.sep, fixed = TRUE)[[1L]]
  expect_identical(parts1[[1L]], normalizePath(file.path(env_warn, "bin")))
  expect_true(all(orig_norm %in% parts1))
  expect_false("WARNING: activation failed" %in% parts1)
  Sys.setenv(PATH = orig_path)

  # Failed activation with empty stdout must not error on Sys.setenv().
  old2 <- suppressWarnings(python_munge_path(file.path(env_silent, "bin", "python")))
  expect_true(all(orig_norm %in% strsplit(old2, .Platform$path.sep, fixed = TRUE)[[1L]]))
  parts2 <- strsplit(Sys.getenv("PATH"), .Platform$path.sep, fixed = TRUE)[[1L]]
  expect_identical(parts2[[1L]], normalizePath(file.path(env_silent, "bin")))
  expect_true(all(orig_norm %in% parts2))
  Sys.setenv(PATH = orig_path)

  # Activation exiting 127 causes system2(stdout = TRUE) to error; must fall back.
  old127 <- suppressWarnings(python_munge_path(file.path(env_127, "bin", "python")))
  expect_true(all(orig_norm %in% strsplit(old127, .Platform$path.sep, fixed = TRUE)[[1L]]))
  parts127 <- strsplit(Sys.getenv("PATH"), .Platform$path.sep, fixed = TRUE)[[1L]]
  expect_identical(parts127[[1L]], normalizePath(file.path(env_127, "bin")))
  expect_true(all(orig_norm %in% parts127))
  Sys.setenv(PATH = orig_path)

  # Successful activation still applies the activated PATH and discards stdout warnings.
  old3 <- python_munge_path(file.path(env_ok, "bin", "python"))
  expect_true(all(orig_norm %in% strsplit(old3, .Platform$path.sep, fixed = TRUE)[[1L]]))
  expect_true(startsWith(Sys.getenv("PATH"), paste0(ok_bin, .Platform$path.sep)))
})
