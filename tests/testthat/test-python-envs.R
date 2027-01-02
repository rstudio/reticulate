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

test_that("conda_list distinguishes Mamba's base from a namesake environment", {
  root <- file.path(withr::local_tempdir(), "miniforge")
  named <- file.path(root, "envs", "miniforge")
  dir.create(named, recursive = TRUE)
  mamba <- file.path(root, "mamba")
  file.create(mamba)
  envs <- c(root, named)
  testthat::local_mocked_bindings(
    system2 = function(command, args, ...) {
      switch(paste(args, collapse = " "),
        "info --base" = root,
        "info --json" = jsonlite::toJSON(info, auto_unbox = TRUE),
        "env list --json" = jsonlite::toJSON(list(envs = envs))
      )
    },
    .package = "base"
  )

  info <- list(root_prefix = root, envs = envs) # Mamba 1 uses Conda
  expect_identical(conda_list(mamba)$name, c("base", "miniforge"))
  info <- list("base environment" = root, "envs directories" = dirname(named))
  expect_identical(conda_list(mamba)$name, c("base", "miniforge"))
})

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

test_that("py_install() follows the interpreter selected by a Python launcher", {
  install_target <- function(python) {
    if (is_windows()) {
      shim <- withr::local_tempfile(fileext = ".bat")
      writeLines(c("@echo off", paste(shQuote(python), "%*")), shim)
    } else {
      shim <- file.path(withr::local_tempdir(), "python")
      writeLines(c("#!/bin/sh", paste("exec", shQuote(python), '"$@"')), shim)
      Sys.chmod(shim, "0755")
    }

    in_fresh_r({
      selected <- NA_character_
      testthat::with_mocked_bindings(
        reticulate::py_install("example", method = "virtualenv"),
        virtualenv_install = function(envname, ...) selected <<- envname,
        .package = "reticulate"
      )
      selected
    }, python = shim)
  }

  venv <- withr::local_tempdir()
  expect_equal(system2(py_exe(), c("-m", "venv", "--without-pip", shQuote(venv))), 0L)
  target <- install_target(virtualenv_python(venv))
  expect_identical(normalizePath(target), normalizePath(venv))

  if (!is_windows()) {
    # A standalone Python may have no unversioned alias beside it.
    config <- py_config()
    standalone <- file.path(withr::local_tempdir(), paste0("python", config$version))
    expect_true(file.symlink(normalizePath(config$executable), standalone))
    expect_null(install_target(standalone))
  }
})

test_that("pip installs keep quotes inside a requirement", {
  skip_on_cran()
  skip_if_no_python()

  venv <- file.path(withr::local_tempdir(), "venv")
  status <- system2(py_exe(), c("-m", "venv", shQuote(venv)),
                    stdout = FALSE, stderr = FALSE)
  skip_if(status != 0L, "can't create a virtual environment")

  # pip is already installed, so these need no network.
  opts <- c("--quiet", "--no-index")
  packages <- c(
    'pip; python_version >= "3.0"',
    "pip; python_version >= '3.0'",
    'pip; platform_machine != "o\'brien"',
    # Callers can quote the whole requirement.
    " 'pip>=1' ",
    '"pip; python_version >= "3.0""',
    shQuote('pip>=1; python_version >= "3.0"'),
    shQuote('pip; platform_machine != "o\'brien"')
  )
  expect_no_error(virtualenv_install(venv, packages, pip_options = opts))

  if (is_windows()) {
    # Exercise the Conda batch file with the same offline pip.
    conda <- file.path(venv, "conda.bat")
    writeLines("@exit /b 0", conda)
    testthat::local_mocked_bindings(
      local_conda_paths = function(...) NULL,
      conda_python = function(...) virtualenv_python(venv)
    )
    expect_no_error(
      conda_install(venv, 'pip; platform_version != "x&y"', pip = TRUE,
                    pip_options = opts, conda = conda)
    )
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

test_that("conda_list ignores console output cleared before the JSON", {
  root <- withr::local_tempdir()
  conda <- file.path(root, "conda")
  file.create(conda)
  testthat::local_mocked_bindings(
    system2 = function(command, args, ...) {
      if (identical(args, c("info", "--base")))
        return(root)
      c("", "D:\\>doskey net=abc", "", "D:\\>cls", "\f{", '  "envs": ["analysis"]', "}")
    },
    .package = "base"
  )
  expect_identical(conda_list(conda)$name, "analysis")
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

test_that("py_list_packages preserves direct references from pip freeze", {
  env <- withr::local_tempdir()
  file.create(file.path(env, "pyvenv.cfg"))
  references <- c("file:///tmp/local-1.0-py3-none-any.whl", "git+https://example.org/repo@v2")
  requirements <- c("pinned==1.2", paste(c("local", "remote"), "@", references))
  testthat::local_mocked_bindings(
    uv_binary = function(...) "uv",
    uv_exec = function(...) requirements
  )

  packages <- py_list_packages(env)
  expect_identical(packages$package, c("pinned", "local", "remote"))
  expect_identical(packages$version, c("1.2", references))
  expect_identical(packages$requirement, requirements)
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

test_that("virtualenv_install shows how to install pip when it is missing", {
  withr::local_envvar(PYTHONPATH = NA, PYTHON_COLORS = "1")
  withr::local_dir(withr::local_tempdir())
  dir.create("pi") # Python 3.15 can suggest this module in the traceback.
  venv <- file.path(getwd(), "no pip")
  expect_equal(system2(py_exe(), c("-m", "venv", "--without-pip", shQuote(venv))), 0L)

  expect_error(
    virtualenv_install(venv, "pip", pip_options = "--no-index"),
    paste(shQuote(virtualenv_python(venv)), "-m ensurepip"), fixed = TRUE
  )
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

test_that("virtual environments exclude unsupported Python builds", {
  skip_if_no_python()

  if (!is_windows()) {
    prefix <- withr::local_tempdir()
    dir.create(file.path(prefix, "bin"))
    dir.create(file.path(prefix, "lib"))
    python <- file.path(prefix, "bin", "python")
    writeLines(c(
      "#!/bin/sh",
      # Simulate a shared build that needs its own lib directory on Linux.
      if (is_linux()) 'test "${LD_LIBRARY_PATH%%:*}" = "${0%/bin/python}/lib" || exit 1',
      "echo 'Python 2.7.18' >&2"
    ), python)
    Sys.chmod(python, "0755")
    withr::local_envvar(RETICULATE_VIRTUALENV_STARTER = python)

    expect_null(virtualenv_starter(python))
    testthat::local_mocked_bindings(check_forbidden_install = function(...) NULL)
    expect_error(virtualenv_create(tempfile(), python = python, packages = FALSE),
                 "Suitable Python installation for creating a venv not found")
  }

  starters <- virtualenv_starter(all = TRUE)
  if (!nrow(starters))
    skip("No virtualenv starters found")

  expect_true(all(starters$version >= "3"))
  is_free_threaded <- vapply(
    starters$path,
    python_is_free_threaded_via_vv,
    logical(1),
    USE.NAMES = FALSE
  )
  expect_false(any(is_free_threaded))
})

test_that("virtualenv_create reports an unmatched version constraint", {
  testthat::local_mocked_bindings(
    check_forbidden_install = function(...) NULL,
    virtualenv_starter = function(version) NULL
  )
  expect_error(virtualenv_create(tempfile(), version = "2.7"),
               "Requested version constraint: 2.7", fixed = TRUE)
  expect_error(virtualenv_create(tempfile(), ">=99"),
               "Requested version constraint: >=99", fixed = TRUE)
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

  python <- py_exe()
  if (python_is_free_threaded_via_vv(python))
    skip("Python interpreter is a free-threaded build")
  if (python_is_incompatible_arch(python))
    skip("Python interpreter was built for a different architecture than R")

  python <- normalizePath(python, winslash = "/", mustWork = TRUE)
  if (is_windows() && is_windows_app_store_python(python))
    skip("Python interpreter is a Windows App Store alias")

  expect_identical(virtualenv_starter(python), python)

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

test_that("conda_run2 stops on activation failure and python_munge_path falls back on Unix", {
  skip_on_os("windows")
  skip_if(!nzchar(Sys.which("bash")), "bash not available")

  # A relative entry must stay relative after activation.
  orig_path <- paste(Sys.getenv("PATH"), ".", sep = .Platform$path.sep)
  withr::local_envvar(PATH = orig_path)
  orig_parts <- strsplit(orig_path, .Platform$path.sep, fixed = TRUE)[[1L]]

  write_exec <- function(path, lines) {
    writeLines(lines, path)
    Sys.chmod(path, "0755")
  }

  # Put the synthetic conda root in a path with a space to exercise activate quoting.
  root <- file.path(withr::local_tempdir("fake-conda-"), "my conda")
  dir.create(file.path(root, "bin"), recursive = TRUE)
  conda_bin <- file.path(root, "bin", "conda")
  write_exec(conda_bin, c("#!/bin/sh", "echo stub-conda"))
  write_exec(file.path(root, "bin", "python"), c("#!/bin/sh", "echo WRONG_BASE_PYTHON"))

  env_good <- file.path(root, "envs", "good")
  env_warn <- file.path(root, "envs", "fail-warn")
  env_silent <- file.path(root, "envs", "fail-silent")
  env_127 <- file.path(root, "envs", "fail-127")
  for (env in c(env_good, env_warn, env_silent, env_127)) {
    dir.create(file.path(env, "bin"), recursive = TRUE)
    dir.create(file.path(env, "conda-meta"), recursive = TRUE)
    write_exec(file.path(env, "bin", "python"), c("#!/bin/sh", "echo GOOD_ENV_PYTHON"))
    writeLines(sprintf("# cmd: %s create -n %s", conda_bin, basename(env)),
               file.path(env, "conda-meta", "history"))
  }

  dir.create(file.path(env_good, "etc", "conda", "activate.d"), recursive = TRUE)
  hook_sh <- file.path(env_good, "etc", "conda", "activate.d", "hook.sh")
  write_exec(hook_sh, c("false", '[ -n "" ] && export UNUSED=1'))

  good_bin <- normalizePath(file.path(env_good, "bin"))
  write_exec(file.path(root, "bin", "activate"), c(
    sprintf('export PATH="%s:$PATH"', file.path(root, "bin")),
    "conda() {",
    '  if [ "$1" = "activate" ]; then',
    '    case "$2" in',
    '      good)',
    sprintf('        export PATH="%s:$PATH"', good_bin),
    sprintf('        . %s; \\hash -r ;;', shQuote(hook_sh)),
    '      warn-stdout)',
    '        echo "WARNING: activate stdout warning"',
    sprintf('        export PATH="%s:$PATH"; \\hash -r ;;', good_bin),
    sprintf('      %s) echo "WARNING: activation failed"; return 2 ;;', shQuote(normalizePath(env_warn))),
    sprintf('      %s) return 2 ;;', shQuote(normalizePath(env_silent))),
    sprintf('      %s) return 127 ;;', shQuote(normalizePath(env_127))),
    '      *) echo "EnvironmentNameNotFound: $2" >&2; return 2 ;;',
    "    esac",
    "  fi",
    "}"
  ))

  marker <- file.path(root, "ran.marker")
  status <- conda_run2(
    cmd_line = sprintf("touch %s; python", shQuote(marker)),
    conda = conda_bin, envname = "missing-env", intern = FALSE, echo = FALSE
  )
  expect_identical(status, 2L)
  expect_false(file.exists(marker))
  expect_identical(Sys.getenv("PATH"), orig_path)

  out_missing <- suppressWarnings(
    conda_run2("python", conda = conda_bin, envname = "missing-env", intern = TRUE)
  )
  expect_identical(attr(out_missing, "status"), 2L)
  expect_length(out_missing, 0L)

  # Successful activation keeps nonzero-ending activate.d hooks and stdout warnings working.
  out_good <- conda_run2("python", conda = conda_bin, envname = "good", intern = TRUE)
  expect_null(attr(out_good, "status"))
  expect_identical(out_good, "GOOD_ENV_PYTHON")
  expect_identical(Sys.getenv("PATH"), orig_path)

  out_warn <- conda_run2("python", conda = conda_bin, envname = "warn-stdout", intern = TRUE)
  expect_null(attr(out_warn, "status"))
  expect_identical(out_warn, c("WARNING: activate stdout warning", "GOOD_ENV_PYTHON"))

  # Failing bin/activate stops before cmd_line for envname = "base".
  broken <- withr::local_tempdir("broken-conda-")
  dir.create(file.path(broken, "bin"), recursive = TRUE)
  broken_conda <- file.path(broken, "bin", "conda")
  write_exec(broken_conda, c("#!/bin/sh", "echo stub-conda"))
  write_exec(file.path(broken, "bin", "activate"), "return 3")
  expect_identical(
    conda_run2(cmd_line = sprintf("touch %s", shQuote(marker)),
               conda = broken_conda, envname = "base", intern = FALSE, echo = FALSE),
    3L
  )
  expect_false(file.exists(marker))

  # python_munge_path() falls back to prepending python_dirs on warning, empty, or exit-127 failure.
  for (env in c(env_warn, env_silent, env_127)) {
    Sys.setenv(PATH = orig_path)
    suppressWarnings(python_munge_path(file.path(env, "bin", "python")))
    parts <- strsplit(Sys.getenv("PATH"), .Platform$path.sep, fixed = TRUE)[[1L]]
    expect_identical(parts[[1L]], normalizePath(file.path(env, "bin")))
    expect_true(all(orig_parts %in% parts))
    expect_false("WARNING: activation failed" %in% parts)
  }
})

test_that("use_condaenv() accepts a path to an environment named python*", {
  env <- file.path(withr::local_tempdir(), "python311")
  dir.create(file.path(env, "conda-meta"), recursive = TRUE)

  expect_no_error(use_condaenv(env, required = FALSE))
  expect_error(use_condaenv(env, required = TRUE), "does not exist")

  dir.create(file.path(env, "bin"))
  python <- file.path(env, if (is_windows()) "python.exe" else "bin/python")
  file.create(python)
  used <- NULL
  testthat::local_mocked_bindings(use_python = function(python, ...) used <<- python)

  expect_no_warning(use_condaenv(env, required = TRUE))
  expect_identical(used, normalizePath(python, winslash = "/"))
})

test_that("use_condaenv() and use_miniconda() handle default condaenv = NULL", {
  root <- withr::local_tempdir()
  conda <- file.path(root, if (is_windows()) "condabin/conda.bat" else "bin/conda")
  env_dirs <- file.path(root, "envs", c("r-reticulate", "custom"))
  pys <- file.path(env_dirs, if (is_windows()) "python.exe" else "bin/python")
  for (d in c(dirname(conda), file.path(env_dirs, "conda-meta"), dirname(pys)))
    dir.create(d, recursive = TRUE, showWarnings = FALSE)
  file.create(c(conda, pys))

  envs <- data.frame(name = character(), python = character(), stringsAsFactors = FALSE)
  seen_conda <- used <- NULL
  testthat::local_mocked_bindings(
    conda_list = function(conda = "auto") { seen_conda <<- conda; envs },
    use_python = function(python, required = NULL) used <<- list(python, required)
  )
  withr::local_envvar(RETICULATE_PYTHON_ENV = NA, RETICULATE_MINICONDA_PATH = root)

  expect_no_error(use_condaenv(conda = conda, required = FALSE))
  expect_null(used)
  expect_error(use_condaenv(conda = conda, required = TRUE), "r-reticulate")

  envs <- data.frame(name = c("r-reticulate", "custom"), python = pys, stringsAsFactors = FALSE)
  use_condaenv(conda = conda, required = TRUE)
  expect_identical(used, list(pys[[1L]], TRUE))
  use_condaenv(conda = conda, required = FALSE)
  expect_identical(used, list(pys[[1L]], FALSE))

  withr::with_envvar(c(RETICULATE_PYTHON_ENV = "custom"), use_condaenv(conda = conda, required = TRUE))
  expect_identical(used, list(pys[[2L]], TRUE))
  seen_conda <- used <- NULL
  withr::with_envvar(c(RETICULATE_PYTHON_ENV = env_dirs[[2L]]), use_condaenv(required = TRUE))
  expect_null(seen_conda)
  expect_identical(used, list(normalizePath(pys[[2L]], winslash = "/"), TRUE))

  use_miniconda(required = FALSE)
  expect_identical(seen_conda, normalizePath(conda, winslash = "/"))
  expect_identical(used, list(pys[[1L]], FALSE))
  use_miniconda()
  expect_identical(used, list(pys[[1L]], TRUE))

  seen_conda <- used <- NULL
  py_exe <- file.path(env_dirs[[1L]], if (is_windows()) "python.exe" else "bin/python.exe")
  expect_no_warning(use_condaenv(py_exe, required = TRUE))
  expect_null(seen_conda)
  expect_identical(used, list(py_exe, TRUE))
  if (!is_windows()) {
    link <- file.path(env_dirs[[1L]], "bin", "python3")
    expect_true(file.symlink(conda, link))
    expect_no_warning(use_condaenv(link, required = TRUE))
    expect_identical(used, list(link, TRUE))
  }
})
