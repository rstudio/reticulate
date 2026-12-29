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

test_that("virtualenv_install() and py_install() preserve PEP 508 markers and apostrophes", {
  skip_on_cran()
  skip_if_no_python()

  tmp <- withr::local_tempdir()
  venv <- file.path(tmp, "venv")
  status <- system2(py_exe(), c("-m", "venv", shQuote(venv)), stdout = FALSE, stderr = FALSE)
  if (!identical(status, 0L))
    skip("test requires Python with venv module")

  venv_py <- virtualenv_python(venv)
  venv_pip <- tryCatch(pip_version(venv_py), error = function(e) numeric_version("0.0"))
  if (!file.exists(venv_py) || venv_pip < "8.1")
    skip("test requires virtual environment with pip >= 8.1")

  py_wheel <- file.path(tmp, "make_wheel.py")
  writeLines(c(
    "import sys, zipfile",
    "whl, name, ver = sys.argv[1], sys.argv[2], sys.argv[3]",
    "dist = '%s-%s.dist-info' % (name, ver)",
    "with zipfile.ZipFile(whl, 'w') as zf:",
    "    zf.writestr('%s/__init__.py' % name, 'VERSION = %r\\n' % ver)",
    "    zf.writestr('%s/METADATA' % dist, 'Metadata-Version: 2.1\\nName: %s\\nVersion: %s\\nProvides-Extra: extra\\n' % (name, ver))",
    "    zf.writestr('%s/WHEEL' % dist, 'Wheel-Version: 1.0\\nGenerator: reticulate\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n')",
    "    zf.writestr('%s/RECORD' % dist, '')"
  ), py_wheel)

  make_wheel <- function(dir, name, version = "0.1.0") {
    dir.create(dir, recursive = TRUE, showWarnings = FALSE)
    whl <- file.path(dir, sprintf("%s-%s-py3-none-any.whl", name, version))
    st <- system2(venv_py, c(shQuote(py_wheel), shQuote(whl), name, version))
    stopifnot(identical(st, 0L))
    whl
  }

  can_import <- function(pkg) {
    identical(
      system2(venv_py, c("-c", shQuote(paste("import", pkg))), stdout = FALSE, stderr = FALSE),
      0L
    )
  }

  find_dir <- file.path(tmp, "wheels")
  apos_dir <- file.path(tmp, "o'brien")

  for (nm in c(
    "pkga", "pkgb", "pkgskip", "pkgplain", "pkgpre1", "pkgpre2", "pkgpre3",
    "pkgq1", "pkgq2", "pkgextra", "pkgreq", "pkgconda1", "pkgconda2"
  )) {
    make_wheel(find_dir, nm)
  }
  whl_apos <- make_wheel(apos_dir, "pkgapos")
  whl_apos2 <- make_wheel(apos_dir, "pkgapos2")
  whl_ref <- make_wheel(find_dir, "pkgref")
  whl_conda <- make_wheel(apos_dir, "pkgconda3")

  base_opts <- c("--quiet", "--no-index", "--no-deps", "--no-cache-dir")
  find_opts <- c(base_opts, "--find-links", shQuote(find_dir))

  # Double-quoted and single-quoted PEP 508 markers (true and false)
  virtualenv_install(venv, 'pkga>=0.1; python_version >= "3.0"', pip_options = find_opts)
  virtualenv_install(venv, "pkgb>=0.1; sys_platform != 'nonexistent'", pip_options = find_opts)
  virtualenv_install(venv, 'pkgskip; python_version < "2.0"', pip_options = find_opts)
  expect_true(can_import("pkga"))
  expect_true(can_import("pkgb"))
  expect_false(can_import("pkgskip"))

  # Local wheel path containing an apostrophe
  virtualenv_install(venv, whl_apos, pip_options = base_opts)
  expect_true(can_import("pkgapos"))

  # Mixed vector via py_install(): plain, legacy outer-quoted, wholly quoted
  # strings containing the other quote type, extras, direct reference with
  # marker, and apostrophe path in one call
  ref_uri <- paste0(
    "file:///",
    utils::URLencode(sub("^/+", "", normalizePath(whl_ref, winslash = "/")), reserved = FALSE)
  )
  py_install(
    c(
      "pkgplain",
      "'pkgpre1>=0.1'",
      '"pkgpre2>=0.1"',
      shQuote("pkgpre3>=0.1"),
      '\'pkgq1>=0.1; python_version >= "3.0"\'',
      "\"pkgq2>=0.1; sys_platform != 'nonexistent'\"",
      "pkgextra[extra]>=0.1",
      paste0("pkgref @ ", ref_uri, '; python_version >= "3.0"'),
      whl_apos2
    ),
    envname = venv,
    method = "virtualenv",
    pip_options = find_opts
  )
  for (nm in c(
    "pkgplain", "pkgpre1", "pkgpre2", "pkgpre3",
    "pkgq1", "pkgq2", "pkgextra", "pkgref", "pkgapos2"
  )) {
    expect_true(can_import(nm), info = nm)
  }

  # Empty packages vector with a requirements file
  req_file <- file.path(tmp, "requirements.txt")
  writeLines('pkgreq>=0.1; python_version >= "3.0"', req_file)
  virtualenv_install(venv, character(0), requirements = req_file, pip_options = find_opts)
  expect_true(can_import("pkgreq"))

  # Unix-specific checks: shell metacharacters and conda_install(pip = TRUE)
  if (!is_windows()) {
    sentinel <- file.path(tmp, "shell-ran")
    expect_error(
      virtualenv_install(
        venv,
        c(
          paste0("pkg; touch ", sentinel),
          paste0("pkg'$(touch ", sentinel, ")"),
          paste0("pkg`touch ", sentinel, "`")
        ),
        pip_options = base_opts
      )
    )
    expect_false(file.exists(sentinel))

    if (!grepl(" ", tmp, fixed = TRUE)) {
      conda_bin <- file.path(tmp, "conda", "bin")
      dir.create(conda_bin, recursive = TRUE)
      fake_conda <- file.path(conda_bin, "conda")
      writeLines(c(
        "#!/bin/sh",
        'conda() { if [ "$1" = "activate" ]; then PATH="$2/bin:$PATH"; export PATH; fi; }'
      ), file.path(conda_bin, "activate"))
      writeLines("#!/bin/sh\nexit 0", fake_conda)
      Sys.chmod(c(file.path(conda_bin, "activate"), fake_conda), "0755")

      conda_install(
        envname = venv,
        packages = c(
          'pkgconda1>=0.1; python_version >= "3.0"',
          "pkgconda2>=0.1; sys_platform != 'nonexistent'",
          whl_conda
        ),
        pip = TRUE,
        conda = fake_conda,
        pip_options = find_opts
      )
      expect_true(can_import("pkgconda1"))
      expect_true(can_import("pkgconda2"))
      expect_true(can_import("pkgconda3"))
    }
  }
})

test_that("conda_install(pip = TRUE) strips embedded double quotes for Windows batch files", {
  fake_py <- file.path(withr::local_tempdir(), "python.exe")
  file.create(fake_py)

  captured <- NULL
  testthat::local_mocked_bindings(
    check_forbidden_install = function(...) NULL,
    conda_binary = identity,
    local_conda_paths = function(...) NULL,
    conda_python = function(...) fake_py,
    is_windows = function() TRUE,
    conda_run2 = function(cmd, args, ...) {
      captured <<- args
      0L
    }
  )

  conda_install(
    "test",
    c(
      "'Pillow<8.3'",
      '"Pillow>=1.0"',
      "C:/Users/O'Brien/pkg.whl",
      "scipy; sys_platform == 'win32'",
      'numpy; python_version < "3.13"'
    ),
    pip = TRUE,
    conda = "conda"
  )

  expect_identical(
    tail(captured, 5L),
    c(
      '"Pillow<8.3"',
      '"Pillow>=1.0"',
      "\"C:/Users/O'Brien/pkg.whl\"",
      "\"scipy; sys_platform == 'win32'\"",
      '"numpy; python_version < 3.13"'
    )
  )
})
