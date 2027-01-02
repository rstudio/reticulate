test_that("conda_run2 can suppress stdout and stderr independently", {
  if (!is_windows())
    skip_if(!nzchar(Sys.which("bash")), "bash not available")

  stdout <- withr::local_tempfile()
  stderr <- withr::local_tempfile()
  result <- in_fresh_r({
    # A no-op activation in the temporary base environment.
    win <- .Platform$OS.type == "windows"
    conda <- file.path(tempdir(), if (win) "conda.bat" else "conda")
    if (win)
      writeLines(c("@echo off", "1>&2 echo launcher", "echo %~dp0"), conda)
    else
      file.create(conda)
    writeLines(if (win) "@exit /b 0" else ":",
               file.path(tempdir(), if (win) "activate.bat" else "activate"))
    cmd <- if (win) "echo shown&1>&2 echo error" else "echo shown; echo error >&2"
    run <- function(...) {
      reticulate::conda_run2(
        cmd_line = cmd, conda = conda,
        envname = "base", echo = FALSE, ...
      )
    }
    list(run(ignore.stdout = TRUE), run(ignore.stderr = TRUE),
         run(ignore.stderr = TRUE, intern = TRUE))
  }, stdout = stdout, stderr = stderr)

  expect_identical(result, list(0L, 0L, "shown"))
  expect_identical(readLines(stdout), "shown")
  expect_identical(readLines(stderr), c(if (is_windows()) "launcher", "error"))
  expect_error(conda_run2("echo", intern = TRUE, ignore.stdout = TRUE),
               "Cannot capture and ignore stdout")
})

test_that("conda_run2 runs the whole command inside micromamba", {
  skip_on_os("windows")
  stdout <- withr::local_tempfile()
  stderr <- withr::local_tempfile()
  result <- in_fresh_r({
    env <- file.path(tempdir(), "test env")
    dir.create(env)
    conda <- file.path(tempdir(), "micromamba")
    # Simulate micromamba run -p <prefix> <command> ...
    writeLines(c("#!/bin/sh", 'export CONDA_PREFIX="$3"', "shift 3", 'exec "$@"'), conda)
    Sys.chmod(conda, "0755")
    run <- function(...) reticulate::conda_run2(
      cmd_line = 'echo "$CONDA_PREFIX"; echo "$CONDA_PREFIX" >&2',
      conda = conda, envname = env, ...
    )
    list(prefix = normalizePath(env),
         status = c(run(ignore.stdout = TRUE), run(ignore.stderr = TRUE), run()),
         captured = run(ignore.stderr = TRUE, intern = TRUE))
  }, stdout = stdout, stderr = stderr)

  expect_identical(result$status, c(0L, 0L, 0L))
  expect_identical(result$captured, result$prefix)
  # The same command echo moves to stdout when stderr is suppressed.
  output <- readLines(stdout)
  expect_match(output[1], 'echo "$CONDA_PREFIX"', fixed = TRUE)
  expect_identical(output[-1], rep(result$prefix, 2))
  expect_identical(readLines(stderr), c(result$prefix, output[1], result$prefix))
})

test_that("conda_search handles heterogeneous JSON records", {
  root <- withr::local_tempdir()
  conda <- file.path(root, "conda")
  file.create(conda)
  json <- paste0(
    '{"numpy":[',
    '{"name":"numpy","version":"1.26.4","build":"py312h1234_0",',
    '"channel":"https://conda.anaconda.org/conda-forge/linux-64",',
    '"depends":["python >=3.12,<3.13.0a0","libblas >=3.9"],"constrains":[],"size":7123456},',
    '{"name":"numpy","version":"2.0.0","build":"py312h5678_0",',
    '"channel":"https://conda.anaconda.org/conda-forge/linux-64",',
    '"depends":["python >=3.12,<3.13.0a0"],"size":7456789}],',
    '"numpy-base":[{"name":"numpy-base","version":"2.0.0","build":"py312h9999_0",',
    '"license":"BSD-3-Clause"}]}'
  )
  testthat::local_mocked_bindings(
    system2 = function(command, args, ...) if (identical(args, c("info", "--base"))) root else json,
    .package = "base"
  )

  expected <- data.frame(
    name = c("numpy-base", "numpy", "numpy"),
    version = c("2.0.0", "2.0.0", "1.26.4"),
    build = c("py312h9999_0", "py312h5678_0", "py312h1234_0"),
    channel = c(NA_character_, rep("https://conda.anaconda.org/conda-forge/linux-64", 2)),
    stringsAsFactors = FALSE
  )
  expect_identical(conda_search("numpy*", conda = conda), expected)
})

test_that("conda_search handles empty JSON and nonzero PackagesNotFoundError", {
  root <- withr::local_tempdir()
  conda <- file.path(root, "conda")
  file.create(conda)
  response <- structure(
    '{"exception_name":"PackagesNotFoundError","message":"not available"}',
    status = 1L
  )
  testthat::local_mocked_bindings(
    system2 = function(command, args, ...) if (identical(args, c("info", "--base"))) root else response,
    .package = "base"
  )

  expect_error(
    conda_search("missing-pkg", conda = conda),
    "error searching for packages \\[error code 1\\]"
  )

  response <- "{}"
  expect_identical(
    conda_search("missing-pkg", conda = conda),
    data.frame(name = character(), version = character(), build = character(),
               channel = character(), stringsAsFactors = FALSE)
  )
})
