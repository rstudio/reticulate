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
