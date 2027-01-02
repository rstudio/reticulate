test_that("py_require() accepts R date and date-time cutoffs", {
  session <- r_session(echo = FALSE, {
    library(reticulate)

    py_require(exclude_newer = as.Date("2006-12-02"))
    stopifnot(identical(py_require()$exclude_newer, "2006-12-02"))

    datetime <- as.POSIXct(
      "2006-12-02 02:07:43",
      tz = "America/New_York"
    ) + 0.125
    for (cutoff in list(datetime, as.POSIXlt(datetime))) {
      py_require(exclude_newer = cutoff, action = "set")
      stopifnot(identical(
        py_require()$exclude_newer,
        "2006-12-02T07:07:43Z"
      ))
    }
  })

  expect_null(attr(session, "status", exact = TRUE), info = paste(session, collapse = "\n"))
})


test_that("uv_run_tool() accepts R date and date-time cutoffs", {
  datetime <- as.POSIXct(
    "2006-12-02 02:07:43",
    tz = "America/New_York"
  ) + 0.125
  cutoffs <- list(
    as.Date("2006-12-02"),
    datetime,
    as.POSIXlt(datetime)
  )
  args <- list()
  testthat::with_mocked_bindings(
    for (cutoff in cutoffs) {
      uv_run_tool(
        "example",
        python_version = "exclude-newer-test",
        exclude_newer = cutoff
      )
    },
    uv_binary = function(...) "uv",
    uv_python_list = function(...) list(version = "exclude-newer-test"),
    uv_exec = function(command, ...) {
      args[[length(args) + 1L]] <<- command
      0L
    },
    .package = "reticulate"
  )

  exclude_newer <- vapply(args, function(x) {
    x[[match("--exclude-newer", x) + 1L]]
  }, character(1))
  expect_identical(
    exclude_newer,
    c(
      "2006-12-02",
      rep("2006-12-02T07:07:43Z", 2L)
    )
  )
})


test_that("uv_get_or_create_env() accepts R date cutoffs", {
  args <- NULL
  testthat::with_mocked_bindings(
    reticulate:::uv_get_or_create_env(
      packages = NULL,
      python_version = "3.11",
      exclude_newer = as.Date("2006-12-02")
    ),
    uv_binary = function(...) "uv",
    uv_python_list = function(...) list(version = "3.11", key = "cpython-3.11"),
    maybe_shQuote = identity,
    uv_exec = function(command, ...) {
      args <<- command
      writeLines("/tmp/python", command[[length(command)]])
      0L
    },
    .package = "reticulate"
  )

  expect_identical(
    args[[match("--exclude-newer", args) + 1L]],
    "2006-12-02"
  )
})


test_that("uv_get_or_create_env() keeps starter Python on PATH through uv execution", {
  orig_path <- paste(c("/bin", "./rel"), collapse = .Platform$path.sep)
  starter_dir <- "/reticulate-starter/bin"
  starter_bin <- paste0(starter_dir, "/python3.12")
  expected_path <- paste(c(orig_path, starter_dir), collapse = .Platform$path.sep)
  arch <- switch(R.version$arch, i386 = "x86", R.version$arch)
  py_json <- sprintf(
    '[{"key":"cpython-3.12.17-other","version":"3.12.17","version_parts":{"major":3,"minor":12,"patch":17},"path":null,"symlink":null,"url":null,"variant":"default","implementation":"cpython","arch":"other"},{"key":"cpython-3.12.16-native","version":"3.12.16","version_parts":{"major":3,"minor":12,"patch":16},"path":null,"symlink":null,"url":null,"variant":"default","implementation":"cpython","arch":"%s"}]',
    arch
  )

  withr::local_envvar(PATH = orig_path)
  starter_calls <- 0L
  starter_paths <- starter_bin
  fail_run <- empty_managed <- FALSE
  run_path <- run_cmd <- NULL
  run_env <- function(pref, ver = "3.12.16") {
    withr::with_envvar(
      c(UV_PYTHON_PREFERENCE = pref),
      reticulate:::uv_get_or_create_env(NULL, ver, NULL)
    )
  }

  testthat::local_mocked_bindings(
    uv_binary = function(...) "uv",
    virtualenv_starter = function(...) {
      starter_calls <<- starter_calls + 1L
      data.frame(path = starter_paths, stringsAsFactors = FALSE)
    },
    maybe_shQuote = identity,
    uv_exec = function(command, ...) {
      if (identical(command[[1L]], "python list")) {
        if (empty_managed && identical(command[[length(command)]], "only-managed")) {
          return("[]")
        }
        return(py_json)
      }
      run_path <<- Sys.getenv("PATH", unset = NA)
      run_cmd <<- command
      if (fail_run) return(2L)
      writeLines("/tmp/python", command[[length(command)]])
      0L
    },
    .package = "reticulate"
  )

  for (pref in list("only-system", NA)) {
    empty_managed <- is.na(pref)
    fail_run <- FALSE
    expect_identical(run_env(pref), "/tmp/python")
    expect_identical(run_path, expected_path)
    expect_identical(Sys.getenv("PATH", unset = NA), orig_path)
    fail_run <- TRUE
    expect_error(capture.output(run_env(pref), type = "message"), "py_require")
    expect_identical(Sys.getenv("PATH", unset = NA), orig_path)
  }

  starter_calls <- 0L
  empty_managed <- fail_run <- FALSE
  expect_identical(run_env("only-managed"), "/tmp/python")
  expect_identical(starter_calls, 0L)
  expect_identical(run_path, orig_path)

  starter_paths <- character()
  expect_identical(run_env("only-system"), "/tmp/python")
  expect_identical(run_path, orig_path)

  starter_paths <- starter_bin
  testthat::with_mocked_bindings({
    expect_identical(run_env("only-system", NULL), "/tmp/python")
    expect_identical(run_cmd[[match("--python", run_cmd) + 1L]], "cpython-3.12.16-native")
  }, is_windows = function() TRUE, .package = "reticulate")

  empty_managed <- TRUE
  withr::with_envvar(c(UV_PYTHON_PREFERENCE = NA), reticulate:::uv_python_list(uv = "uv"))
  expect_identical(Sys.getenv("PATH", unset = NA), orig_path)
})


test_that("uv_get_or_create_env() uses an offline starter off PATH", {
  uv <- reticulate:::uv_binary(bootstrap_install = FALSE)
  starters <- virtualenv_starter(all = TRUE)
  starters <- starters[starters$version >= "3.8", , drop = FALSE]
  skip_if(is.null(uv) || !nrow(starters), "uv or starter Python not available")

  starter <- starters[1L, , drop = FALSE]
  orig_path <- paste(c(withr::local_tempdir(), "./rel"), collapse = .Platform$path.sep)
  withr::local_envvar(c(
    PATH = orig_path, RETICULATE_UV = as.character(uv), UV_OFFLINE = "1",
    UV_PYTHON_DOWNLOADS = "never", UV_CACHE_DIR = withr::local_tempdir(),
    UV_PYTHON_INSTALL_DIR = withr::local_tempdir()
  ))
  testthat::local_mocked_bindings(virtualenv_starter = function(...) starter, .package = "reticulate")

  for (pref in list("only-system", NA)) {
    withr::with_envvar(c(UV_PYTHON_PREFERENCE = pref), {
      py <- reticulate:::uv_get_or_create_env(NULL, as.character(starter$version), NULL)
    })
    expect_true(is.character(py) && length(py) == 1L && file.exists(py))
    expect_identical(Sys.getenv("PATH", unset = NA), orig_path)
  }
})
