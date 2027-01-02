test_that("py_require() removes exact package requirements", {
  session <- r_session(echo = FALSE, {
    library(reticulate)
    py_require(c("numpy", "numpy==2", "pandas"), action = "set")
    py_require(c("numpy", "not-requested"), action = "remove")

    stopifnot(identical(py_require()$packages, c("numpy==2", "pandas")))
  })

  expect_null(attr(session, "status", exact = TRUE), info = paste(session, collapse = "\n"))
})

test_that("py_require() sets packages and Python versions independently", {
  session <- r_session(echo = FALSE, {
    library(reticulate)
    py_require(
      packages = c("numpy", "pandas"),
      python_version = c(">=3.10", "<3.14"),
      action = "set"
    )
    py_require(packages = "numpy", action = "set")

    requirements <- py_require()
    stopifnot(identical(requirements$packages, "numpy"))
    stopifnot(identical(
      requirements$python_version,
      c(">=3.10", "<3.14")
    ))

    py_require(python_version = "3.12", action = "set")

    requirements <- py_require()
    stopifnot(identical(requirements$packages, "numpy"))
    stopifnot(identical(requirements$python_version, "3.12"))
  })

  expect_null(attr(session, "status", exact = TRUE), info = paste(session, collapse = "\n"))
})

test_that("py_require() clears exclude_newer with its documented sentinels", {
  session <- r_session(echo = FALSE, {
    library(reticulate)

    py_require(exclude_newer = "2020-01-01")
    py_require(exclude_newer = NA, action = "remove")
    stopifnot(is.null(py_require()$exclude_newer))

    py_require(exclude_newer = "2020-01-01")
    py_require(exclude_newer = "", action = "remove")
    stopifnot(is.null(py_require()$exclude_newer))
  })

  expect_null(attr(session, "status", exact = TRUE), info = paste(session, collapse = "\n"))
})

test_that("printing requirements has a base fallback", {
  session <- r_session(echo = FALSE, {
    library(reticulate)

    package_py_require <- function(...) reticulate::py_require(...)
    package_py_require <- rlang::zap_srcref(package_py_require)
    environment(package_py_require) <- asNamespace("stats")
    package_py_require("example-package", python_version = ">=3.10")

    printed <- testthat::with_mocked_bindings(
      capture.output(print(py_require())),
      requireNamespace = function(...) FALSE,
      .package = "base"
    )
    stopifnot(
      grepl("^=+ Python requirements =+$", printed[[1L]]),
      any(grepl("^-- Current requirements -+$", printed)),
      any(grepl(
        "^-- Python requirement requests \\(in order\\) -+$",
        printed
      )),
      any(grepl("R package stats", printed, fixed = TRUE)),
      any(grepl("^    Action:   add$", printed))
    )
  })

  expect_null(attr(session, "status", exact = TRUE), info = paste(session, collapse = "\n"))
})

test_that("printing initialized requirements uses the active Python", {
  session <- r_session(echo = FALSE, {
    library(reticulate)
    import("sys")

    version <- as.character(py_version(patch = TRUE))
    Sys.setenv(RETICULATE_UV = file.path(tempdir(), "uv-that-must-not-run"))
    printed <- capture.output(print(py_require()))

    stopifnot(any(grepl(
      sprintf("Defaulted to '%s'", version),
      printed,
      fixed = TRUE
    )))
  })

  expect_null(attr(session, "status", exact = TRUE), info = paste(session, collapse = "\n"))
})

test_that("printed request sources are part of the returned snapshot", {
  session <- r_session(echo = FALSE, {
    library(reticulate)

    package_py_require <- function(...) reticulate::py_require(...)
    package_py_require <- rlang::zap_srcref(package_py_require)
    environment(package_py_require) <- asNamespace("stats")

    package_py_require("first-package", python_version = ">=3.10")
    requirements <- py_require()
    package_py_require("second-package")
    before <- capture.output(print(requirements))
    after <- capture.output(print(py_require()))

    stopifnot(any(grepl("first-package", before, fixed = TRUE)))
    stopifnot(!any(grepl("second-package", before, fixed = TRUE)))
    stopifnot(any(grepl("second-package", after, fixed = TRUE)))
  })

  expect_null(attr(session, "status", exact = TRUE), info = paste(session, collapse = "\n"))
})

test_that("diagnostic history retains committed requests in order", {
  session <- r_session(echo = FALSE, {
    library(reticulate)

    py_require("global-package")

    package_py_require <- function(...) reticulate::py_require(...)
    package_py_require <- rlang::zap_srcref(package_py_require)

    environment(package_py_require) <- asNamespace("stats")
    package_py_require("diagnostic-package")

    environment(package_py_require) <- asNamespace("graphics")
    package_py_require("diagnostic-package", action = "remove")

    requirements <- py_require()
    history <- requirements$history
    events <- tail(history, 3L)

    stopifnot(identical(
      names(requirements),
      c("python_version", "packages", "exclude_newer", "history")
    ))
    stopifnot(!"diagnostic-package" %in% requirements$packages)
    stopifnot(identical(history[[1L]]$requested_from, "reticulate"))
    stopifnot("numpy" %in% history[[1L]]$packages)
    stopifnot(identical(
      vapply(events, `[[`, character(1), "requested_from"),
      c("R_GlobalEnv", "stats", "graphics")
    ))
    stopifnot(identical(
      vapply(events, `[[`, character(1), "action"),
      c("add", "add", "remove")
    ))
    stopifnot(identical(
      lapply(events, `[[`, "packages"),
      list(
        "global-package",
        "diagnostic-package",
        "diagnostic-package"
      )
    ))
  })

  expect_null(attr(session, "status", exact = TRUE), info = paste(session, collapse = "\n"))
})

test_that("failed package late additions do not change requirements", {
  session <- r_session(echo = FALSE, {
    library(reticulate)

    py_require(python_version = ">=3.8")
    import("sys")

    package_py_require <- function(...) reticulate::py_require(...)
    package_py_require <- rlang::zap_srcref(package_py_require)
    environment(package_py_require) <- asNamespace("stats")

    before <- py_require()
    warning <- tryCatch(
      package_py_require("not a valid requirement"),
      warning = conditionMessage
    )

    stopifnot(
      grepl(
        "Call `py_require()` to remove or replace conflicting requirements",
        warning,
        fixed = TRUE
      ),
      identical(before, py_require())
    )
  })

  expect_null(attr(session, "status", exact = TRUE), info = paste(session, collapse = "\n"))
})

test_that("freezing requirements pins an initialized managed Python", {
  session <- r_session(echo = FALSE, {
    library(reticulate)
    py_require(python_version = ">=3.10")

    testthat::with_mocked_bindings(
      py_write_requirements(
        packages = NULL,
        python_version = NULL,
        freeze = TRUE,
        python = NULL
      ),
      is_ephemeral_venv_initialized = function(python = NULL) TRUE,
      py_version = function(patch = FALSE) {
        stopifnot(patch)
        numeric_version("3.11.9")
      },
      uv_binary = function(...) "uv",
      uv_python_list = function(...) list(version = "3.11.9"),
      select_python_version = function(constraints, versions) {
        stop("resolved: ", constraints, call. = FALSE)
      },
      .package = "reticulate"
    )
  })

  expect_match(session, "resolved: 3.11.9", fixed = TRUE, all = FALSE)
  expect_true(attr(session, "status", exact = TRUE) != 0L)
})

test_that("py_require() matches PEP 503 equivalent requirements after init", {
  session <- r_session(echo = FALSE, {
    library(reticulate)
    py_require(c("numpy", "PyYAML>=1", "python-dateutil"))
    import("sys")
    py_require("NumPy")
    py_require("pyyaml>=1")
    py_require("python_dateutil")
    py_require(c("NumPy", "pyyaml>=1", "python_dateutil"), action = "set")
    expect_err <- function(expr) stopifnot(tryCatch({ expr; FALSE }, error = function(e) TRUE))
    expect_err(py_require("numpy>=2"))
    expect_err(py_require("NumPy>2"))
    expect_err(py_require("pyyaml"))
    expect_err(py_require(c("NumPy", "pyyaml"), action = "set"))
  })
  expect_null(attr(session, "status", exact = TRUE), info = paste(session, collapse = "\n"))

  # Archive names and paths are literal. Named .zip specs normalize.
  archives <- r_session(force_managed_python = FALSE, echo = FALSE, {
    library(reticulate)
    expect_err <- function(expr) stopifnot(tryCatch({ expr; FALSE }, error = function(e) TRUE))
    files <- c("pip-26.3.1-py3-none-any.whl", "pip-26.3.1.tar", "pkg_name-1.0.tar.xz",
               "my_dir\\ok-1.0-py3-none-any.whl", "my_dir[old]/pkg-1.0-py3-none-any.whl")
    other <- c("pip-26.3-1-py3-none-any.whl", "pip-26.3-1.tar", "pkg-name-1.0.tar.xz",
               "my-dir\\ok-1.0-py3-none-any.whl", "my-dir[old]/pkg-1.0-py3-none-any.whl")
    declared <- c(files, "stream.zip>=0.0.70", "pkg_name[extra]>=1")
    py_require(declared, action = "set")
    activated <- character()
    testthat::with_mocked_bindings({
      for (i in seq_along(other)) {
        expect_err(py_require(replace(declared, i, other[i]), action = "set"))
        tryCatch(py_require(other[i]), error = function(e) NULL)
      }
      py_require("Stream_Zip>=0.0.70")
      py_require("pkg-name[extra]>=1")
      expect_err(py_require("stream.zip>=0.0.80"))
    },
    is_ephemeral_venv_initialized = function(...) TRUE,
    py_reqs_activate = function(manifest) {
      activated <<- c(activated, manifest$packages[[1L]])
      stop("activation triggered")
    }, .package = "reticulate")
    stopifnot(identical(activated, other))
  })
  expect_null(attr(archives, "status", exact = TRUE), info = paste(archives, collapse = "\n"))
})

test_that("py_require() virtualenv warning uses exact PEP 503 package names", {
  uv <- uv_binary()
  skip_if(is.null(uv), "uv is not available")
  py_base <- tryCatch(if (py_available(TRUE) && py_version() < "3.15") py_config()$base_executable, error = function(e) NULL)
  python_arg <- if (is.character(py_base) && length(py_base) == 1L && nzchar(py_base) && file.exists(py_base)) py_base else ">=3,<3.15"
  venv <- tempfile("venv-reqnames-")
  on.exit(unlink(venv, recursive = TRUE), add = TRUE)
  status <- system2(uv, c("venv", "--no-project", "--quiet", "--python", shQuote(python_arg), shQuote(venv)), stdout = FALSE, stderr = FALSE)
  skip_if(!identical(status, 0L), "failed to create uv virtualenv")
  venv <- normalizePath(venv, winslash = "/")

  sp <- system2(virtualenv_python(venv), c("-c", shQuote("import sysconfig; print(sysconfig.get_path('purelib'))")), stdout = TRUE)[[1L]]
  for (dist in list(c("polars_runtime_32-2.2.0.dist-info", "polars-runtime-32", "2.2.0"),
                    c("python_dateutil-2.9.0.dist-info", "python-dateutil", "2.9.0"))) {
    dir.create(file.path(sp, dist[[1L]]), recursive = TRUE)
    writeLines(c("Metadata-Version: 2.1", paste("Name:", dist[[2L]]), paste("Version:", dist[[3L]])),
               file.path(sp, dist[[1L]], "METADATA"))
  }

  expr <- bquote({
    library(reticulate)
    use_virtualenv(.(venv), required = TRUE)
    py_require(c("polars", "polars-runtime-32", "PyYAML>=6.0", "python_dateutil", "zope.interface"), action = "set")
    msgs <- character()
    withCallingHandlers(py_config(), warning = function(w) {
      msgs <<- c(msgs, conditionMessage(w)); invokeRestart("muffleWarning")
    })
    stopifnot(length(msgs) == 1L)
    listed <- strsplit(trimws(strsplit(msgs, "\n", fixed = TRUE)[[1L]][[2L]]), " ", fixed = TRUE)[[1L]]
    stopifnot(identical(listed, c("polars", "PyYAML>=6.0", "zope.interface")))
  })
  res <- do.call(r_session, list(force_managed_python = FALSE, echo = FALSE, exprs = expr))
  expect_null(attr(res, "status", exact = TRUE), info = paste(res, collapse = "\n"))

  expr_direct <- bquote({
    library(reticulate)
    use_virtualenv(.(venv), required = TRUE)
    named <- "pip @ file:///tmp/pip-26.3.1-py3-none-any.whl"
    py_require(c(named, "NumPy==2.6.0", "widget-1.0-py3-none-any.whl"), action = "set")
    msgs <- character()
    testthat::with_mocked_bindings(
      withCallingHandlers(py_config(), warning = function(w) {
        msgs <<- c(msgs, conditionMessage(w)); invokeRestart("muffleWarning")
      }),
      uv_binary = function(...) "/fake/uv",
      uv_exec = function(...) c("Would install 3 packages", " ~ numpy==2.6.0",
                                " - pip==26.2",
                                " + pip @ file:///tmp/pip-26.3.1-py3-none-any.whl",
                                " + widget @ file:///tmp/widget-1.0-py3-none-any.whl"),
      .package = "reticulate"
    )
    stopifnot(length(msgs) == 1L)
    listed <- trimws(strsplit(msgs, "\n", fixed = TRUE)[[1L]][[2L]])
    stopifnot(identical(listed, paste(named, "NumPy==2.6.0 widget")))
  })
  res_direct <- do.call(r_session, list(force_managed_python = FALSE, echo = FALSE, exprs = expr_direct))
  expect_null(attr(res_direct, "status", exact = TRUE), info = paste(res_direct, collapse = "\n"))
})

test_that("py_write_requirements() checks freeze and version status before writing", {
  dir <- withr::local_tempdir()
  req_file <- file.path(dir, "requirements.txt")
  ver_file <- file.path(dir, ".python-version")
  orig <- list(charToRaw("numpy==1.26.4\nscipy==1.13.1\n"), charToRaw("3.11.9\n"))
  writeBin(orig[[1L]], req_file)
  writeBin(orig[[2L]], ver_file)
  read_pair <- function() lapply(c(req_file, ver_file), function(p) readBin(p, "raw", file.info(p)$size))

  run_freeze <- function(uv_fn, sys_fn, packages = req_file, python_version = ver_file, quiet = FALSE) {
    testthat::with_mocked_bindings(
      testthat::with_mocked_bindings(
        withVisible(py_write_requirements(packages, python_version, freeze = TRUE, python = "/fake/python", quiet = quiet)),
        system2 = sys_fn, .package = "base"
      ),
      uv_exec = uv_fn, .package = "reticulate"
    )
  }

  sys_called <- FALSE
  expect_error(run_freeze(
    function(...) { warning("uv failed"); structure("partial==0.1", status = 2L) },
    function(...) { sys_called <<- TRUE; "Python 3.12.16" }
  ), "exit status 2")
  expect_false(sys_called)
  expect_identical(read_pair(), orig)

  expect_error(run_freeze(
    function(...) "numpy==2.0.0",
    function(...) { warning("python failed"); structure("Python 3.12", status = 1L) }
  ), "exit status 1")
  expect_identical(read_pair(), orig)

  empty <- expect_silent(run_freeze(function(...) character(), function(...) "Python 3.12.16", quiet = TRUE))
  expect_false(empty$visible)
  expect_identical(empty$value, list(packages = character(), python_version = "3.12.16"))
  expect_identical(list(readLines(req_file), readLines(ver_file)), list(character(), "3.12.16"))

  null_out <- expect_silent(run_freeze(function(...) "numpy==2.0.0", function(...) "Python 3.12.16", NULL, NULL))
  expect_true(null_out$visible)
  expect_identical(null_out$value, list(packages = "numpy==2.0.0", python_version = "3.12.16"))
  expect_identical(list(readLines(req_file), readLines(ver_file)), list(character(), "3.12.16"))

  msgs <- character()
  normal <- withCallingHandlers(
    run_freeze(function(...) c("numpy==2.0.0", "scipy==1.14.0"), function(...) "Python 3.12.16"),
    message = function(m) { msgs <<- c(msgs, conditionMessage(m)); invokeRestart("muffleMessage") }
  )
  expect_false(normal$visible)
  expect_identical(normal$value, list(packages = c("numpy==2.0.0", "scipy==1.14.0"), python_version = "3.12.16"))
  expect_identical(list(readLines(req_file), readLines(ver_file)), list(c("numpy==2.0.0", "scipy==1.14.0"), "3.12.16"))
  expect_length(msgs, 2L)
})
