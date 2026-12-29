
#' R Interface to Python
#'
#' R interface to Python modules, classes, and functions. When calling into
#' Python R data types are automatically converted to their equivalent Python
#' types. When values are returned from Python to R they are converted back to R
#' types. The reticulate package is compatible with all versions of Python >= 3.6.
#' Integration with NumPy requires NumPy version 1.6 or higher.
#'
#' @name reticulate
#' @aliases reticulate-package
#' @keywords internal
#' @useDynLib reticulate, .registration = TRUE
#' @importFrom Rcpp evalCpp
"_PACKAGE"

# package level mutable global state
.globals <- new.env(parent = emptyenv())
.globals$required_python_version <- NULL
.globals$use_python_versions <- c()
.globals$py_config <- NULL
.globals$delay_load_imports <- data.frame(module = character(),
                                          priority = integer(),
                                          environment = character(),
                                          stringsAsFactors = FALSE)
.globals$suppress_warnings_handlers <- list()
.globals$class_filters <- list()
.globals$py_repl_active <- FALSE

is_python_initialized <- function() {
  !is.null(.globals$py_config)
}

is_ephemeral_venv_initialized <- function(python = NULL) {
  isTRUE(.globals$py_config$ephemeral) && (
    is.null(python) || python == .globals$py_config$python
  )
}

is_python_finalized <- function() {
  identical(.globals$finalized, TRUE)
}

ensure_python_initialized <- function(required_module = NULL) {

  # nothing to do if python is initialized
  if (is_python_initialized())
    return()

  if (is_python_finalized())
    stop("py_initialize() cannot be called more than once per R session or after py_finalize(). Please start a new R session.")

  # notify front-end (if any) that Python is about to be initialized
  callback <- getOption("reticulate.python.beforeInitialized")
  if (is.function(callback))
    callback()

  # make sure this module is used for an environment name.
  if(!is.null(required_module))
    register_delay_load_import(required_module)

  # perform initialization
  .globals$py_config <- initialize_python()

  # clear the global list of delay_load requests
  .globals$delay_load_imports <- NULL

  # remap output streams to R output handlers
  remap_output_streams()
  set_knitr_python_stdout_hook()

  if (is_windows() && ( is_rstudio() || is_positron() ))
    import("rpytools.subprocess")$patch_subprocess_Popen()

  # generate 'R' helper object
  py_inject_r()

  # inject hooks
  py_inject_hooks()

  # install required packages
  configure_environment()

  # notify front-end (if any) that Python has been initialized
  callback <- getOption("reticulate.python.afterInitialized")
  if (is.null(callback))
    callback <- getOption("reticulate.initialized")

  if (is.function(callback))
    callback()

  # re-install interrupt handler -- note that RStudio tries to re-install its
  # own interrupt handler when reticulate is initialized, but reticulate needs
  # to handle interrupts itself (and it can do so compatibly with RStudio)
  install_interrupt_handlers()

  # call init hooks
  call_init_hooks()

}


call_init_hooks <- function() {
  for (fun in get_hooks_list("reticulate.onPyInit")) {
    if (is.character(fun)) {
      fun <- get(fun)
    }
    fun()
  }
}

initialize_python <- function(required_module = NULL, use_environment = NULL) {

  # provide hint to install Miniconda if no Python is found
  python_not_found <- function(msg) {
    hint <- 'See the Python "Order of Discovery" here: https://rstudio.github.io/reticulate/articles/versions.html#order-of-discovery.'
    stop(paste(msg, hint, sep = "\n"), call. = FALSE)
  }

  # resolve top level module for search
  if (!is.null(required_module))
    required_module <- strsplit(required_module, ".", fixed = TRUE)[[1L]][[1L]]

  # find configuration
  config <- local({
    op <- options(reticulate.python.initializing = TRUE)
    on.exit(options(op), add = TRUE)
    py_discover_config(required_module, use_environment)
  })

  # check if R is embedded in an python environment
  py_embedded <- !is.null(main_process_python_info())

  # check for basic python pre-requisites
  if (is.null(config)) {
    python_not_found("Installation of Python not found, Python bindings not loaded.")
  } else if (config$version < "3") {
    stop(sprintf("Python 3 or newer is required; found Python %s.",
                 config$version), call. = FALSE)
  } else if (!is_windows() && is.null(config$libpython)) {
    python_not_found("Python shared library not found, Python bindings not loaded.")
  } else if (is_incompatible_arch(config)) {
    fmt <- "This build of R requires %s Python. The selected interpreter was built for %s."
    msg <- sprintf(fmt, windows_python_platform(), config$platform)
    python_not_found(msg)
  }

  # check numpy version and provide a load error message if we don't satisfy it
  numpy_load_error <- tryCatch(

    expr = {
      if (is.null(config$numpy) || config$numpy$version < "1.6")
        "installation of Numpy >= 1.6 not found"
      else
        ""
    },

    error = function(e) "<unknown>"

  )

  # if we're a virtual environment then set VIRTUAL_ENV (need to
  # set this before initializing Python so that module paths are
  # set as appropriate)
  if (nzchar(config$virtualenv))
    Sys.setenv(VIRTUAL_ENV = config$virtualenv)

  # set R_SESSION_INITIALIZED flag (used by rpy2)
  curr_session_env <- Sys.getenv("R_SESSION_INITIALIZED", unset = NA)
  Sys.setenv(R_SESSION_INITIALIZED = sprintf('PID=%s:NAME="reticulate"', Sys.getpid()))

  # prefer utf-8 encoding on Windows in RStudio
  if (is_rstudio()) {
    encoding <- Sys.getenv("PYTHONIOENCODING", unset = NA)
    if (is.na(encoding))
      Sys.setenv(PYTHONIOENCODING = "utf-8")
  }

  # munge PATH for python (needed so libraries can be found in some cases)
  oldpath <- python_munge_path(config$python)
  # also munge LD_LIBRARY_PATH on Linux
  # (needed for Python 3.12 preinstalled on GHA runners, perhaps other installations too)
  prefix_python_lib_to_ld_library_path(config$python)

  # on macOS, we need to do some gymnastics to ensure that Anaconda
  # libraries can be properly discovered (and this will only work in RStudio)
  if (is_osx()) local({

    symlink <- Sys.getenv("RSTUDIO_FALLBACK_LIBRARY_PATH", unset = NA)
    if (is.na(symlink))
      return()

    unlink(symlink)
    target <- dirname(config$libpython)
    file.symlink(target, symlink)

  })

  # initialize python
  tryCatch({

    # set PYTHONPATH (required to load virtual environments in some cases?)
    oldpythonpath <- Sys.getenv("PYTHONPATH")
    newpythonpath <- Sys.getenv(
      "RETICULATE_PYTHONPATH",
      unset = paste(
        config$pythonpath,
        system.file("python", package = "reticulate"),
        sep = .Platform$path.sep
      )
    )

    local({

      # Older Windows Pythons use the venv launcher's path to locate pyvenv.cfg.
      if (is_windows() && config$version < "3.11" &&
          config$exec_prefix != config$base_exec_prefix) {
        withr::local_envvar(c("__PYVENV_LAUNCHER__" = config$executable))
        version <- numeric_version(sub("[^0-9.].*$", "", config$version_string))
        if (version < "3.7.4") {
          # Before 3.7.4 the Windows path initializer leaves cleanup to site.
          shim <- system.file("config/windows-venv", package = "reticulate", mustWork = TRUE)
          newpythonpath <- paste(normalizePath(shim), newpythonpath, sep = .Platform$path.sep)
        }
      }

      # set PYTHONPATH while we initialize
      Sys.setenv(PYTHONPATH = newpythonpath)
      on.exit(Sys.setenv(PYTHONPATH = oldpythonpath), add = TRUE)

      # A shim can select a venv without living next to its pyvenv.cfg.
      py_initialize(config$executable,
                    config$libpython,
                    config$pythonhome,
                    config$virtualenv_activate,
                    config$version$minor,
                    interactive(),
                    numpy_load_error)

    })

    },

    error = function(e) {
      Sys.setenv(PATH = oldpath)
      if (is.na(curr_session_env)) {
        Sys.unsetenv("R_SESSION_INITIALIZED")
      } else {
        Sys.setenv(R_SESSION_INITIALIZED = curr_session_env)
      }
      stop(e)
    }

  )

  # allow enabling the Python finalizer
  reg.finalizer(.globals, function(e) {
    try(py_allow_threads_impl(FALSE))
    if (tolower(Sys.getenv("RETICULATE_ENABLE_PYTHON_FINALIZER")) %in% c("true", "1", "yes"))
      py_finalize()
  }, onexit = TRUE)

  # set available flag indicating we have py bindings
  config$available <- TRUE

  if (py_embedded) {

    # we need to insert path to rpytools directly for embedded R
    path <- system.file("python", package = "reticulate")
    fmt <- "import sys; sys.path.append(%s)"
    cmd <- sprintf(fmt, shQuote(path))

    py_run_string_impl(cmd)

  }

  local({
    # patch sys.executable to point to python.exe, not Rterm.exe or rsession-utf8.exe, #1258
    patch <- sprintf("import sys; sys.executable  = r'''%s'''",
                     config$executable)
    py_run_string_impl(patch, local = TRUE)
  })

  if (nzchar(config$base_executable)) local({
    # just like sys.executable, patch to point to python.exe, not Rterm.exe
    # need to patch for multiprocessing to work on windows, perhaps other things too.
    # in venvs, _base_executable should point to the venv starter, #1430
    patch <- sprintf("import sys; sys._base_executable = r'''%s'''",
                     config$base_executable)
    py_run_string_impl(patch, local = TRUE)
  })

  # ensure modules can be imported from the current working directory
  py_run_string_impl("import sys; sys.path.insert(0, '')", local = TRUE)

  # if this is a conda installation, set QT_QPA_PLATFORM_PLUGIN_PATH
  # https://github.com/rstudio/reticulate/issues/586
  py_set_qt_qpa_platform_plugin_path(config)

  if (was_python_initialized_by_reticulate()) {
    allow_threads <- Sys.getenv("RETICULATE_ALLOW_THREADS", "true")
    allow_threads <- tolower(allow_threads) %in% c("true", "1", "yes")
    if (allow_threads) {
      py_allow_threads_impl(TRUE)
    }
  }

  if (nzchar(config$virtualenv)) {
    check_required_packages <- Sys.getenv("RETICULATE_CHECK_REQUIRED_PACKAGES", "true")
    check_required_packages <- tolower(check_required_packages) %in% c("true", "1", "yes")
    if (check_required_packages) {
      tryCatch(check_virtualenv_required_packages(config), error = function(e) {
        # ignore errors, this should never block initialization
      })
    }
  }

  # return config
  config
}

#' @returns Invisibly returns TRUE if all required packages are installed.
#'  It returns `NULL` if it is unable to perform the check.
#'  Returns `FALSE` if required packages are missing, but also issues warnings
#'  containing more details about the missing packages.
#'  Also warns (without changing the return value) if the Python version does not satisfy `py_require()`.
check_virtualenv_required_packages <- function(config) {

  # TODO: also warn if py_require() is called after reticulate has initialize Python.

  required <- py_require()$python_version
  # skip constraints the checkers can't compare, like "3.14.0rc1" or "~=3.12"
  comparable <- grep("^([<>]=?|[!=]=)?\\s*[0-9]+(\\.[0-9]+)*(\\.\\*)?$", required, value = TRUE)
  version <- if (
    is.character(config$version_string) &&
      length(config$version_string) == 1L &&
      !is.na(config$version_string)
  ) {
    sub("^([0-9]+(\\.[0-9]+)*).*$", "\\1", config$version_string)
  } else {
    ""
  }
  if (length(comparable) && grepl("^[0-9]+(\\.[0-9]+)*$", version)) {
    for (check in as_version_constraint_checkers(comparable)) {
      if (!isTRUE(check(version))) {
        warning_or_startup_message(
          "The Python version requirement declared via `py_require()` is not",
          " satisfied by the selected Python environment: (", config$python, ")\n",
          "  required: ", paste0(required, collapse = ","), "\n",
          "  selected: ", version,
          call. = FALSE
        )
        break
      }
    }
  }

  # we don't install uv if it's not yet installed
  uv <- uv_binary(bootstrap_install = FALSE)
  if (is.null(uv)) {
    return(invisible(NULL))
  }
  # force uv to use the selected python binary.
  # in principle this could be ommited assuming that VIRTUAL_ENV is set

  packages <- py_require()$packages
  if (length(packages) == 0) {
    return(invisible(TRUE))
  }

  args <- c("pip install --dry-run --no-deps",
            "--color never --no-progress",
            "--no-build",
            # "--verbose",
            # "--offline", # we don't set offline because it blocks env resolution
            "--no-config",
            "--python", maybe_shQuote(config$python),
            maybe_shQuote(packages))

  suppressWarnings({
    pip_output <- uv_exec(args, stdout = TRUE, stderr = TRUE, uv = uv)
  })

  status <- attr(pip_output, "status") %||% 0L
  if (status != 0L) {
    # check failed.
    # there are a few possible reasons:
    # 1) a required package is not available in the index.
    # No solution found when resolving dependencies:
    #   ╰─▶ Because <pkg> was not found in the package registry and you require <pkg>,
    #       we can conclude that your requirements are unsatisfiable.
    # 2) Any failure to access the index (timeouts, network issues, etc)
    #    same error as above. Since there's no way to differentiate these cases,
    #    we just return NULL.
    return(invisible(NULL))
  }

  # we don't want this to trigger package downloads. we forward
  # downloading lines to warnings so that we can detect if a download
  # happened on CI.
  # In case uv downloads a package with the --no-progress option it would show something
  # like:
  # Resolved 3 packages in 2ms
  # Downloading numba (2.6MiB) <-
  # Downloading numba <-
  # Prepared 1 package in 579ms
  # Uninstalled 2 packages in 61ms
  # Installed 2 packages in 11ms
  # - llvmlite==0.43.0
  # + llvmlite==0.44.0
  # - numba==0.60.0
  # + numba==0.61.0
  if (any(grepl("downloading", pip_output, ignore.case = TRUE))) {
    warning_or_startup_message(paste(
      pip_output[grepl("downloading", pip_output, ignore.case = TRUE)],
      collapse = "\n"
    ), call. = FALSE)
  }

  # uv pip doesn't have an option to produce structured output,
  # the best we can do is parse using a regex.
  # the output contains lines like:
  # > Would install <n> packages
  # we use that to determine if any packages would be installed
  pattern <- "Would install (\\d+) package(s)?"
  would_install <- any(grepl(pattern, pip_output))

  if (would_install) {
    # subset the py_require()$packages vector to keep only those that
    # match output from `uv pip install`.

    # keep lines that list packages like " + docutils==1.2.3" or " + pkg @ ..."
    would_install_pkgs <- grep("^ \\+ [^=@]+(==|@)", pip_output, value = TRUE)

    # extract just the package name like "docutils"
    would_install_pkgs <- sub("^ \\+ ([^=@]+)(==|@).*", "\\1", would_install_pkgs)

    # With --no-deps, every addition was requested. For a bare path or URL
    # without a declared name, report the distribution name supplied by uv.
    would_install_names <- py_requirement_name(would_install_pkgs)
    package_names <- py_requirement_name(packages)
    would_install_pkgs <- c(
      packages[package_names %in% would_install_names],
      setdiff(would_install_names, package_names)
    )
    warning_or_startup_message(
      "Some Python package requirements declared via `py_require()` are not",
      " installed in the selected Python environment: (", config$python, ")\n",
      "  ", paste0(would_install_pkgs, collapse=" "),
      call. = FALSE
    )
    return(invisible(FALSE))
  }

  invisible(TRUE)
}

# unused presently, formerly called from initialize_python()
# https://github.com/rstudio/reticulate/commit/e8c82a1f95eb97c4e5fc27b6550a4498827438e0#r122213856
check_forbidden_initialization <- function() {

  if (is_python_initialized())
    return(FALSE)

  override <- getOption(
    "reticulate.allow.package.initialization",
    default = FALSE
  )

  if (identical(override, TRUE))
    return(FALSE)

  calls <- sys.calls()
  frames <- sys.frames()

  for (i in seq_along(calls)) {

    call <- calls[[i]]
    frame <- frames[[i]]
    if (!is_package_loading(list(call)))
      next

    pkgname <- tryCatch(
        get("pkgname", envir = frame),
        error = function(e) "<unknown>"
      )

    fmt <- paste(
      "package '%s' attempted to initialize Python in %s().",
      "Packages should not initialize Python themselves; rather, Python should",
      "be loaded on-demand as requested by the user of the package. Please see",
      "vignette(\"python_dependencies\", package = \"reticulate\") for more details."
    )

    msg <- sprintf(fmt, pkgname, call[[2]])
    warning(msg)

  }

}

check_forbidden_install <- function(label) {

  # escape hatch for users who know, or claim to know, what they're doing
  envvar <- Sys.getenv("_RETICULATE_I_KNOW_WHAT_IM_DOING_", unset = NA)
  if (identical(tolower(envvar), "true"))
    return(FALSE)

  # if this is being called as part of R CMD check, then warn
  # (error in future versions)
  if (is_r_cmd_check()) {
    fmt <- "cannot install %s during R CMD check"
    msg <- sprintf(fmt, label)
    warning(msg)
    return(TRUE)
  }

  FALSE

}

py_set_qt_qpa_platform_plugin_path <- function(config) {

  # only done on Windows since that's where we see all the issues
  if (!is_windows())
    return(FALSE)

  candidates <- file.path(config$prefix, c("Library/plugins/platforms",
                                           "../../Library/plugins/platforms"))
  paths <- candidates[dir.exists(candidates)]
  if (!length(paths))
    return(FALSE)

  path <- normalizePath(paths[[1L]], winslash = "\\", mustWork = TRUE)
  os <- py_module_import("os", convert = FALSE)
  py_set_item(py_get_attr(os, "environ"), "QT_QPA_PLATFORM_PLUGIN_PATH", path)
  TRUE

}
