context("py_discover_config deduplication")

local_clean_discover_env <- function(envir = parent.frame(),
                                     fallback = NA_character_,
                                     workon_home = withr::local_tempdir(.local_envir = envir)) {
  withr::local_dir(withr::local_tempdir(.local_envir = envir), .local_envir = envir)
  withr::local_envvar(
    RETICULATE_PYTHON = NA_character_,
    RETICULATE_PYTHON_ENV = NA_character_,
    VIRTUAL_ENV = NA_character_,
    RETICULATE_USE_MANAGED_VENV = "no",
    RETICULATE_PYTHON_FALLBACK = fallback,
    PYTHON_SESSION_INITIALIZED = NA_character_,
    WORKON_HOME = workon_home,
    .local_envir = envir
  )

  old_req <- .globals$required_python_version
  old_use <- .globals$use_python_versions
  old_delay <- .globals$delay_load_imports
  withr::defer({
    .globals$required_python_version <- old_req
    .globals$use_python_versions <- old_use
    .globals$delay_load_imports <- old_delay
  }, envir = envir)

  .globals$required_python_version <- NULL
  .globals$use_python_versions <- character()
  .globals$delay_load_imports <- data.frame(
    module = character(),
    priority = integer(),
    environment = character(),
    stringsAsFactors = FALSE
  )

  testthat::local_mocked_bindings(
    main_process_python_info = function() NULL,
    .env = envir
  )

  workon_home
}

make_fake_config <- function(python, required_module = NULL,
                             python_versions = python, forced = NULL,
                             platform = if (is_windows()) windows_python_platform() else "64bit") {
  list(
    python = python,
    required_module = required_module,
    python_versions = python_versions,
    forced = forced,
    platform = platform,
    version = numeric_version("3.12")
  )
}

test_that("py_discover_config probes duplicate explicit and module hints once in order", {
  local_clean_discover_env()

  py_exe_name <- if (is_windows()) "python.exe" else "python"
  fallback_py <- file.path(withr::local_tempdir(), py_exe_name)
  file.create(fallback_py)
  withr::local_envvar(RETICULATE_PYTHON_FALLBACK = fallback_py)

  register_delay_load_import("numpy")
  register_delay_load_import("tensorflow", delay_load = list(environment = "r-tensorflow"))
  register_delay_load_import("keras", delay_load = list(environment = "r-keras"))
  register_delay_load_import("keras", delay_load = list(environment = "r-keras"))
  register_delay_load_import("torch")

  conda_calls <- 0L
  probed_envs <- character()
  orig_py_resolve <- py_resolve
  testthat::local_mocked_bindings(
    py_resolve = function(envname = NULL, type = c("auto", "virtualenv", "conda")) {
      probed_envs <<- c(probed_envs, envname)
      orig_py_resolve(envname = envname, type = type)
    },
    conda_list = function(conda = "auto") {
      conda_calls <<- conda_calls + 1L
      data.frame(name = character(), python = character(), stringsAsFactors = FALSE)
    },
    python_config = function(python, required_module = NULL,
                             python_versions = python, forced = NULL) {
      if (!file.exists(python) || dir.exists(python))
        return(NULL)
      make_fake_config(python, required_module, python_versions, forced)
    }
  )

  # required_module = "numpy" duplicates the delayed "numpy" entry;
  # use_environment = "r-tensorflow" duplicates both the delayed explicit hint
  # and the derived "r-tensorflow" name.
  cfg <- py_discover_config(required_module = "numpy", use_environment = "r-tensorflow")
  expect_identical(probed_envs, c("r-tensorflow", "r-keras", "r-numpy", "r-torch"))
  expect_identical(conda_calls, 4L)
  expect_identical(cfg$forced, "RETICULATE_PYTHON_FALLBACK")
  expect_identical(cfg$python, normalize_python_path(fallback_py)$path)
})

test_that("py_discover_config keeps optional use_python between explicit and derived hints", {
  local_clean_discover_env()

  opt_py <- file.path(withr::local_tempdir(), if (is_windows()) "python.exe" else "python")
  file.create(opt_py)
  .globals$use_python_versions <- opt_py
  register_delay_load_import("numpy", delay_load = list(environment = "r-explicit"))

  probed_envs <- character()
  orig_py_resolve <- py_resolve
  testthat::local_mocked_bindings(
    py_resolve = function(envname = NULL, type = c("auto", "virtualenv", "conda")) {
      probed_envs <<- c(probed_envs, envname)
      orig_py_resolve(envname = envname, type = type)
    },
    conda_list = function(conda = "auto") {
      data.frame(name = character(), python = character(), stringsAsFactors = FALSE)
    },
    python_config = function(python, required_module = NULL,
                             python_versions = python, forced = NULL) {
      if (!file.exists(python) || dir.exists(python))
        return(NULL)
      make_fake_config(python, required_module, python_versions, forced)
    }
  )

  cfg <- py_discover_config(required_module = "numpy")
  expect_identical(probed_envs, "r-explicit")
  expect_identical(cfg$python, normalize_python_path(opt_py)$path)
  expect_identical(cfg$forced, "use_python(, required = FALSE)")
})

test_that("py_discover_config handles NA, empty, and NULL hints cleanly", {
  local_clean_discover_env()

  py_exe_name <- if (is_windows()) "python.exe" else "python"
  fallback_py <- file.path(withr::local_tempdir(), py_exe_name)
  file.create(fallback_py)
  withr::local_envvar(RETICULATE_PYTHON_FALLBACK = fallback_py)

  .globals$delay_load_imports <- data.frame(
    module = c("scipy", "scipy"),
    priority = c(0L, 0L),
    environment = c(NA_character_, ""),
    stringsAsFactors = FALSE
  )

  probed_envs <- character()
  orig_py_resolve <- py_resolve
  testthat::local_mocked_bindings(
    py_resolve = function(envname = NULL, type = c("auto", "virtualenv", "conda")) {
      probed_envs <<- c(probed_envs, envname)
      orig_py_resolve(envname = envname, type = type)
    },
    conda_list = function(conda = "auto") {
      data.frame(name = character(), python = character(), stringsAsFactors = FALSE)
    },
    python_config = function(python, required_module = NULL,
                             python_versions = python, forced = NULL) {
      if (!identical(normalizePath(python, mustWork = FALSE),
                     normalizePath(fallback_py, mustWork = FALSE)))
        return(NULL)
      make_fake_config(python, required_module, python_versions, forced)
    }
  )

  cfg <- py_discover_config(required_module = NULL, use_environment = c(NA_character_, "", ""))
  expect_identical(probed_envs, c("", "r-scipy"))
  expect_identical(cfg$forced, "RETICULATE_PYTHON_FALLBACK")
})
