test_windows_arm64 <- function(x64, arm64) {
  stopifnot(.Platform$OS.type == "windows", R.version$arch == "aarch64",
            file.exists(x64), file.exists(arm64))

  # Exercise PATH and registry discovery independently of any interpreter the
  # environment selects, including the venv used by the other package checks.
  Sys.unsetenv(c("PYTHON_SESSION_INITIALIZED", "RETICULATE_PYTHON", "RETICULATE_PYTHON_ENV",
                 "RETICULATE_PYTHON_FALLBACK", "VIRTUAL_ENV"))
  Sys.setenv(RETICULATE_USE_MANAGED_VENV = "no", RETICULATE_VIRTUALENV_ROOT = tempdir())

  # Virtualenv starters are limited to interpreters this R can load. Both
  # fixtures are in the runner's tool cache, which is searched for starters.
  starters <- dirname(normalizePath(reticulate::virtualenv_starter(all = TRUE)$path))
  stopifnot(dirname(normalizePath(arm64)) %in% starters,
            !dirname(normalizePath(x64)) %in% starters,
            is.null(reticulate::virtualenv_starter(x64)),
            normalizePath(reticulate::virtualenv_starter(arm64)) == normalizePath(arm64))
  error <- tryCatch(reticulate::virtualenv_create("x64-starter", python = x64), error = conditionMessage)
  stopifnot(is.character(error), grepl("Suitable Python installation", error))

  # With only x64 Python on PATH, discover ARM64 Python from the registry.
  config <- withr::with_path(dirname(x64), action = "replace",
                            reticulate::py_discover_config())
  registered <- subset(reticulate::py_versions_windows(), type == "PythonCore" & arch == "arm64")
  stopifnot(identical(config$forced, "Windows Registry"), identical(config$platform, "win-arm64"),
            any(registered$version == as.character(config$version) &
                normalizePath(registered$executable_path) == normalizePath(config$python)))

  # PEP 514 tags are case-insensitive, and the registry preserves the spelling
  # a key was created with.
  key <- "HKCU\\Software\\Python\\PythonCore\\3.99-ARM64"
  uppercase <- local({
    stopifnot(system2("reg", c("query", shQuote(key)), stdout = FALSE, stderr = FALSE) != 0L)
    on.exit(system2("reg", c("delete", shQuote(key), "/f")))
    stopifnot(system2("reg", c("add", shQuote(paste0(key, "\\InstallPath")), "/ve",
                               "/d", shQuote(normalizePath(dirname(arm64))), "/f")) == 0L)
    subset(reticulate::py_versions_windows(), hive == "HCU" & version == "3.99")
  })
  stopifnot(identical(uppercase$arch, "arm64"))

  # A managed environment must use native Python even when uv already has
  # an x64 installation of the requested version or finds x64 first on PATH.
  uv <- as.character(reticulate:::uv_binary())
  installs <- file.path(tempdir(), "uv", "python")
  for (preference in c("only-managed", "system", "only-system")) {
    callr::r(function(uv, preference, installs, pythons) {
      Sys.setenv(RETICULATE_PYTHON = "managed", RETICULATE_UV = uv,
                 UV_PYTHON_PREFERENCE = preference, UV_PYTHON_INSTALL_DIR = installs,
                 UV_PYTHON_NO_REGISTRY = "1")
      install <- c("python", "install", "--no-bin", "--no-registry")
      version <- "3.14.0"
      if (preference == "only-managed") {
        stopifnot(system2(uv, c(install, "cpython-3.14.0-windows-x86_64-none")) == 0L)
      } else if (preference == "system") {
        # Offer the same native build outside uv's managed directory. uv must
        # see this starter when it creates the environment, too.
        root <- file.path(tempdir(), "system")
        key <- "cpython-3.14.0-windows-aarch64-none"
        stopifnot(system2(uv, c(install, "--install-dir", shQuote(root), key)) == 0L)
        starter <- file.path(root, key, "python.exe")
        Sys.setenv(RETICULATE_VIRTUALENV_STARTER = starter)
      } else {
        withr::local_path(dirname(pythons))
        version <- "3.14"
      }
      reticulate::py_require(python_version = version)
      config <- reticulate::py_config()
      stopifnot(isTRUE(config$ephemeral), identical(config$platform, "win-arm64"),
                reticulate::py_version(patch = preference != "only-system") == version)
      if (preference == "system")
        stopifnot(normalizePath(config$base_executable) == normalizePath(starter))
    }, args = list(uv, preference, installs, c(x64, arm64)))
  }

  # Give the two PATH candidates independent installations of NumPy.
  venvs <- file.path(tempdir(), c("r-json", "arm64"))
  pythons <- c(x64, arm64)
  for (i in seq_along(pythons))
    stopifnot(system2(pythons[[i]], c("-m", "venv", shQuote(venvs[[i]]))) == 0L)

  bins <- file.path(venvs, "Scripts")
  launchers <- file.path(bins, "python.exe")
  for (exe in launchers)
    stopifnot(system2(exe, c("-m", "pip", "install", "--only-binary=:all:", "numpy")) == 0L)

  # Both venvs provide python.exe. The x64 launcher must not hide the ARM64 one.
  withr::local_path(bins, action = "replace")
  python <- launchers[[2L]]
  stopifnot(normalizePath(Sys.which("python")) == normalizePath(launchers[[1L]]))
  config <- reticulate::py_discover_config()
  stopifnot(identical(config$forced, "PATH"),
            normalizePath(config$python) == normalizePath(python))

  # Skip the x64 venv both as a preferred environment and as an implicit r-<module> match.
  preferred <- reticulate::py_discover_config("json", use_environment = basename(venvs))
  implicit <- reticulate::py_discover_config("json")
  stopifnot(identical(preferred$forced, 'import("json")'),
            normalizePath(preferred$python) == normalizePath(python),
            identical(implicit$forced, "PATH"),
            normalizePath(implicit$python) == normalizePath(python))

  # Keep py_exe() from supplying the ARM64 venv to the starter search.
  starters <- withr::with_envvar(c(RETICULATE_PYTHON = x64),
                                 reticulate::virtualenv_starter(all = TRUE))
  stopifnot(normalizePath(python) %in% normalizePath(starters$path))

  # Also exercise the preference for python3 over python across architectures.
  python3 <- file.path(bins[[1L]], "python3.exe")
  stopifnot(file.rename(launchers[[1L]], python3))
  stopifnot(file.exists(python), file.exists(python3),
            normalizePath(Sys.which("python3")) == normalizePath(python3),
            normalizePath(Sys.which("python")) == normalizePath(python))

  # Hide NumPy from every candidate, including registered interpreters.
  no_numpy <- file.path(tempdir(), "no-numpy")
  dir.create(no_numpy)
  writeLines("raise ImportError('NumPy is unavailable during this probe')",
             file.path(no_numpy, "numpy.py"))
  without_numpy <- withr::with_envvar(c(PYTHONPATH = no_numpy), reticulate::py_discover_config())
  with_numpy <- reticulate::py_discover_config()
  stopifnot(is.null(without_numpy$numpy), !is.null(with_numpy$numpy),
            normalizePath(without_numpy$python) == normalizePath(python),
            normalizePath(with_numpy$python) == normalizePath(python))

  # An r-reticulate environment left by x64 R must not override native Python.
  default <- file.path(tempdir(), "r-reticulate")
  stopifnot(system2(x64, c("-m", "venv", "--without-pip", shQuote(default))) == 0L)
  config <- reticulate::py_discover_config()
  stopifnot(normalizePath(config$python) == normalizePath(python))

  Sys.setenv(RETICULATE_PYTHON = python3)
  error <- tryCatch(reticulate::py_config(), error = conditionMessage)
  stopifnot(is.character(error), grepl("win-arm64", error), grepl("win-amd64", error))

  # A package's optional request for x64 Python must not block a usable hint.
  Sys.unsetenv("RETICULATE_PYTHON")
  reticulate::use_python(x64, required = FALSE)
  reticulate::use_python(arm64, required = FALSE)
  config <- reticulate::py_discover_config()
  stopifnot(normalizePath(config$python) == normalizePath(arm64))

  Sys.setenv(RETICULATE_PYTHON = python)
  stopifnot(reticulate::py_eval("__import__('sysconfig').get_platform()") == "win-arm64")
}

x64 <- Sys.getenv("RETICULATE_TEST_PYTHON_X64")
if (nzchar(x64))
  test_windows_arm64(x64, Sys.getenv("RETICULATE_TEST_PYTHON_ARM64"))
