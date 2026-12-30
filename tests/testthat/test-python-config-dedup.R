context("Python discovery")

test_that("py_discover_config checks each environment hint once, in order", {
  result <- in_fresh_r({
    python <- Sys.getenv("RETICULATE_PYTHON")
    Sys.unsetenv(c("RETICULATE_PYTHON", "RETICULATE_PYTHON_ENV",
                   "PYTHON_SESSION_INITIALIZED", "VIRTUAL_ENV"))
    setwd(tempdir())
    Sys.setenv(RETICULATE_USE_MANAGED_VENV = "no",
               RETICULATE_VIRTUALENV_ROOT = tempfile(),
               RETICULATE_PYTHON_FALLBACK = python)

    # Record the Conda lookups that follow each missing virtualenv.
    probes <- character()
    testthat::local_mocked_bindings(
      conda_python = function(envname, ...) {
        probes <<- c(probes, envname)
        stop("Missing Conda environment")
      },
      .package = "reticulate"
    )

    reticulate::import("numpy", delay_load = TRUE)
    reticulate::import("tensorflow", delay_load = list(environment = "r-tensorflow"))
    reticulate::import("keras", delay_load = list(environment = c("r-keras", "r-keras")))
    reticulate::import("torch", delay_load = list(environment = c("", "")))

    discover <- function() {
      probes <<- character()
      cfg <- reticulate::py_discover_config("numpy", use_environment = "r-tensorflow")
      list(probes = probes, python = cfg$python, forced = cfg$forced)
    }

    fallback <- discover()
    reticulate::use_python(python, required = FALSE)
    list(fallback = fallback, optional = discover())
  }, python = py_exe())

  explicit <- c("r-tensorflow", "r-keras", "")
  expect_identical(result$fallback$probes, c(explicit, "r-numpy", "r-torch"))
  expect_identical(result$fallback$forced, "RETICULATE_PYTHON_FALLBACK")
  expect_identical(result$fallback$python, py_exe())

  # Optional use_python() takes precedence over module-derived names.
  expect_identical(result$optional$probes, explicit)
  expect_identical(result$optional$forced, "use_python(, required = FALSE)")
  expect_identical(result$optional$python, py_exe())
})
