in_fresh_r <- function(code, python = NULL, delay_numpy = FALSE, ...) {
  source_path <- if (pkgload::is_dev_package("reticulate"))
    getNamespaceInfo("reticulate", "path")

  callr::r(function(path, code, python, delay_numpy) {
    if (!is.null(python))
      Sys.setenv(RETICULATE_PYTHON = python)
    if (!is.null(path))
      pkgload::load_all(path, export_all = FALSE, helpers = FALSE, quiet = TRUE)

    if (delay_numpy) {
      # Hide NumPy during discovery, then let Python import the real package.
      blocker <- file.path(tempdir(), "numpy.py")
      writeLines("raise ImportError('NumPy unavailable')", blocker)
      paths <- c(tempdir(), Sys.getenv("PYTHONPATH"))
      Sys.setenv(PYTHONPATH = paste(paths[nzchar(paths)], collapse = .Platform$path.sep))
      stopifnot(reticulate::py_available(initialize = TRUE), !reticulate::py_numpy_available())
      unlink(blocker)
    }

    eval(code, globalenv())
  }, args = list(source_path, substitute(code), python, delay_numpy), ...)
}
