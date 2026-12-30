
pip_version <- function(python) {

  # if we don't have Python, just return a placeholder version
  if (!file.exists(python))
    return(numeric_version("0.0"))

  local_prefix_python_lib_to_ld_library_path(python)

  # Check for pip without parsing a Python traceback. A broken installation
  # should still report the original import error.
  command <- paste(
    "import importlib.util, sys;",
    "sys.stdout.write(__import__('pip').__version__",
    "if importlib.util.find_spec('pip') else 'no pip')"
  )
  version <- suppressWarnings(
    system2(python, c("-c", shQuote(command)), stdout = TRUE, stderr = TRUE)
  )
  if (!is.null(attr(version, "status")))
    stopf("Failed to check the pip version with %s:\n%s",
          shQuote(python), paste(version, collapse = "\n"))
  if ("no pip" %in% version)
    stopf("This virtual environment has no pip. If ensurepip is available, run:\n  %s -m ensurepip",
          shQuote(python))

  # remove any beta components from version string
  idx <- regexpr("[[:alpha:]]", version)
  if (idx != -1)
    version <- substring(version, 1, idx - 1)

  # construct numeric version
  numeric_version(version)

}

pip_install <- function(python,
                        packages = NULL,
                        pip_options = character(),
                        ignore_installed = FALSE,
                        conda = "auto",
                        envname = NULL,
                        requirements = NULL,
                        no_user = TRUE)
{
  # construct command line arguments
  args <- c("-m", "pip", "install", "--upgrade",
            if (no_user) "--no-user")
  if (ignore_installed)
    args <- c(args, "--ignore-installed")
  args <- c(args, pip_options)


  if (!is.null(packages)) {
    # Retain shQuote() escapes only for a complete double-quoted argument.
    # On Unix an unescaped $ or backtick would still expand inside quotes.
    word <- if (is_windows()) '^"([^"\\\\]|\\\\.)*"$' else '^"([^"\\\\$`]|\\\\.)*"$'
    wrapped <- trimws(packages)
    keep <- grepl(word, wrapped) & grepl("\\", wrapped, fixed = TRUE)
    plain <- sub("^\\s*(['\"])(.*)\\1\\s*$", "\\2", packages[!keep])
    wrapped[!keep] <- maybe_shQuote(plain)
    packages <- wrapped
    args <- c(args, packages)
  }

  if (!is.null(requirements)) {
    args <- c(args, "-r", maybe_shQuote(requirements))
  }

  # figure out if we should go though conda_run()
  if (conda == "auto") {
    info <- python_info(python)
    if (info$type != "conda" || numeric_conda_version(info$conda) < "4.9")
      conda <- NULL
  }

  result <- if (is.null(conda) || identical(conda, FALSE)) {
    local_prefix_python_lib_to_ld_library_path(python)
    system2t(python, args)
  } else {
    # Windows Conda runs a batch file. Quote the Python arguments for cmd.exe.
    if (is_windows())
      args <- shQuote(args, type = "cmd2")
    conda_run2(python, args, conda = conda, envname = envname)
  }


  if (result != 0L) {
    pkglist <- paste(shQuote(packages), collapse = ", ")
    msg <- paste("Error installing package(s):", pkglist)
    stop(msg, call. = FALSE)
  }

  invisible(packages)
}

pip_uninstall <- function(python, packages) {

  local_prefix_python_lib_to_ld_library_path(python)
  # run it
  args <- c("-m", "pip", "uninstall", "--yes", packages)
  result <- system2t(python, args)
  if (result != 0L) {
    pkglist <- paste(shQuote(packages), collapse = ", ")
    msg <- paste("Error removing package(s):", pkglist)
    stop(msg, call. = FALSE)
  }

  packages

}

pip_freeze <- function(python) {
  stopifnot(is.character(python), length(python) == 1L, nzchar(python))

  local_prefix_python_lib_to_ld_library_path(python)

  uv <- uv_binary(bootstrap_install = FALSE)

  output <- if (!is.null(uv)) {
    uv_exec(
      c(
        "pip", "freeze",
        "--no-progress",
        "--color", "never",
        "--python", maybe_shQuote(python)
      ),
      stdout = TRUE,
      stderr = FALSE,
      uv = uv
    )
  } else {
    system2(python, c("-m", "pip", "freeze"), stdout = TRUE)
  }

  # match explicit version requests + direct references
  matches <- strsplit(output, "(==|@)")

  # keep original output string
  matches <- .mapply(c, list(matches, output), MoreArgs = NULL)

  # drop unmatched lines
  n <- vapply(matches, length, FUN.VALUE = numeric(1))
  matches <- matches[n == 3]

  # build output columns
  packages    <- vapply(matches, `[[`, 1L, FUN.VALUE = character(1))
  versions    <- vapply(matches, `[[`, 2L, FUN.VALUE = character(1))
  requirement <- vapply(matches, `[[`, 3L, FUN.VALUE = character(1))

  # return as data.frame
  data.frame(
    package     = packages,
    version     = versions,
    requirement = requirement,
    stringsAsFactors = FALSE
  )

}
