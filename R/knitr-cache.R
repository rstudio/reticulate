#' Cache Python variables in knitr
#'
#' By default, `cache = TRUE` on a Python chunk saves only its output.
#' To also save Python variables, set
#' `knitr::opts_knit$set(reticulate.cache = TRUE)` in an uncached R setup
#' chunk. This enables variable caching for subsequent cached Python chunks
#' in the document. On a cache hit, knitr calls `cache_eng_python()` to
#' restore the variables for use in Python or through [py] in R.
#'
#' **Only use caches you trust.** Saving Python objects can run their
#' serialization methods. Restoring them can start Python, import modules
#' and execute arbitrary code with the permissions of the R process.
#' Restoration happens on a cache hit, even with `include = FALSE` or
#' `cache.lazy = TRUE` and even if no later chunk uses the variables.
#' See the [Python pickle documentation](https://docs.python.org/3/library/pickle.html).
#'
#' The cache can contain sensitive data that never appears in the rendered
#' document. Keep it private and out of version control. `cache.vars` limits
#' what is saved. It cannot make an untrusted cache safe to load. Even with
#' Python variable caching off, knitr still reads its own cache files.
#'
#' Caching variables requires knitr 1.39 or later and the Python package
#' dill (>= 0.3.6). For a managed Python environment, call
#' `reticulate::py_require("dill>=0.3.6")` in the same setup chunk.
#' For an existing environment, install dill there. If either requirement
#' is unmet, reticulate warns and knitr caches only the output.
#' When enabling variable caching for previously cached chunks, set
#' `cache.rebuild = TRUE` on those chunks for one render.
#'
#' Reticulate compares Python globals before and after the chunk.
#' It saves new names and names that now refer to a different object,
#' including new functions and classes. It also saves names bound by
#' top-level assignment statements and imports, even when the object is
#' unchanged. This covers repeated assignments like `x = 0` and dotted
#' imports like `import urllib.robotparser`. With `error = TRUE`, put
#' expected errors on separate lines. If any statement on a line fails,
#' reticulate relies only on changes to globals for that line.
#'
#' `cache.vars` replaces automatic selection. List **all** the names you
#' want to restore, for example `cache.vars = c("sales", "total")`. Use it
#' when a chunk modifies an existing object in place (`sales["tax"] = ...`)
#' or may assign the same object inside a loop, conditional or expression
#' (`print(x := 0)`). For a dotted import inside a conditional, bind the
#' submodule directly (`import urllib.robotparser as parser`) and save
#' `parser`. Only top-level imports are checked for submodules.
#'
#' You can also use `cache.vars` to exclude objects that cannot be saved,
#' such as file handles, generators and R callbacks. After reading `data`
#' with `with open(...) as f:`, use `cache.vars = "data"` to exclude `f`.
#' On Python 3.14 and later, dill may evaluate deferred type annotations
#' when saving a function. If a type is only imported for type checking,
#' quote the annotation or define the function in an uncached chunk.
#'
#' Each chunk is serialized separately. If two names must refer to the same
#' object after loading, save them together. Keep earlier class and function
#' definitions available to later chunks that use them. If their aliases
#' refer to different definitions on a cache hit, restoration stops.
#' Define named tuples in an uncached chunk or import them from a module.
#' This lets you cache their instances without losing methods or annotations.
#'
#' A cache hit skips the chunk body. Imported modules are loaded by name, so
#' they must still be available. Changes to module attributes, file writes,
#' R assignments and deletions of Python names are not replayed. Use knitr's
#' `dependson` or `cache.extra` options when a result depends on other inputs.
#' Rebuild the cache after changing Python versions or installing dill.
#'
#' @param options Chunk options supplied by knitr.
#' @return Invisible `NULL`.
#' @seealso [eng_python()], [knitr::cache_engines]
#' @export
cache_eng_python <- function(options) {
  # knitr has already loaded this chunk's metadata. Consume the Python entry
  # even if the current render hasn't opted in to restoring variables.
  entries <- knitr::knit_meta("reticulate_cache")
  if (!eng_python_cache_enabled(options))
    return(invisible(NULL))

  # load_cache() can leave earlier chunks' metadata in the same list.
  entry <- if (length(entries)) entries[[length(entries)]]
  if (!identical(entry$hash, options$hash)) {
    warning("No Python variables cached for chunk '", options$label,
            "'. Rebuild the cache with cache.rebuild = TRUE.", call. = FALSE)
    return(invisible(NULL))
  }
  # Empty chunks and displayed syntax errors ran no Python code.
  if (is.null(entry$data))
    return(invisible(NULL))

  # knitr runs the engine in the chunk's directory but calls the cache
  # engine from the render directory. Restore local imports from the former.
  withr::local_dir(yoink("knitr", "input_dir")())
  eng_python_initialize(options)
  if (eng_python_cache_available())
    import("rpytools.knitr_cache")$load_chunk(entry$data)
  invisible(NULL)
}

eng_python_cache_enabled <- function(options) {
  # An uncached child chunk can inherit its parent's hash via knit_child().
  if (is.null(options[["hash"]]) || !isTRUE(options[["cache"]] > 0) ||
      isFALSE(options$eval) || !isTRUE(knitr::opts_knit$get("reticulate.cache")))
    return(FALSE)

  # Earlier knitr versions leave new opts_knit settings in effect for
  # subsequent documents rendered in the same R session.
  if (package_version(getNamespaceVersion("knitr")) < "1.39") {
    warning("Caching Python variables requires knitr >= 1.39. ",
            "Only the chunk output will be cached.", call. = FALSE)
    return(FALSE)
  }
  TRUE
}

eng_python_cache_available <- function() {
  dill <- tryCatch(import("dill"), python.builtin.ImportError = clear_error_handler(NULL))
  if (!is.null(dill) && numeric_version(clean_version(dill$`__version__`)) >= "0.3.6")
    return(TRUE)

  warning("Caching Python variables requires dill >= 0.3.6. ",
          "Only the chunk output will be cached.", call. = FALSE)
  FALSE
}

eng_python_cache_save <- function(options, bindings) {
  data <- if (!is.null(bindings)) {
    vars <- options$cache.vars
    if (!is.null(vars))
      vars <- as.list(unname(vars))
    bindings$dump(vars)
  }
  entry <- structure(list(hash = options$hash, data = data), class = "reticulate_cache")

  # knitr purges <hash>.* after the engine returns. Append to the chunk's
  # metadata after rendering so knitr saves and invalidates both together.
  env <- knitr::knit_global()
  key <- yoink("knitr", "cache_meta_name")(options$hash)
  meta <- get0(key, envir = env, inherits = FALSE)
  assign(key, c(meta, list(entry)), envir = env)
}
