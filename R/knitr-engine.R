
.engine_context <- new.env(parent = emptyenv())

#' A reticulate Engine for Knitr
#'
#' This provides a `reticulate` engine for `knitr`, suitable for usage when
#' attempting to render Python chunks. Using this engine allows for shared state
#' between Python chunks in a document -- that is, variables defined by one
#' Python chunk can be used by later Python chunks.
#'
#' The engine can be activated by setting (for example)
#'
#' ```
#' knitr::knit_engines$set(python = reticulate::eng_python)
#' ```
#'
#' Typically, this will be set within a document's setup chunk, or by the
#' environment requesting that Python chunks be processed by this engine.
#' Note that `knitr` (since version 1.18) will use the `reticulate` engine by
#' default when executing Python chunks within an R Markdown document.
#'
#' @param options
#'   Chunk options, as provided by `knitr` during chunk execution.
#'
#' @section Printing pandas data frames:
#' In Quarto, a data frame displayed by a Python expression uses its Markdown
#' representation if available, or its notebook HTML representation. Pandas
#' display options such as `display.max_rows` apply to the HTML output.
#'
#' For PDF and Word, Quarto converts HTML tables. Other HTML representations,
#' such as a pandas summary, fall back to plain text. Tables also fall back
#' to plain text when a cell sets `html-table-processing: none`. With Quarto
#' 1.8 or later, this also applies to project, document and format settings.
#' If only a surrounding div disables table processing, use `print(df)`.
#'
#' In R Markdown, the default is Python's text representation. If the document
#' specifies a different `df_print` method, reticulate converts the data frame
#' to an R data frame and lets knitr print it.
#'
#' Use `print(df)` for plain text or set `options(reticulate.engine.render_df = FALSE)`
#' in an R setup chunk to use plain text throughout the document.
#'
#' @section Supported `knitr` chunk options:
#'
#' For most options, reticulate's python engine behaves the same as the default
#' R engine included in knitr, but they might not support all the same features.
#' Options in *italic* are equivalent to knitr, but with modified behavior.
#'
#' - *`eval`* (`TRUE`, logical): If `TRUE`, all expressions in the chunk are evaluated. If `FALSE`,
#'   no expression is evaluated. Unlike knitr's R engine, it doesn't support numeric
#'   values indicating the expressions to evaluate.
#' - *`echo`* (`TRUE`, logical): Whether to display the source code in the output document. Unlike
#'   knitr's R engine, it doesn't support numeric values indicating the expressions
#'   to display.
#' - `results` (`'markup'`, character): Controls how to display the text results. Note that this option only
#'   applies to normal text output (not warnings, messages, or errors). The behavior
#'   should be identical to knitr's R engine.
#' - *`fig.show = 'hold'`* groups saved figures after the chunk's code and
#'   text output. Inline HTML charts stay in place.
#' - `collapse` (`FALSE`, logical): Whether to, if possible, collapse all the source and output blocks
#'   from one code chunk into a single block (by default, they are written to separate blocks).
#'   This option only applies to Markdown documents.
#' - `error` (`TRUE`, logical): Whether to preserve errors. If `FALSE` evaluation stops
#'   on errors. (Note that RMarkdown sets it to `FALSE`).
#' - *`warning`* (`TRUE`, logical): Whether to preserve warnings in the output. If FALSE, all warnings
#'   will be suppressed. Doesn't support indices.
#' - `include` (`TRUE`, logical): Whether to include the chunk output in the output document.
#'   If `FALSE`, nothing will be written into the output document, but the code is still
#'   evaluated and plot files are generated if there are any plots in the chunk, so you
#'   can manually insert figures later.
#' - *`cache`* (`FALSE`, logical) controls whether knitr caches the output.
#'   To also save variables, set `knitr::opts_knit$set(reticulate.cache = TRUE)`
#'   in an uncached R setup chunk. Restoring objects can execute arbitrary
#'   code. See [cache_eng_python()] for setup and security considerations.
#' - *`cache.vars`* (`NULL` or a character vector) selects the names to save
#'   when variable caching is enabled. Use it for objects modified in place.
#'   If omitted, reticulate saves new or rebound globals and names from
#'   top-level assignments and imports.
#' - `dev`: The graphical device to generate plot files. See knitr documentation for
#'    additional information.
#' - `base.dir` (`NULL`; character): An absolute directory under which the plots
#'    are generated.
#' - `strip.white` (TRUE; logical): Whether to remove blank lines in the beginning
#'   or end of a source code block in the output.
#' - `dpi` (72; numeric): The DPI (dots per inch) for bitmap devices (dpi * inches = pixels).
#' - `fig.width`, `fig.height` (both are 7; numeric): Width and height of the plot
#'   (in inches), to be used in the graphics device.
#' - `fig.process` (`NULL`; function): A function to post-process saved figure
#'   files. It receives the figure file path (and optionally `options` or
#'   individual chunk options as named arguments) and must return a single
#'   character string.
#' - `label`: The chunk label for each chunk is assumed to be unique within the
#'   document. This is especially important for cache and plot filenames, because
#'   these filenames are based on chunk labels. Chunks without labels will be
#'   assigned labels like unnamed-chunk-i, where i is an incremental number.
#'
#' ### Python engine only options
#'
#' - **`jupyter_compat`** (FALSE, logical): If `TRUE` then, like in Jupyter notebooks,
#'   only the last expression in the chunk is printed to the output.
#' - **`out.width.px`**, **`out.height.px`** (810, 400, both integers): Width and
#'   height of the plot in the output document, which can be different with its
#'   physical `fig.width` and `fig.height`, i.e., plots can be scaled in the output
#'   document. Unlike knitr's `out.width`, this is always set in pixels.
#' - **`altair.fig.width`**, **`altair.fig.height`**: If set, is used instead of
#'   `out.width.px` and `out.height.px` when writing Altair charts.
#'
#' @export
eng_python <- function(options) {

  # check for unsupported knitr options
  options <- eng_python_validate_options(options)

  cache <- eng_python_cache_enabled(options)
  bindings <- NULL
  finish <- function(outputs) {
    wrap <- getOption("reticulate.engine.wrap", eng_python_wrap)
    output <- wrap(outputs, options)
    if (cache)
      eng_python_cache_save(options, bindings)
    output
  }

  # when 'eval = FALSE', we can just return the source code verbatim
  # (skip any other per-chunk work)
  if (identical(options$eval, FALSE)) {
    outputs <- list()
    if (!identical(options$echo, FALSE))
      outputs[[1]] <- structure(list(src = options$code), class = "source")
    return(finish(outputs))
  }

  # environment tracking the labels assigned to newly-created altair charts
  .engine_context$altair_ids <- new.env(parent = emptyenv())

  # a list of pending plots / outputs
  .engine_context$pending_plots <- stack()

  # A nested knit needs its own show callback and file numbering. knitr
  # numbers plots separately when it renders the saved images.
  rlang::local_bindings(.env = .engine_context, show = NULL, plot_number = 0L)

  eng_python_initialize(options)

  # helper function for extracting range of code, dropping blank lines
  extract <- function(code, range) {
    snippet <- code[range[1]:range[2]]
    paste(snippet, collapse = "\n")
  }

  # extract the code to be run -- we'll attempt to run the code line by line
  # and detect changes so that we can interleave code and output (similar to
  # what one sees when executing an R chunk in knitr). to wit, we'll do our
  # best to emulate the return format of 'evaluate::evaluate()'
  code <- options$code
  n <- length(code)
  if (n == 0)
    return(finish(list()))

  # use 'ast.parse()' to parse Python code and collect line numbers, so we
  # can split source code into statements
  ast <- import("ast", convert = TRUE)
  pasted <- paste(code, collapse = "\n")
  parsed <- tryCatch(ast$parse(pasted, "<string>"), error = identity)
  if (inherits(parsed, "error")) {
    error <- reticulate::py_last_error()
    if (identical(options$error, TRUE)) {
      outputs <- list(
        structure(list(src = code), class = "source"),
        paste(error$value, collapse = "\n")
      )
      return(finish(outputs))
    } else {
      stop(error$value, call. = FALSE)
    }
  }

  # iterate over top-level nodes and extract line numbers
  lines <- vapply(parsed$body, function(node) {
    if(py_version() >= "3.8")
      return(as_r_value(py_get_attr(node, "end_lineno")))
    # `end_lineno` attribute was introduced in python3.8
    # in earlier versions, fallback to using just lineno
    # note, this can result in comments being attached to
    # the wrong code chunk

    if (py_has_attr(node, "decorator_list") && length(node$decorator_list)) {
      out <- py_get_attr(node$decorator_list[[1]], "lineno")
    } else {
      out <- py_get_attr(node, "lineno")
    }

    as_r_value(out)
  }, integer(1))

  # it's possible for multiple statements to live on the
  # same line (e.g. `print("a"); print("b")`) so only keep
  # uniques
  lines <- unique(lines)

  # convert from lines to ranges (be sure to handle the zero-length case)
  ranges <- list()
  if (length(lines)) {

    if(py_version() >= "3.8") {
      # end_lineno attr only introduced in 3.8
      ends <- lines
      starts <- c(1L, ends[-length(ends)] + 1L)
    } else {
      starts <- lines
      ends <- c(lines[-1] - 1, length(code))
    }
    ranges <- mapply(c, starts, ends, SIMPLIFY = FALSE)
  }

  # Stash some options.
  is_hold <- identical(options$results, "hold")
  hide_text <- identical(options$results, "hide")
  hold_figures <- identical(options$fig.show, "hold")
  echo_source <- !is_hold && !identical(options$echo, FALSE)
  is_include <- isTRUE(options$include)
  jupyter_compat <- isTRUE(options$jupyter_compat)

  # line index from which source should be emitted
  pending_source_index <- 1

  # whether an error occurred during execution
  had_error <- FALSE

  # actual outputs to be returned to knitr
  outputs <- stack()

  # Figures can be held independently of the other results.
  held_outputs <- stack()
  held_figures <- NULL
  has_figures <- FALSE

  # Outputs to be appended to; these depend on the "hold" option.
  outputs_target <- if (is_hold) held_outputs else outputs

  # set up figure dimensions
  if (isTRUE(.globals$matplotlib_initialized)) {
    plt <- import("matplotlib.pyplot")
    plt$rc("figure", figsize = tuple(options$fig.width, options$fig.height))
  }

  # determine if we should capture errors
  # (don't capture errors during knit)
  capture_errors <-
    identical(options$error, TRUE) ||
    identical(getOption("knitr.in.progress", default = FALSE), FALSE)

  if(isFALSE(options$warning)) {
    py_catch_warnings_ctxt <-
      # need to set record = TRUE, otherwise custom implementations of
      # `warning.showwarning()` leak warnings out of the context.
      import("warnings", convert = FALSE)$catch_warnings(record = TRUE)
    py_catch_warnings_ctxt$`__enter__`()
    on.exit({
      py_catch_warnings_ctxt$`__exit__`(NULL, NULL, NULL)
    }, add = TRUE)
  }

  # Don't split the source at hidden text or deferred figures.
  emit <- function(value, echo = echo_source) {
    if (hide_text && is.character(value) && !is.object(value))
      return()
    if (is_include && inherits(value, "knit_image_paths")) {
      has_figures <<- TRUE
      if (hold_figures) {
        # Extend the first include_graphics() result so knitr sees one
        # group, without resolving its paths again under root.dir.
        if (is.null(held_figures))
          held_figures <<- value
        else
          held_figures[length(held_figures) + seq_along(value)] <<- value
        return()
      }
    }

    if (echo && pending_source_index <= range[2]) {
      src <- extract(code, c(pending_source_index, range[2]))
      if (!identical(options$collapse, TRUE) && identical(options$strip.white, TRUE))
        src <- sub("^\\n+", "", sub("\\n+$", "", src))
      outputs$push(structure(list(src = src), class = "source"))
      pending_source_index <<- range[2] + 1L
    }
    if (is_include)
      outputs_target$push(value)
  }

  # A nested py_capture_output() owns its own stream. Only flush the
  # snippet's capture before a plot or table.
  show <- function(value) {
    before <- capture$collect_output()
    if (nzchar(before))
      emit(before)
    emit(value)
  }

  # Storing the Python callback in this environment would keep the chunk
  # alive through the callback's reference to show().
  hook <- import("rpytools.output")$knitr_capture(
    eng_python_pandas_printer(options, show)
  )
  capture <- hook$`__enter__`()
  on.exit(hook$`__exit__`(NULL, NULL, NULL), add = TRUE)

  capture_output <- function(expr) {
    capture$`__enter__`()
    .engine_context$show <- show
    on.exit({
      .engine_context$show <- NULL
      capture$`__exit__`()
    })
    force(expr)
    capture$collect_output()
  }

  cache <- cache && eng_python_cache_available()
  if (cache)
    bindings <- import("rpytools.knitr_cache")$Chunk(parsed)

  for (i in seq_along(ranges)) {

    # extract range
    range <- ranges[[i]]
    last_range <- i == length(ranges)

    # extract code to be run
    snippet <- extract(code, range)

    # clear the last value object (so we can tell if it was updated)
    py_compile_eval("'__reticulate_placeholder__'")

    # use trailing semicolon to suppress output of return value
    suppress <- grepl(";\\s*$", snippet) || (jupyter_compat & !last_range)
    compile_mode <- if (suppress) "exec" else "single"

    # run code and capture output
    captured_stdout <- if (capture_errors) {
      tryCatch(
        py_compile_eval(snippet, compile_mode, capture = capture_output),
        error = function(e) {

          if (cache)
            bindings$failed(range[1], range[2])

          # if the chunk option is error = FALSE (the default).
          # we'll need to bail and not evaluate to the next python expression.
          if (identical(options$error, FALSE))
            had_error <- TRUE

          # format the exception object
          etype <- py_get_attr(e, "__class__")
          traceback <- import("traceback")
          paste0(traceback$format_exception_only(etype, e),
                 collapse = "")
        }
      )

    }
    else
      py_compile_eval(snippet, compile_mode, capture = capture_output)

    # handle matplotlib plots and other special output
    captured <- eng_python_autoprint(
      captured = captured_stdout,
      options  = options
    )

    # A trailing ';' suppresses output.
    # In jupyter mode, only the last expression in a chunk has repr() output.
    if (suppress)
      captured <- captured_stdout

    if (!identical(captured, ""))
      emit(captured)
    for (plot in .engine_context$pending_plots$data())
      emit(plot)
    .engine_context$pending_plots$clear()

    if (had_error && identical(options$error, FALSE))
      break
  }

  # if we have leftover input, add that now
  if (!had_error && echo_source && pending_source_index <= n) {
    leftover <- extract(code, c(pending_source_index, n))
    output <- structure(list(src = leftover), class = "source")
    outputs$push(output)
  }

  # check if we need to call matplotlib.pyplot.show()
  # for any pending undisplayed plots
  if(isTRUE(.globals$matplotlib_initialized)) {
    plt <- import("matplotlib.pyplot")
    if(length(plt$get_fignums()))
      plt$show()
  }

  for (plot in .engine_context$pending_plots$data())
    emit(plot, echo = FALSE)
  .engine_context$pending_plots$clear()


  # if we were using held outputs, we just inject the source in now
  if (is_hold) {
    output <- structure(list(src = code), class = "source")
    outputs$push(output)
  }

  # if we had held outputs, add those in now (merging text output as appropriate)
  text_output <- character()

  held_outputs <- held_outputs$data()
  for (i in seq_along(held_outputs)) {

    output <- held_outputs[[i]]
    if (!is.object(output) && is.character(output)) {

      # merge text output and save for later
      text_output <- c(text_output, held_outputs[[i]])

    } else {

      # add in pending text output
      if (length(text_output)) {
        output <- paste(text_output, collapse = "")
        outputs$push(output)
        text_output <- character()
      }

      # add in this piece of output
      outputs$push(held_outputs[[i]])
    }

  }

  # if we have any leftover held output, add in now
  if (length(text_output)) {
    output <- paste(text_output, collapse = "")
    outputs$push(output)
  }

  if (has_figures) {
    # knitr advances its shared counter for every image it renders.
    # Start captions at one, then resume any enclosing R chunk's count.
    plot_counter <- yoink("knitr", "plot_counter")
    previous_plots <- plot_counter() - 1L
    plot_counter(reset = TRUE)
    on.exit({
      plot_counter(reset = TRUE)
      for (i in seq_len(previous_plots))
        plot_counter()
    }, add = TRUE)
    if (hold_figures) {
      options$fig.num <- options$fig.num %||% length(held_figures)
      outputs$push(held_figures)
    }
  }
  finish(outputs$data())

}

eng_python_initialize <- function(options) {

  engine.path <- options[["engine.path"]]
  if (is.list(engine.path))
    engine.path <- engine.path[["python"]]

  # if Python has not yet been loaded, then try
  # to load it with the requested version of Python
  if (is.character(engine.path)) {
    if (!py_available())
      use_python(engine.path, required = TRUE)

    # double-check that we've loaded the requested Python
    conf <- py_config()
    requestedPython <- normalizePath(engine.path)
    actualPython <- normalizePath(conf$python)
    if (requestedPython != actualPython) {
      fmt <- "cannot honor request to use Python %s [%s already loaded]"
      msg <- sprintf(fmt, requestedPython, actualPython)
      warning(msg, immediate. = TRUE, call. = FALSE)
    }
  }

  ensure_python_initialized()
  py_inject_r()
  eng_python_initialize_hooks(options)

}

eng_python_pandas_printer <- function(options, show) {
  if (!getOption("reticulate.engine.render_df", TRUE) ||
      !isTRUE(options$include) || identical(options$results, "hide"))
    return(NULL)

  if (!is.null(knitr::opts_knit$get("quarto.version"))) {
    return(r_to_py(function(frame) {
      output <- eng_python_quarto_pandas_output(frame, options)
      if (is.null(output))
        return(FALSE)
      show(output)
      TRUE
    }))
  }

  df_print <- knitr::opts_knit$get("rmarkdown.df_print")
  if (is.null(df_print) || identical(df_print, "default") ||
      !getOption("rmarkdown.df_print", TRUE))
    return(NULL)

  r_to_py(function(frame) {
    # Some printers write text (tibble), others return knit_asis (kable).
    text <- capture.output(
      result <- withVisible(knitr::knit_print(py_to_r(frame), options = options))
    )
    if (length(text))
      show(paste(c(text, ""), collapse = "\n"))
    if (result$visible && !is.null(result$value))
      show(result$value)
    TRUE
  })
}

eng_python_quarto_table_processing_disabled <- function(options) {
  key <- "html-table-processing"
  if (identical(options[[key]], "none"))
    return(TRUE)

  # Quarto 1.8+ exposes the resolved format settings separately from cell options.
  info <- Sys.getenv("QUARTO_EXECUTE_INFO")
  file.exists(info) &&
    identical(jsonlite::read_json(info)$format$render[[key]], "none")
}

eng_python_quarto_pandas_output <- function(frame, options) {
  html_output <- knitr::is_html_output()
  notebook_repr <- import("rpytools.knitr")$notebook_repr
  repr <- if (!html_output && eng_python_quarto_table_processing_disabled(options))
    notebook_repr(frame, "markdown")
  else
    notebook_repr(frame, "markdown", "html")
  if (is.null(repr))
    return(NULL)

  kind <- repr[[1L]]
  data <- repr[[2L]]
  if (kind != "html" || html_output)
    return(eng_python_notebook_output(kind, data))

  # Prefer text if the HTML contains a Quarto opt-out. Comments can be
  # outside the table and quoted attributes can contain '<' or '>'.
  if (grepl("<!--\\| +quarto-html-table-processing *: +none *-->", data) ||
      grepl("\\s(?:data-)?quarto-disable-processing\\s*=\\s*['\"]?true\\b",
            data, ignore.case = TRUE, perl = TRUE))
    return(NULL)

  # Quarto extracts lowercase table tags and drops other raw HTML.
  # Keep pandas' optional dimensions in a separate Markdown paragraph.
  pattern <- paste0("(?s)(<table\\b.*</table>)",
                    "(?:\\s*<p>(\\d+ rows \u00d7 \\d+ columns)</p>)?")
  parts <- regmatches(data, regexec(pattern, data, perl = TRUE))[[1L]]
  if (!length(parts))
    return(NULL)

  table <- knitr::raw_html(parts[[2L]])
  if (!nzchar(parts[[3L]]))
    return(table)
  knitr::asis_output(paste0(table, "\n", parts[[3L]], "\n\n"))
}

eng_python_knit_include_graphics <-
  function(options, suffix = NULL, write_figure = function(path) NULL) {

  # ensure that both the figure file saving code, as well as
  # knitr::include_graphics(), are run with the correct working directory.

  # we need to work in either base.dir or output.dir, depending
  # on which of the two has been requested by the user. (note
  # that output.dir should always be set)
  dir <-
    knitr::opts_knit$get("base.dir") %||%
    knitr::opts_knit$get("output.dir")

  # move to the requested directory
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  owd <- setwd(dir)
  on.exit(setwd(owd), add = TRUE)

  # knitr maps R graphics devices such as 'ragg_png' to file extensions. Other
  # values, such as 'webp', can still be formats that the Python writer knows.
  exts <- yoink("knitr", "auto_exts")[options$dev]
  exts <- ifelse(is.na(exts), options$dev, exts)

  # construct plot path
  if (identical(options$engine, "R") || is.null(.engine_context$plot_number)) {
    # A show() from R shares file numbers with R plots, even when
    # the R chunk is nested inside a Python chunk.
    number <- yoink("knitr", "plot_counter")()
  } else {
    number <- .engine_context$plot_number + 1L
    .engine_context$plot_number <- number
  }
  # Before knitr 1.49, fig_path() accepts only one suffix at a time.
  paths <- vapply(suffix %||% exts, knitr::fig_path, character(1),
                  options = options, number = number, USE.NAMES = FALSE)
  first_path <- paths[1]

  fig_process <- if (is.function(options$fig.process))
    yoink("knitr", "fig_process")
  if (!is.null(fig_process))
    options$fig.cur <- number

  for (i in seq_along(paths)) {
    path <- paths[[i]]
    # ensure parent path exists
    dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)

    # write figures
    write_figure(path)

    if (!is.null(fig_process)) {
      paths[i] <- if (length(formals(fig_process)) >= 3L) {
        fig_process(options$fig.process, path, options)
      } else {
        fig_process(options$fig.process, path)
      }
    }
  }

  # include the first requested path
  if (!identical(paths[1], first_path)) {
    args <- list(paths[1])
    ig_formals <- names(formals(knitr::include_graphics))
    if ("rel_path" %in% ig_formals)
      args$rel_path <- FALSE
    if ("error" %in% ig_formals)
      args$error <- FALSE
    if ("copy" %in% ig_formals)
      args$copy <- FALSE
    do.call(knitr::include_graphics, args)
  } else {
    knitr::include_graphics(paths[1])
  }

}

eng_python_matplotlib_show <- function(plt, options) {

  on.exit(plt$close())

  # save figure file, return knitr::include_graphics() wrapped figure path
  eng_python_knit_include_graphics(
    options, write_figure = function(path) {
      # save the current figure to all requested devices
      plt$savefig(path, dpi = options$dpi)
    }
  )

}

eng_python_initialize_hooks <- function(options) {

  # set up hooks for matplotlib modules
  matplotlib_modules <- c(
    "matplotlib.artist",
    "matplotlib.pyplot",
    "matplotlib.pylab"
  )

  for (module in matplotlib_modules) {
    py_register_load_hook(module, function(...) {
      eng_python_initialize_matplotlib(options)
    })
  }

  # set up hooks for plotly modules
  plotly_modules <- c(
    "plotly.io",
    "plotlyjs"
  )

  for (module in plotly_modules) {
    py_register_load_hook(module, function(...) {
      eng_python_initialize_plotly(options)
    })
  }

}

eng_python_matplotlib_backend <- function() {

  # allow override, just in case
  envvars <- c("RETICULATE_MPLBACKEND", "MPLBACKEND")
  for (envvar in envvars) {
    override <- Sys.getenv(envvar, unset = NA)
    if (!is.na(override))
      return(override)
  }

  # if we're currently running testthat tests, force an 'agg' backend
  testthat <- Sys.getenv("TESTTHAT", unset = NA)
  if (identical(testthat, "true"))
    return("agg")

  # in RStudio Desktop, enforce a non-Qt matplotlib backend
  #
  # this is mainly important for older releases of RStudio which were built
  # using Qt, since some conda installations might also bundle + use their own
  # versions of Qt, and those Qt installations could be incompatible.
  #
  # newer versions of RStudio set the matplotlib backend to 'agg' more
  # explicitly, so this branch could likely be removed in a future reticulate release
  if (is_rstudio_desktop())
    return("agg")

  # prefer using the agg backend in non-interactive environments
  # (matplotlib might prefer using the tkAgg backend, but we've seen
  # issues when trying to use in some environments, e.g. Windows)
  #
  # https://github.com/rstudio/rstudio/issues/13840
  if (!interactive())
    return("agg")

  # otherwise, use whatever backend was already configured
  ""
}

eng_python_set_show <- function(module, show) {
  # Give the hook its importable name so a cached "from ... import show"
  # resolves to the current session's hook without pickling the R callback.
  show <- r_to_py(show)
  show$`__module__` <- module$`__name__`
  show$`__name__` <- "show"
  show$`__qualname__` <- "show"
  module$show <- show
}

eng_python_initialize_matplotlib <- function(options) {

  # early exit if we already initialized
  # (this onload hook is registered for multiple matplotlib submodules)
  if (identical(.globals$matplotlib_initialized, TRUE))
    return(TRUE)

  backend <- eng_python_matplotlib_backend()
  if (nzchar(backend)) {

    matplotlib <- import("matplotlib", convert = TRUE)

    # check to see if a backend has already been initialized. if so, we
    # need to switch backends; otherwise, we can simply request to use a
    # specific one when the backend is initialized later
    sys <- import("sys", convert = FALSE)
    if ("matplotlib.backends" %in% names(sys$modules)) {
      matplotlib$pyplot$switch_backend(backend)
    } else {
      version <- numeric_version(matplotlib$`__version__`)
      if (version < "3.3.0")
        matplotlib$use(backend, warn = FALSE, force = TRUE)
      else
        matplotlib$use(backend, force = TRUE)
    }
  }

  # double-check that we can load 'pyplot' (this can fail if matplotlib
  # is installed but is initialized to a backend missing some required components)
  if (!py_module_available("matplotlib.pyplot"))
    return()

  plt <- import("matplotlib.pyplot", convert = FALSE)

  # set up figure dimensions
  plt$rc("figure", figsize = tuple(options$fig.width, options$fig.height))

  # override show implementation
  eng_python_set_show(plt, function(...) {

    # get current chunk options
    options <- knitr::opts_current$get()

    # call hook to generate plot
    hook <- getOption("reticulate.engine.matplotlib.show", eng_python_matplotlib_show)
    graphic <- hook(plt, options)

    # Plots shown implicitly at chunk end are queued after the source.
    show <- .engine_context$show %||% .engine_context$pending_plots$push
    show(graphic)

    # return None to ensure no printing of output here (just inclusion of
    # plot as a side effect)
    py_none()

  })

  .globals$matplotlib_initialized <- TRUE

}

eng_python_initialize_plotly <- function(options) {

  # mark initialization done
  if (identical(.globals$plotly_initialized, TRUE))
    return(TRUE)

  .globals$plotly_initialized <- TRUE

  # override the figure 'show' method to just return the plot object itself
  # the auto-printer will then handle rendering the image as appropriate
  io <- import("plotly.io", convert = FALSE)
  eng_python_set_show(io, function(self, ...) self)

  renderers <- io$renderers
  if (!py_bool(renderers$default))
    renderers$default <- "plotly_mimetype+notebook"

}

eng_python_wrap <- function(outputs, options) {
  if (package_version(getNamespaceVersion("knitr")) < "1.53")
    return(knitr::engine_output(options, out = outputs))

  # knitr 1.53's engine_output() attaches chunk options even when sew()
  # drops every result. Give empty output a type before adding the attribute.
  output <- unlist(knitr::sew(outputs, options)) %||% character()
  structure(output, chunk_opts = options)
}

eng_python_validate_options <- function(options) {

  # warn about unsupported numeric options and convert to TRUE
  no_numeric <- c("eval", "echo", "warning")
  for (option in no_numeric) {
    if (is.numeric(options[[option]])) {
      fmt <- "numeric '%s' chunk option not supported by reticulate engine"
      msg <- sprintf(fmt, option)
      warning(msg, call. = FALSE)
      options[[option]] <- TRUE
    }
  }

  options
}

eng_python_is_seaborn_output <- function(value) {
  inherits(value, "seaborn.axisgrid.Grid")
}

eng_python_is_plotly_plot <- function(value) {
  inherits(value, "plotly.basedatatypes.BaseFigure")
}

eng_python_is_altair_chart <- function(value) {

  # support different API versions, assuming that the class name
  # otherwise remains compatible
  classes <- class(value)
  pattern <- "^altair\\.vegalite\\.v[[:digit:]]+\\.api\\.(HConcat|VConcat|Concat|Layer|Repeat|Facet)?Chart$"
  any(grepl(pattern, classes))

}

eng_python_altair_chart_id <- function(options, ids) {

  label <- options$label
  components <- c(label, "altair-viz")
  if (exists(label, envir = ids)) {
    id <- get(label, envir = ids)
    components <- c(components, id + 1)
    assign(label, id + 1, envir = ids)
  } else {
    assign(label, 1L, envir = ids)
  }

  paste(components, collapse = "-")

}

eng_python_notebook_output <- function(kind, data) {
  if (kind == "html")
    return(knitr::raw_html(data))

  # Keep Markdown blocks separate when knitr concatenates as-is output.
  knitr::asis_output(paste0("\n\n", data, "\n\n"))
}

eng_python_autoprint_repr <- function(value, kind) {
  repr <- import("rpytools.knitr")$notebook_repr(value, kind)
  if (is.null(repr))
    return(FALSE)

  output <- eng_python_notebook_output(kind, repr[[2L]])
  .engine_context$pending_plots$push(output)
  TRUE
}

eng_python_autoprint <- function(captured, options) {

  # bail if no new value was produced by interpreter
  value <- py_last_value()
  if (py_is_none(value))
    return(captured)

  # ignore placeholder outputs
  if (inherits(value, "python.builtin.str")) {
    contents <- py_to_r(value)
    if (identical(contents, "__reticulate_placeholder__"))
      return(captured)
  }

  if (isTRUE(.globals$matplotlib_initialized) &&
      import("rpytools.output")$is_matplotlib_output(value)) {
    # Matplotlib reprs are suppressed by the display hook. Keep explicit prints.
    return(captured)

  } else if (eng_python_is_seaborn_output(value)) {

    # get figure path
    included_path <- eng_python_knit_include_graphics(
      options, write_figure = function(path) {
      value$savefig(path)
  })

    .engine_context$pending_plots$push(included_path)
    return("")

  } else if (inherits(value, c("pandas.core.frame.DataFrame", "pandas.DataFrame"))) {

    return(captured)

  }

  # Inline charts follow knitr's figure settings even when text is hidden.
  isHtml <- knitr::is_html_output()
  is_plotly <- eng_python_is_plotly_plot(value)
  is_altair <- eng_python_is_altair_chart(value)
  inline_chart <- isHtml && (is_plotly || is_altair)
  display <- if (inline_chart) options$fig.show else options$results
  hidden <- !isTRUE(options$include) || identical(display, "hide")

  # Other formats may still need plot files for excluded chunks.
  if (isHtml && hidden)
    return("")

  if (isHtml && py_has_method(value, "_repr_html_")) {

    py_capture_output(printed <- eng_python_autoprint_repr(value, "html"))
    if (printed)
      return("")

  }

  if (is_plotly && py_module_available("psutil") && py_module_available("kaleido")) {

    included_path <- eng_python_knit_include_graphics(
      options, write_figure = function(path) {
        value$write_image(
          file   = path,
          width  = options$out.width.px,
          height = options$out.height.px
        )
      }
    )
    .engine_context$pending_plots$push(included_path)
    return("")

  } else if (is_altair) {

    # set width and height if it's not already set
    # This only applies to Chart objects, compound charts like HConcatChart
    # don't have a 'width' or 'height' property attribute.
    # TODO: add support for propagating width/height options from knitr to
    # altair compound charts
    width <- py_get_attr(value, "width", TRUE)
    if (!is.null(options$altair.fig.width)) {
      value <- value$properties(width = options$altair.fig.width)
    }
    height <- py_get_attr(value, "height", TRUE)
    if (!is.null(options$altair.fig.height)) {
      value <- value$properties(height = options$altair.fig.height)
    }

    # set a unique id (used for div container for figure)
    id <- eng_python_altair_chart_id(options, .engine_context$altair_ids)

    # convert to HTML or PNG as appropriate
    if (isHtml) {
      data <- as_r_value(value$to_html(output_div = id))
      .engine_context$pending_plots$push(knitr::raw_html(data))
    } else {

      included_path <- eng_python_knit_include_graphics(
        options, write_figure = function(path) {
          value$save(path)
        }
      )
      .engine_context$pending_plots$push(included_path)
    }

    return("")

  } else if (hidden) {

    return(captured)

  } else if (py_has_method(value, "_repr_markdown_")) {

    if (eng_python_autoprint_repr(value, "markdown"))
      return("")

    # If Markdown was declined, don't replace text with unsupported HTML.
    # Leave the existing handling of to_html()-only objects below intact.
    if (!isHtml)
      return(captured)

  }

  if (py_has_method(value, "to_html")) {

    to_html <- value$to_html
    if (!import("rpytools.knitr")$can_call_without_args(to_html))
      return(captured)

    data <- as_r_value(to_html())
    .engine_context$pending_plots$push(knitr::raw_html(data))
    return("")

  } else {

    # nothing special to do
    return(captured)

  }

}
