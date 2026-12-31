context("knitr")

test_that("Altair concatenations have unique containers within and across chunks", {

  skip_on_cran()
  skip_if_not_installed("rmarkdown")
  skip_if_not(py_module_available("altair"))

  dir <- withr::local_tempdir()
  input <- file.path(dir, "altair-concat.Rmd")
  file.copy(test_path("resources", "altair-concat.Rmd"), input)
  output <- rmarkdown::render(input, quiet = TRUE)

  html <- paste(readLines(output), collapse = "\n")
  pattern <- '<div id="[^"]+-altair-viz(-[0-9]+)?"></div>'
  containers <- regmatches(html, gregexpr(pattern, html))[[1L]]
  expect_length(containers, 3L)
  expect_length(unique(containers), 3L)
  expect_no_match(html, "hidden chart text")

})

test_that("Python loops interleave printed text and explicit Matplotlib plots", {
  skip_on_cran()
  skip_if_not_installed("knitr")
  skip_if_not(py_module_available("matplotlib"))
  dir <- withr::local_tempdir()
  withr::local_dir(dir)

  for (results in c("markup", "hold")) {
    out <- knitr::knit(text = c(
      sprintf("```{python, echo=FALSE, results='%s'}", results),
      "import matplotlib.pyplot as plt",
      "for i in [1, 2]:",
      "    print('before', i)",
      "    plt.plot([0, i])",
      "    plt.show()",
      "    print('after', i)",
      "```"
    ), quiet = TRUE)

    markers <- gregexpr("before [12]|after [12]|\\.png|Line2D", out)
    expect_identical(regmatches(out, markers)[[1L]],
                     c("before 1", ".png", "after 1", "before 2", ".png", "after 2"))
  }
})

test_that("Python chunks can hold figures independently of text output", {
  skip_on_cran()
  skip_if_not_installed("knitr")
  skip_if_not(py_module_available("matplotlib"))
  withr::local_dir(withr::local_tempdir())

  code <- c("import matplotlib.pyplot as plt", "print('before')",
            "plt.plot([0, 1])", "plt.show()", "print('after')",
            "plt.plot([1, 0])", "# end")
  knit <- function(results) knitr::knit(text = c(
    "```{r, include=FALSE}",
    "knitr::knit_hooks$set(plot = function(x, options)",
    "  sprintf('%s %d/%d', options$fig.cap, options$fig.cur, options$fig.num))",
    "```",
    sprintf("```{python, results='%s', fig.show='hold', fig.cap='Plot'}", results),
    code, "```"
  ), quiet = TRUE)

  out <- knit("hide")
  expect_match(out, paste(code, collapse = "\n"), fixed = TRUE)
  expect_no_match(out, "## before|## after")
  expect_match(out, "# end.*Plot 1/2.*Plot 2/2")

  for (results in c("markup", "hold")) {
    out <- knit(results)
    markers <- gregexpr("## before|## after|Plot [0-9]+/[0-9]+", out)
    expect_identical(regmatches(out, markers)[[1L]],
                     c("## before", "## after", "Plot 1/2", "Plot 2/2"))
  }
})

test_that("Python and R chunks number their figures independently", {
  skip_on_cran()
  skip_if_not_installed("knitr")
  skip_if_not(py_module_available("matplotlib"))
  withr::local_dir(withr::local_tempdir())

  out <- knitr::knit(text = c(
    "```{python, echo=FALSE}",
    "import matplotlib.pyplot as plt",
    "plt.plot([0, 1])",
    "```",
    "```{r, echo=FALSE, fig.cap=c('first', 'second')}",
    "plot(1)",
    "plot(2)",
    "```",
    "```{r from-r, echo=FALSE}",
    "reticulate::py_run_string('plt.plot([1, 2]); plt.show()')",
    "nested <- knitr::knit(text = c('```{python nested}',",
    "  'plt.plot([0, 1])', '```'), quiet = TRUE)",
    "reticulate::py_run_string('plt.plot([2, 1]); plt.show()')",
    "```"
  ), quiet = TRUE)

  expect_match(out, "first.*second")
  expect_identical(list.files("figure", "^from-r-"),
                   c("from-r-1.png", "from-r-2.png"))
})

test_that("Nested Python captures and chunks keep their own output", {
  skip_on_cran()
  skip_if_not_installed("knitr")
  skip_if_not(py_module_available("matplotlib"))
  dir <- withr::local_tempdir()
  withr::local_dir(dir)

  nested_show <- function() {
    py_capture_output(py_run_string("print('private'); plt.show()"))
  }
  nested_knit <- function() {
    knitr::knit(text = c(
      "```{python hidden, include=FALSE}",
      "lines = plt.plot([0, 1])",
      "```",
      "```{python visible, echo=FALSE, fig.show='hold'}",
      "plt.plot([1, 2])",
      "```"
    ), quiet = TRUE)
  }
  out <- knitr::knit(text = c(
    "```{python outer, echo=FALSE}",
    "import matplotlib.pyplot as plt",
    "plt.plot([0, 1])",
    "print('public'); nested_text = r.nested_show()",
    "nested_output = r.nested_knit()",
    "plt.plot([1, 0])",
    "```"
  ), quiet = TRUE, envir = environment())

  expect_identical(py$nested_text, "private\n")
  expect_match(py$nested_output, "visible-[0-9]+\\.png")
  expect_no_match(py$nested_output, "hidden|Line2D")
  markers <- gregexpr("public|private|[[:alnum:]-]+\\.png", out)
  expect_identical(regmatches(out, markers)[[1L]],
                   c("public", "outer-1.png", "outer-2.png"))
})

test_that("Python plots use the file extension of the knitr device", {
  skip_if_no_python()
  skip_if_not_installed("knitr", "1.29") # for ragg_png
  withr::local_dir(withr::local_tempdir())

  # knitr reads the size of PNG files, so create a real one.
  skip_if_not(capabilities("png"))
  withr::with_png("logo.png", graphics::plot.new())
  chunk <- function(options) c(
    sprintf("```{python, %s}", options),
    "import shutil",
    "type('Grid', (), {",
    "  '__module__': 'seaborn.axisgrid',",
    "  'savefig': lambda self, path: shutil.copy('logo.png', path)",
    "})()",
    "```"
  )
  knitr::knit(quiet = TRUE, text = c(
    chunk("a, dev='ragg_png'"),
    chunk("b, dev='cairo_pdf'"),
    chunk("c, dev='svglite'"),
    chunk("d, dev='webp'")
  ))
  files <- sub("-[0-9]+[.]", ".", list.files("figure"))
  expect_setequal(files, c("a.png", "b.pdf", "c.svg", "d.webp"))
})

test_that("An R Markdown document can be rendered using reticulate", {

  skip_on_cran()
  skip_on_os("windows")
  skip_if_not_installed("rmarkdown")
  skip_if(py_version() < "3") # plotly _repr_html_ test fails in py2


  modules <- c("numpy", "matplotlib", "pandas", "plotly",
               "tabulate", "IPython")
  for (module in modules) {
    if (!py_module_available(module)) {
      fmt <- "module '%s' not available; skipping"
      skip(sprintf(fmt, module))
    }
  }

  owd <- setwd(test_path("resources"))
  status <- rmarkdown::render("eng-reticulate-example.Rmd", quiet = TRUE)
  setwd(owd)

  expect_true(file.exists(status), "example.Rmd rendered successfully")
})




test_that("Figures saved in correct place with custom root.dir", {

  skip_on_cran()
  skip_if_not_installed("rmarkdown")
  skip_if(py_version() < "3.8") # end_lineno attr added in 3.8

  rmd_filepath <- normalizePath(file.path(test_path("resources"),
                                          "test-custom-root-dir.Rmd"))

  dir.create(dir <- tempfile("reticulate-knitr-test-dir"))
  owd <- setwd(dir)

  file.copy(rmd_filepath, ".")
  output <- knitr::knit("test-custom-root-dir.Rmd", quiet = TRUE)

  expect_true(file.exists(output), "test-custom-root-dir.Rmd rendered successfully")

  setwd(owd)

})


test_that("In Rmd chunks, comments and output attach to code correctly", {

  skip_on_cran()
  skip_if_not_installed("rmarkdown")
  skip_if(py_version() < "3.8") # end_lineno attr added in 3.8

  local_edition(3) # needed for expect_snapshot_file()
  # TODO: update the full testsuite to testthat edition 3

  owd <- setwd(test_path("resources"))
  rmarkdown::render("test-chunking.Rmd", quiet = TRUE)

  expect_snapshot_file("test-chunking.md")
  setwd(owd)

})


test_that("Python notebook representations can decline a format or supply metadata", {
  skip_if_not_installed("knitr")
  skip_if_not_installed("rmarkdown")

  out <- knitr::knit(text = c(
    "```{r, include=FALSE}",
    "knitr::opts_knit$set(rmarkdown.pandoc.to = 'html')",
    "```",
    "```{python, echo=FALSE, results='asis'}",
    "class Note:",
    "    def __init__(self, html=None, markdown=None):",
    "        self.html, self.markdown = html, markdown",
    "    def _repr_html_(self): return self.html",
    "    def _repr_markdown_(self): return self.markdown",
    "    def __repr__(self): return 'plain text'",
    "Note(('<b>HTML</b>', {'metadata': 1}), 'unused')",
    "Note(markdown=('## One', {'metadata': 2}))",
    "Note(markdown='## Two')",
    "Note()",
    "```"
  ), quiet = TRUE)

  expect_match(out, "<b>HTML</b>", fixed = TRUE)
  expect_match(out, "## One\n\n+## Two")
  expect_match(out, "plain text", fixed = TRUE)
  expect_no_match(out, "metadata|unused")
})

test_that("Hidden Python results run the code without formatting the value", {
  skip_if_not_installed("knitr")

  for (target in c("html", "latex")) {
    out <- knitr::knit(text = c(
      "```{r, include=FALSE}",
      sprintf("knitr::opts_knit$set(rmarkdown.pandoc.to = '%s')", target),
      "```",
      "```{python, include=FALSE}",
      "calls = []",
      "class Report:",
      "    def __init__(self, name): calls.append(name)",
      "    def _repr_html_(self): calls.append('html')",
      "    def _repr_markdown_(self): calls.append('markdown')",
      "    def to_html(self): calls.append('export')",
      "Report('first')",
      "```",
      "```{python, echo=FALSE, results='hide'}",
      "Report('second')",
      "```",
      "```{python, echo=FALSE, results='asis'}",
      "print(' '.join(calls))",
      "```"
    ), quiet = TRUE)

    expect_identical(trimws(out), "first second")
  }
})

test_that("Python HTML export skips methods that require arguments", {
  skip_if_not_installed("knitr")
  skip_if_not_installed("rmarkdown")

  out <- knitr::knit(text = c(
    "```{r, include=FALSE}",
    "knitr::opts_knit$set(rmarkdown.pandoc.to = 'html')",
    "```",
    "```{python, echo=FALSE, results='asis'}",
    "class FileReport:",
    "    def _repr_html_(self): return None",
    "    def to_html(self, path): pass",
    "    def __repr__(self): return 'plain report'",
    "from os import PathLike",
    "class InlineReport(FileReport):",
    "    def to_html(self, path: PathLike = None): return '<b>inline report</b>'",
    # Python 3.14 defers evaluating annotations until they are requested.
    "del PathLike",
    "FileReport()",
    "InlineReport()",
    "```"
  ), quiet = TRUE)

  expect_match(out, "plain report", fixed = TRUE)
  expect_match(out, "<b>inline report</b>", fixed = TRUE)
})

test_that("Declining Markdown in LaTeX output preserves the Python text", {
  skip_if_not_installed("knitr")

  out <- knitr::knit(text = c(
    "```{r, include=FALSE}",
    "knitr::opts_knit$set(rmarkdown.pandoc.to = 'latex')",
    "```",
    "```{python, echo=FALSE, results='asis'}",
    "class PlainNote:",
    "    def _repr_markdown_(self): return None",
    "    def to_html(self): return '<p>HTML</p>'",
    "    def __repr__(self): return 'plain text'",
    "PlainNote()",
    "```"
  ), quiet = TRUE)

  expect_identical(trimws(out), "plain text")
})

test_that("Python chunks with no visible output knit silently", {
  skip_if_not_installed("knitr")

  out <- knitr::knit(text = c(
    "```{python, echo=FALSE}",
    "x = 1",
    "```",
    "```{python, echo=FALSE, results='hide'}",
    "print(x)",
    "```"
  ), quiet = TRUE)
  expect_identical(trimws(out), "")
})

test_that("knitr 'warning=FALSE' option", {

  skip_on_cran()
  skip_if_not_installed("rmarkdown")

  local_edition(3) # needed for expect_snapshot_file()

  owd <- setwd(test_path("resources"))
  rmarkdown::render("knitr-warn.Rmd", quiet = TRUE)
  setwd(owd)

  rendered <- test_path("resources", "knitr-warn.md")
  res <- paste0(readLines(rendered), collapse = "\n")

  expect_snapshot_file(rendered)
  expect_no_match(res, "UserWarning", fixed = TRUE)

})

test_that("Output streams are remapped when kniting", {

  skip_on_cran()
  skip_if_not_installed("rmarkdown")
  local_edition(3)

  owd <- setwd(test_path("resources"))
  rmarkdown::render("knitr-print.Rmd", quiet = TRUE)
  setwd(owd)

  rendered <- test_path("resources", "knitr-print.md")
  expect_snapshot_file(rendered)

  # if remapping is set by default we have no way to check that the options
  # is correctly reset
  skip_if(!is.na(Sys.getenv("RETICULATE_REMAP_OUTPUT_STREAMS", unset = NA)))

  bt <- reticulate::import_builtins()
  x <- py_capture_output(out <- capture.output({
    bt$print("hello world")
  }))
  expect_length(out, 0)

  # make sure it works from a background session
  callr::r(function(path) {
    setwd(path)
    rmarkdown::render(
      "knitr-print.Rmd",
      output_file = "knitr-print2.md",
      quiet = TRUE
    )
  }, args = list(path = test_path("resources")))

  expect_snapshot_file(test_path("resources", "knitr-print2.md"))
})

test_that("pandas data frames respect R Markdown's df_print", {

  skip_if_no_pandas()
  skip_if_not_installed("rmarkdown")

  withr::local_dir(withr::local_tempdir())
  writeLines(c(
    "```{python, echo=FALSE}",
    "import pandas as pd",
    "cities = pd.DataFrame({'city': ['hidden']})",
    "print('before'); pd.DataFrame({'city': ['Lima']}); print('after')",
    "```",
    "",
    "```{python, results='hide'}",
    "cities",
    "```"
  ), "pandas.Rmd")

  render <- function(df_print) {
    output <- rmarkdown::render(
      "pandas.Rmd", output_format = rmarkdown::html_document(df_print = df_print),
      run_pandoc = FALSE, quiet = TRUE
    )
    paste(readLines(output), collapse = "\n")
  }

  plain <- render("default")
  expect_match(plain, "## 0 +Lima")
  kable <- render("kable")
  expect_match(kable, "## before.*[|]Lima *[|].*## after")
  expect_match(kable, "cities")
  expect_no_match(kable, "hidden")
  paged <- render("paged")
  expect_match(paged, "data-pagedtable-source")
  expect_match(paged, "Lima")

  printer <- function(x) cat("City:", x$city)
  expect_match(render(printer), "## City: Lima")
  expect_identical(withr::with_options(
    list(reticulate.engine.render_df = FALSE), render(printer)
  ), plain)

  writeLines(c(
    "```{python, echo=FALSE, results='hold'}",
    "print('before'); r.mtcars; print('after')",
    "```"
  ), "pandas.Rmd")
  expect_match(render(function(x) invisible(NULL)), "## before\n## after")
})

test_that("only Quarto uses pandas notebook representations by default", {
  skip_if_no_pandas()
  skip_if_not_installed("rmarkdown")

  chunk <- glue::trim("
    ```{python, echo=FALSE}
    import pandas as pd

    with pd.option_context('display.max_rows', 2):
        pd.DataFrame({'city': ['Lima', 'Oslo', 'Tokyo'], 'n': [3, 5, 8]})

    with pd.option_context('display.max_rows', 2, 'display.large_repr', 'info'):
        pd.DataFrame({'count': range(3)})

    with pd.option_context('display.notebook_repr_html', False):
        print('before', end=': '); pd.DataFrame({'city': ['Perth']})

    class Cities(pd.DataFrame):
        def _repr_markdown_(self):
            if self.empty:
                return '| city |\\n|:-----|\\n| empty |', {'isolated': True}

        def _repr_html_(self):
            print('Rendering HTML')
            return super()._repr_html_()

    Cities({'city': ['Berlin']})

    class Custom(pd.DataFrame):
        def _repr_html_(self): return self.html

    def custom(city, start, end='</table>'):
        df = Custom({'city': [city]})
        df.html = f'{start}<tr><td>{city}</td></tr>{end}'
        return df

    custom('Rome', '<table title=\"n > 2\" data-quarto-disable-processing=\"true\" aria-label=\"n < 5\">')
    custom('Dublin', '<table quarto-disable-processing=\"true\">')
    custom('Paris', '<!--| quarto-html-table-processing: none --><table>')
    custom('Kyoto', '<TABLE>', '</TABLE>')
    ```

    ```{python, echo=FALSE, results='asis'}
    Cities(); Cities()
    ```
    ")

  expect_match(knitr::knit(text = chunk, quiet = TRUE), "## 0 +Lima")

  render <- function(to, code = chunk) {
    knitr::knit(text = c(
      "```{r, include=FALSE}",
      sprintf("knitr::opts_knit$set(quarto.version = '1.0', rmarkdown.pandoc.to = '%s')", to),
      "```", code
    ), quiet = TRUE)
  }
  for (to in c("html", "latex", "docx")) {
    out <- render(to)
    expect_match(out, "<td>Lima</td>")
    expect_no_match(out, "Oslo")
    expect_match(out, "## before: +city\n## 0 +Perth")
    expect_match(out, "[|] empty [|]\n\n+[|] city [|]")
    expect_no_match(out, "isolated")
    expect_match(out, "<td>Berlin</td>")
    pattern <- if (to == "html") "<td>%s</td>" else "## 0 +%s"
    for (city in c("Rome", "Dublin", "Paris", "Kyoto"))
      expect_match(out, sprintf(pattern, city))
    if (to == "html") {
      expect_match(out, "<pre>.*RangeIndex: 3 entries")
    } else {
      expect_match(out, "## RangeIndex: 3 entries")
      expect_match(out, "\n3 rows \u00d7 2 columns\n")
    }
  }

  disabled <- sub("\n", "\n#| html-table-processing: none\n", chunk)
  out <- render("docx", disabled)
  expect_match(out, "## 0 +Lima")
  expect_no_match(out, "Rendering HTML")

  info <- withr::local_tempfile(
    lines = '{"format":{"render":{"html-table-processing":"none"}}}'
  )
  withr::local_envvar(QUARTO_EXECUTE_INFO = info)
  out <- render("latex")
  expect_match(out, "## 0 +Lima")
  expect_no_match(out, "Rendering HTML")
  expect_match(out, "[|] empty [|]")
  expect_match(render("html"), "<td>Lima</td>")
})

knit_grid <- function(options, n = 1L) {
  # knitr reads the size of PNG files, so write a real one.
  withr::with_png("logo.png", graphics::plot.new())
  knitr::knit(text = c(
    sprintf("```{python %s}", options),
    "import shutil",
    "Grid = type('Grid', (), {'__module__': 'seaborn.axisgrid',",
    "    'savefig': lambda self, path: shutil.copy('logo.png', path)})",
    rep("Grid()", n), "```"
  ), quiet = TRUE, envir = parent.frame())
}

test_that("Python chunks respect the fig.process knitr option", {
  skip_if_no_python()
  skip_if_not_installed("knitr")
  skip_if_not(capabilities("png"))
  withr::local_dir(withr::local_tempdir())

  process_one <- function(path) {
    dst <- sub("\\.png$", "-processed.png", path)
    file.rename(path, dst)
    dst
  }
  out_one <- knit_grid("single, echo=FALSE, fig.process=process_one")
  expect_match(out_one, "figure/single-1-processed\\.png")
  expect_true(file.exists("figure/single-1-processed.png"))

  process_bad <- function(path) 123
  expect_error(
    knit_grid("bad-ret, echo=FALSE, error=FALSE, fig.process=process_bad"),
    "'fig.process' must be a function that returns a character string",
    fixed = TRUE
  )
})

test_that("fig.process gets chunk options for each Python figure and device", {
  skip_if_no_python()
  skip_if_not_installed("knitr", "1.25") # earlier versions only pass the path
  skip_if_not(capabilities("png"))
  withr::local_dir(withr::local_tempdir())

  calls <- list()
  process_multi <- function(path, options, fig.cur, label) {
    calls[[length(calls) + 1L]] <<- list(
      path = path, existed = file.exists(path), dev = options$dev,
      opt_fig_cur = options$fig.cur, fig.cur = fig.cur, label = label
    )
    file.path("..", path)
  }
  out <- knit_grid(
    "multi, echo=FALSE, dev=c('png', 'pdf'), fig.show='hold', fig.process=process_multi",
    n = 2L
  )
  expect_length(calls, 4L)
  expect_true(all(vapply(calls, `[[`, logical(1L), "existed")))
  expect_identical(vapply(calls, `[[`, character(1L), "path"),
                   paste0("figure/multi-", c("1.png", "1.pdf", "2.png", "2.pdf")))
  expect_identical(vapply(calls, `[[`, integer(1L), "fig.cur"), c(1L, 1L, 2L, 2L))
  expect_identical(vapply(calls, `[[`, integer(1L), "opt_fig_cur"), c(1L, 1L, 2L, 2L))
  expect_true(all(vapply(calls, function(x)
    identical(x$dev, c("png", "pdf")) && identical(x$label, "multi"), logical(1L))))
  expect_identical(
    regmatches(out, gregexpr("\\.\\./figure/multi-[0-9]+\\.[a-z]+", out))[[1L]],
    c("../figure/multi-1.png", "../figure/multi-2.png")
  )

  if (py_module_available("matplotlib")) {
    mpl_calls <- integer()
    process_mpl <- function(path, fig.cur) {
      mpl_calls <<- c(mpl_calls, fig.cur)
      file.path("..", path)
    }
    out_mpl <- knitr::knit(text = c(
      "```{python mpl, echo=FALSE, dev=c('png', 'pdf'), fig.show='hold', fig.process=process_mpl}",
      "import matplotlib.pyplot as plt",
      "plt.plot([0, 1]); plt.show(); plt.plot([1, 0])", "```"
    ), quiet = TRUE, envir = environment())
    expect_identical(mpl_calls, c(1L, 1L, 2L, 2L))
    expect_identical(
      regmatches(out_mpl, gregexpr("\\.\\./figure/mpl-[0-9]+\\.[a-z]+", out_mpl))[[1L]],
      c("../figure/mpl-1.png", "../figure/mpl-2.png")
    )
  }
})
