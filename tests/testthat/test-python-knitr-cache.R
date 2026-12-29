context("knitr-cache")

skip_if_no_python_cache <- function() {
  skip_if_not_installed("knitr", "1.39")
  skip_if_not(py_module_available("dill"))
  skip_if(package_version(import("dill")$`__version__`) < "0.3.6")
}

local_python_cache <- function() {
  old <- knitr::opts_knit$get()
  withr::defer(knitr::opts_knit$restore(old), envir = parent.frame())
  knitr::opts_knit$set(reticulate.cache = TRUE)
}

test_that("cached Python chunks restore their variables in a fresh session", {
  skip_if_no_python_cache()

  dir <- withr::local_tempdir()
  package <- file.path(dir, "input", "local_data")
  dir.create(package, recursive = TRUE)
  input <- file.path("input", "cache.Rmd")
  file.copy(test_path("resources", "eng-reticulate-cache.Rmd"), file.path(dir, input))
  writeLines("value = 9", file.path(package, "__init__.py"))
  file.create(file.path(package, "optional.py"))
  withr::local_dir(dir)

  knit <- function() in_fresh_r({
    output <- readLines(knitr::knit("input/cache.Rmd", quiet = TRUE))
    grep("^## ", output, value = TRUE)
  }, python = py_exe())

  first <- knit()
  expect_true(file.exists("input/ran"))
  expect_identical(first, c(
    "## cached output", "## from R: 14", "## result: 34.0",
    "## live bridge: True", "## excluded: True", "## r: custom"
  ))

  unlink("input/ran")
  # An import inside an uncalled function is not a cache dependency.
  unlink(file.path(package, "optional.py"))
  code <- sub("offset <- 1L", "offset <- 2L", readLines(input))
  writeLines(sub("current = 10", "current = 100", code), input)
  second <- knit()
  expect_false(file.exists("input/ran"))
  expect_identical(second, c(
    "## cached output", "## from R: 105", "## result: 125.0",
    "## live bridge: True", "## excluded: False", "## r: custom"
  ))
})

test_that("cached Matplotlib imports use the current session's show hook", {
  skip_if_no_python_cache()
  skip_if_not(py_module_available("matplotlib"))
  local_python_cache()
  withr::local_dir(withr::local_tempdir())

  knit <- function() knitr::knit(text = c(
    "```{python graph, cache=TRUE, error=FALSE, echo=FALSE}",
    "from matplotlib.pyplot import plot, show",
    "plot([1, 2, 3])",
    "show()",
    "```"
  ), quiet = TRUE)
  first <- knit()
  py_run_string("del plot, show")
  expect_identical(knit(), first)
  withr::defer(py_run_string("del plot, show"))
  expect_true(py_eval("show is __import__('matplotlib.pyplot').pyplot.show"))
})

test_that("a cached instance cannot silently use a different class", {
  skip_if_no_python_cache()
  local_python_cache()
  withr::local_dir(withr::local_tempdir())
  knit <- function() knitr::knit(text = c(
    "```{python type, cache=TRUE, cache.vars='Current', include=FALSE}",
    "class Model: pass",
    "Current = Model",
    "```",
    "```{python instance, cache=TRUE}",
    "instance = Current()",
    "```"
  ), quiet = TRUE)

  knit()
  py_run_string("del Current, instance\nclass Model: pass")
  withr::defer(py_run_string("del Current, Model"))
  expect_error(knit(), "Ambiguous Python definition")
})

test_that("objects that cannot round-trip fail when saving the cache", {
  skip_if_no_python_cache()
  local_python_cache()
  withr::local_dir(withr::local_tempdir())

  callback <- function(x) x
  withr::defer(py_run_string("del payload, writer, Point, NamedTuple"))
  knit <- function(code) knitr::knit(text = c(
    "```{python, cache=TRUE, cache.vars='payload', error=FALSE}",
    code,
    "```"
  ), quiet = TRUE, envir = environment())
  expect_error(knit("payload = r.callback"), "cache.vars", fixed = TRUE)
  if (py_version() >= "3.14")
    expect_error(knit("def payload(frame: MissingType): return len(frame)"),
                 "cache.vars", fixed = TRUE)
  expect_error(knit(c(
    "with open('out.txt', 'w') as writer:",
    "    writer.write('saved\\n')",
    "payload = [writer]"
  )), "cache.vars", fixed = TRUE)
  expect_identical(readLines("out.txt"), "saved")
  expect_error(knit(c(
    "from typing import NamedTuple",
    "class Point(NamedTuple):",
    "    x: int",
    "    def shift(self): return self.x + 1",
    "payload = Point(2)"
  )), "uncached")
})

test_that("a manual cache load cannot supply another chunk's Python variables", {
  skip_if_no_python_cache()
  local_python_cache()
  withr::local_dir(withr::local_tempdir())
  withr::defer(py_run_string("del cached_value"))

  knit <- function(label, value) knitr::knit(text = c(
    sprintf("```{python %s, cache=TRUE, cache.lazy=FALSE}", label),
    sprintf("cached_value = %d", value),
    "```"
  ), quiet = TRUE)
  knit("first", 1)
  knit("second", 2)
  py_run_string("del cached_value")
  knitr::load_cache("first", envir = new.env(), lazy = FALSE)
  knit("second", 2)
  expect_identical(py$cached_value, 2L)
})

test_that("cached empty chunks and parse errors need no variables to restore", {
  skip_if_not_installed("knitr", "1.39")
  local_python_cache()
  withr::local_dir(withr::local_tempdir())

  knit <- function() knitr::knit(text = c(
    "```{python empty, cache=TRUE}",
    "```",
    "```{python syntax, cache=TRUE, error=TRUE, echo=FALSE}",
    "print(",
    "```"
  ), quiet = TRUE)
  first <- knit()
  expect_no_warning(expect_identical(knit(), first))
})

test_that("a cached chunk saves successful assignments around displayed errors", {
  skip_if_no_python_cache()
  local_python_cache()
  withr::local_dir(withr::local_tempdir())
  knit <- function() knitr::knit(text = c(
    "```{python, cache=TRUE, error=TRUE}",
    "before_error = 5",
    "def f(a, a): pass",
    "live_input = 1 / 0",
    "after_error = 6",
    "```"
  ), quiet = TRUE)
  py_run_string("before_error = 5; live_input = 10")
  first <- knit()
  py_run_string("del before_error, after_error; live_input = 20")
  withr::defer(py_run_string("del before_error, after_error, live_input"))
  expect_identical(knit(), first)
  expect_identical(py$before_error + py$after_error, 11L)
  expect_identical(py$live_input, 20L)
})

test_that("knitr caches only Python output by default, even with cache.vars", {
  skip_if_not_installed("knitr")
  withr::local_dir(withr::local_tempdir())

  knit <- function() knitr::knit(text = c(
    "```{python output, cache=TRUE, cache.vars='items', echo=FALSE, error=FALSE}",
    "items = (x for x in range(2))",
    "print(next(items))",
    "```"
  ), quiet = TRUE)
  first <- knit()
  py_run_string("del items")
  expect_identical(knit(), first)
  expect_false(py_eval("'items' in globals()"))
})

test_that("an uncached Python child can inherit a cached parent's options", {
  skip_if_no_python_cache()
  local_python_cache()
  withr::local_dir(withr::local_tempdir())
  writeLines(c(
    "```{python child, cache=FALSE, include=FALSE}",
    "items = (x for x in range(2))",
    "```"
  ), "child.Rmd")

  knitr::knit(text = c(
    "```{r parent, cache=TRUE, error=FALSE}",
    "opts <- knitr::opts_current$get()",
    "opts$code <- NULL",
    "knitr::knit_child('child.Rmd', options = opts, quiet = TRUE)",
    "```"
  ), quiet = TRUE)
  withr::defer(py_run_string("del items"))
  expect_identical(py_eval("next(items)"), 0L)
})

test_that("only the document that opts in restores Python variables", {
  skip_if_no_python_cache()
  withr::local_dir(withr::local_tempdir())
  setup <- c(
    "```{r setup, cache=FALSE, include=FALSE}",
    "knitr::opts_knit$set(reticulate.cache = TRUE)",
    "```"
  )
  chunk <- c(
    "```{python saved, cache=TRUE, include=FALSE}",
    "saved_value = 42",
    "```"
  )
  writeLines(c(setup, chunk), "saved.Rmd")
  knitr::knit("saved.Rmd", quiet = TRUE)
  py_run_string("del saved_value")

  writeLines(chunk, "saved.Rmd")
  knitr::knit("saved.Rmd", quiet = TRUE)
  expect_false(py_eval("'saved_value' in globals()"))
  expect_false(in_fresh_r({
    knitr::knit("saved.Rmd", quiet = TRUE)
    reticulate::py_available(initialize = FALSE)
  }, python = py_exe()))
})
