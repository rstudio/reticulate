context("source")

test_that("Python scripts can be sourced from local file", {
  skip_if_no_python()
  source_python(test_path('script.py'))
  expect_equal(add(2, 4), 6)
})

test_that("Python scripts can be sourced from a URL", {
  skip_if_no_python()
  script_url <- "https://example.invalid/script.py"
  testthat::local_mocked_bindings(
    download.file = function(url, destfile, ...) {
      expect_identical(url, script_url)
      stopifnot(file.copy(test_path("script.py"), destfile))
      0L
    },
    .package = "utils"
  )
  source_python(script_url)
  expect_equal(add(2, 4), 6)
})

test_that("source_python assigns into the requested environment", {
  skip_if_no_python()
  env <- new.env(parent = emptyenv())
  source_python(test_path('script.py'), envir = env)
  expect_equal(env$add(2, 4), 6)
  expect_false("r" %in% ls(env, all.names = TRUE))
})

test_that("source_python respects the convert argument", {
  skip_if_no_python()
  source_python(test_path('script.py'), convert = FALSE)
  expect_s3_class(add(2, 4), 'python.builtin.object')
})

test_that("python functions can call each other", {
  skip_if_no_python()
  source_python(test_path('script.py'))
  expect_equal(secret(), 42)
  expect_equal(api(), 42)
})

test_that("source_python() overlays in the main module", {
  skip_if_no_python()
  source_python(test_path('script.py'))
  main <- import_main()
  expect_equal(main$value, 42)
})

test_that("source_python() exports objects when r is absent from __main__", {
  skip_if_no_python()

  result <- in_fresh_r({
    library(reticulate)
    py_run_string("del r")

    script <- tempfile(fileext = ".py")
    on.exit(unlink(script), add = TRUE)
    writeLines(
      c("import math", "_private = 1", "value = 42", "def add(x, y): return x + y"),
      script
    )

    run <- function(convert) {
      env <- new.env(parent = emptyenv())
      source_python(script, envir = env, convert = convert)
      sum_val <- if (is.function(env$add)) env$add(2, 4)
      list(
        names = sort(ls(env, all.names = TRUE)),
        value = if (convert) env$value else if (!is.null(env$value)) py_to_r(env$value),
        value_is_py = inherits(env$value, "python.builtin.object"),
        sum = if (convert) sum_val else if (!is.null(sum_val)) py_to_r(sum_val),
        sum_is_py = inherits(sum_val, "python.builtin.object")
      )
    }

    list(converted = run(TRUE), raw = run(FALSE))
  }, python = py_exe())

  expect_identical(result$converted$names, c("add", "value"))
  expect_false(result$converted$value_is_py)
  expect_equal(result$converted$value, 42)
  expect_equal(result$converted$sum, 6)

  expect_identical(result$raw$names, c("add", "value"))
  expect_true(result$raw$value_is_py)
  expect_equal(result$raw$value, 42)
  expect_true(result$raw$sum_is_py)
  expect_equal(result$raw$sum, 6)
})
