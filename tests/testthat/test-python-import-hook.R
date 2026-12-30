context("imports")

test_that("The reticulate import hook handles recursive imports", {

  skip_if_no_matplotlib()

  R <- file.path(R.home("bin"), "R")
  script <- "resources/import-test.R"
  args <- c("--no-save", "--no-restore", "-s", "-f", shQuote(script))
  output <- system2(R, args, stdout = TRUE, stderr = TRUE)

  pattern <- "Loaded module '(.*)'"
  modules <- gsub(pattern, "\\1", output)
  expect_true("matplotlib.pyplot" %in% modules)

})

test_that("load hooks run once without converting other modules", {
  skip_if_no_python()

  result <- in_fresh_r({
    library(reticulate)
    module <- "reticulate_test_hook"
    calls <- 0L
    hook <- function() calls <<- calls + 1L
    py_register_load_hook(module, hook)
    initialized <- py_available()
    before <- calls

    writeLines("pass", file.path(tempdir(), paste0(module, ".py")))
    import_from_path(module, tempdir())
    # Force a second import to check that the hook was removed.
    py_del_item(import("sys", convert = FALSE)$modules, module)
    import_from_path(module, tempdir())
    after <- calls

    registerS3method("py_to_r", "python.builtin.module", function(x) {
      stop("Checking for a loaded module should not convert sys.modules")
    }, asNamespace("reticulate"))
    py_register_load_hook("reticulate_missing_module", function() {
      stop("Hook ran before import")
    })
    py_register_load_hook(module, hook)
    list(initialized = initialized, calls = c(before, after, calls))
  }, python = py_exe())

  expect_false(result$initialized)
  expect_identical(result$calls, c(0L, 1L, 2L))
})
