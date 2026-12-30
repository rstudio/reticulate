testthat::test_that("conda_binary finds Mambaforge in a user installation", {
  home <- withr::local_tempdir()
  appdata <- file.path(home, "AppData", "Local")
  withr::local_options(reticulate.conda_binary = NULL)
  withr::local_envvar(
    HOME = home, LOCALAPPDATA = appdata, PATH = home,
    RETICULATE_CONDA = NA, RETICULATE_MINICONDA_PATH = file.path(home, "managed")
  )
  if (is_windows()) {
    testthat::local_mocked_bindings(readRegistry = function(...) NULL, .package = "utils")
    binary <- file.path(appdata, "mambaforge", "condabin", "conda.bat")
  } else {
    binary <- file.path(home, "mambaforge", "bin", "conda")
  }
  dir.create(dirname(binary), recursive = TRUE)
  file.create(binary)

  expect_identical(conda_binary(), normalizePath(binary, winslash = "/"))
})
