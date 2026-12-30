testthat::test_that("py_versions_windows skips untagged Python 2 installations", {
  skip_if_not(is_windows())
  root <- withr::local_tempdir()
  entries <- lapply(c("Python26", "Python27-32", "Python313"), function(name) {
    path <- file.path(root, name)
    dir.create(path)
    file.create(file.path(path, "python.exe"))
    list(InstallPath = list("(Default)" = path))
  })
  names(entries) <- c("2.6", "2.7-32", "3.13")
  testthat::local_mocked_bindings(
    readRegistry = function(key, hive, ...) {
      if (hive == "HCU" && key == "SOFTWARE\\Python\\PythonCore")
        entries
    },
    .package = "utils"
  )

  versions <- py_versions_windows()
  expect_identical(versions$version, c("2.7", "3.13"))
  expect_identical(versions$arch, c("i386", "x64"))
})
