testthat::test_that("py_versions_windows lists regular CPython releases registered by uv", {
  skip_if_not(is_windows())
  root <- withr::local_tempdir()
  entry <- function(key) {
    path <- file.path(root, key)
    exe <- file.path(path, "install", "python.exe")
    dir.create(dirname(exe), recursive = TRUE)
    writeLines("fixture", exe)
    list(InstallPath = list("(Default)" = path, ExecutablePath = exe),
         SysArchitecture = "64bit")
  }
  entries <- list(
    CPython3.13.5 = entry("cpython-3.13.5-windows-x86_64-none"),
    CPython3.14.1 = entry("cpython-3.14.1-windows-aarch64-none"),
    CPython3.14.1t = entry("cpython-3.14.1+freethreaded-windows-aarch64-none"),
    CPython3.12.5 = entry("cpython-3.12.5-windows-x86_64-none")
  )
  unlink(entries$CPython3.12.5$InstallPath$ExecutablePath)
  testthat::local_mocked_bindings(
    readRegistry = function(key, hive, ...) {
      if (hive == "HCU" && key == "SOFTWARE\\Python\\Astral")
        entries
    },
    .package = "utils"
  )

  versions <- py_versions_windows()
  expect_identical(versions$type, c("Astral", "Astral"))
  expect_identical(versions$version, c("3.13.5", "3.14.1"))
  expect_identical(versions$arch, c("x64", "arm64"))
})
