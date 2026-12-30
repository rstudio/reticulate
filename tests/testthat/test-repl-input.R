test_that("repl_python accepts a bracketed paste as one console submission", {
  skip_on_os("windows")
  readline <- numeric_version(extSoftVersion()["readline"], strict = FALSE)
  skip_if(is.na(readline) || readline < "7.0", "requires GNU readline 7 or later")

  inputrc <- withr::local_tempfile()
  writeLines("set enable-bracketed-paste on", inputrc)
  withr::local_envvar(c(INPUTRC = inputrc, TERM = "xterm",
                        RETICULATE_PYTHON = py_exe(),
                        R_LIBS = paste(.libPaths(), collapse = .Platform$path.sep)))

  # Supplying input to repl_python() bypasses the console reader.
  paste_block <- function(...) paste0("\033[200~", ..., "\033[201~")
  input <- c(
    if (pkgload::is_dev_package("reticulate"))
      sprintf("pkgload::load_all(%s, helpers = FALSE)",
              deparse(getNamespaceInfo("reticulate", "path"))),
    "reticulate::repl_python(quiet = TRUE)",
    paste_block("class Pasted:\n    value = 42\n\n"),
    paste_block("if True:\n    x = Pasted.value\n\nelse:\n    x = 0"),
    paste_block("if False:\n    x = 1\n\n# comment\n    x = 2"),
    "print('pasted value', x)",
    paste_block("    print('indented', 456)\n"),
    paste_block("y = 23\nif False:\n    # guarded actions"),
    "    y = 3", "    y = 4",
    "",
    "print('guarded', y)",
    "x = 42",
    # Put a newline at the old console buffer boundary.
    paste_block("raise KeyboardInterrupt()\n#", strrep("0", 8163L), "\nx = 0"),
    "print('after interrupt', x)",
    # Earlier R releases discard oversized reads. The next command must
    # still run independently.
    paste_block("#", strrep("z", 70000L), "\nx = 17"),
    "print('next command', x)",
    "answer = input('Answer? ')",
    paste_block("one\ntwo"),
    "print('pasted input', repr(answer))",
    "exit"
  )
  output <- system2(file.path(R.home("bin"), "R"),
                    c("--interactive", "--vanilla", "--quiet"),
                    input = input, stdout = TRUE, stderr = TRUE)
  expect_true(any(grepl("pasted value 42", output, fixed = TRUE)))
  expect_true(any(grepl("indented 456", output, fixed = TRUE)))
  expect_true(any(grepl("guarded 23", output, fixed = TRUE)))
  expect_true(any(grepl("after interrupt 42", output, fixed = TRUE)))
  expect_true(any(grepl("pasted input 'one'", output, fixed = TRUE)))
  expected <- if (getRversion() >= "4.5") 17 else 42
  expect_true(any(grepl(paste("next command", expected), output, fixed = TRUE)))
})
