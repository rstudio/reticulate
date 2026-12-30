# Only a checkpoint signals readiness. Fail if the child stops reporting.
expect_checkpoint <- function(p, expected) {
  deadline <- proc.time()[["elapsed"]] + 60
  while (!length(line <- p$read_output_lines(1))) {
    if (!p$is_incomplete_output())
      stop("Child output ended before ", sQuote(expected))
    remaining <- ceiling(1000 * (deadline - proc.time()[["elapsed"]]))
    if (remaining <= 0)
      stop("Timed out waiting for ", sQuote(expected))
    callr::poll(list(p$get_output_connection()), remaining)
  }
  expect_identical(line, expected)
}

interrupt_running_loop <- function(p) {
  expect_checkpoint(p, "Initialized Python")
  expect_checkpoint(p, "Starting")
  expect_identical(p$read_output(), "")

  p$interrupt()
  p$wait(timeout = 60000)
  if (p$is_alive())
    stop("Timed out waiting for the child to handle the interrupt")
  expect_identical(p$get_exit_status(), 0L)
}

test_that("Running Python scripts can be interrupted", {

  skip_on_cran()

  p <- callr::r_bg(args = list(python = py_exe()), function(python) {
    Sys.setenv(RETICULATE_PYTHON = python)
    library(reticulate)

    tryCatch({
      py_run_string("
import time
print('Sleeping', flush=True)
time.sleep(5)
print('Sleep completed', flush=True)
")
      FALSE
    }, interrupt = function(e) TRUE)
  })
  on.exit(p$kill(), add = TRUE)

  expect_checkpoint(p, "Sleeping")

  p$interrupt()
  p$wait()

  expect_identical(p$get_exit_status(), 0L)
  expect_true(p$get_result())
  expect_identical(p$read_all_output(), "")
})


test_that("interrupts work when Python is running", {

  skip_on_cran()

  p <- callr::r_bg(args = list(python = py_exe()), function(python) {
    library(reticulate)
    use_python(python)
    get_frames <- function() {
      r_stack <- sys.calls()
      py_stack <- py_capture_output(py_run_string("from traceback import print_stack; print_stack()"))
      list(r = r_stack, py = py_stack)
    }
    frames_before <- get_frames()

    py_run_string("print('Initialized Python', flush=True)")
    tryCatch({
      py_run_string(glue::trim("
        print('Starting', flush=True)
        i = 0
        while True:
          i += 1
        "))
    }, interrupt = function(e) {
      cat("Caught interrupt; ")
    })

    # confirm that the python stack was unwound correctly
    frames_after <- get_frames()
    stopifnot(identical(frames_before, frames_after))

    cat("Finished!")
  })

  on.exit(p$kill(), add = TRUE)
  interrupt_running_loop(p)
  expect_identical(p$read_all_output(), "Caught interrupt; Finished!")

})


test_that("interrupts can be caught by Python", {
  skip_on_cran()

  p <- callr::r_bg(args = list(python = py_exe()), function(python) {

    Sys.setenv(RETICULATE_PYTHON = python)
    library(reticulate)
    get_frames <- function() {
      r_stack <- sys.calls()
      py_stack <- py_capture_output(py_run_string("from traceback import print_stack; print_stack()"))
      list(r = r_stack, py = py_stack)
    }
    frames_before <- get_frames()
    py_run_string("print('Initialized Python', flush=True)")

    py_run_string(glue::trim("
      try:
        print('Starting', flush=True)
        i = 0
        while True:
          i += 1
      except KeyboardInterrupt:
        print('Caught interrupt; ', end='')
      finally:
        print('Running finally; ', end='')

      print('Python finished; ', end = '')
      "))

    # confirm that the python stack was unwound correctly
    frames_after <- get_frames()
    stopifnot(identical(frames_before, frames_after))

    cat("R Finished!")

  })

  on.exit(p$kill(), add = TRUE)
  interrupt_running_loop(p)
  output <- p$read_all_output()
  expected <- "Caught interrupt; Running finally; Python finished; R Finished!"
  expect_identical(output, expected)

})


test_that("interrupts can be caught by Python while calling R", {
  skip_on_cran()

  p <- callr::r_bg(args = list(python = py_exe()), function(python) {
    Sys.setenv(RETICULATE_PYTHON = python)
    library(reticulate)

    get_frames <- function() {
      r_stack <- sys.calls()
      py_stack <- py_capture_output(py_run_string("from traceback import print_stack; print_stack()"))
      list(r = r_stack, py = py_stack)
    }
    frames_before <- get_frames()

    py_run_string("print('Initialized Python', flush=True)")

    py$run_forever_r_func <- function() {
      cat("Starting\n")
      i <- 0
      repeat {
        i <- i + 1
      }
    }

    py_run_string(glue::trim("
      try:
        run_forever_r_func()
      except KeyboardInterrupt as e:
        print('Caught interrupt; ', end='')
      finally:
        print('Running finally; ', end='')

      print('Python finished; ', end = '')
      "))

    # confirm that the python stack was unwound correctly
    frames_after <- get_frames()
    stopifnot(identical(frames_before, frames_after))

    cat("R Finished!")
  })

  on.exit(p$kill(), add = TRUE)
  interrupt_running_loop(p)
  expect_identical(
    p$read_all_output(),
    "Caught interrupt; Running finally; Python finished; R Finished!")

})
