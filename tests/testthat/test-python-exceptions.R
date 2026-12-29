context("exceptions")

test_that("wrapping an exception releases its call attribute", {
  skip_if_no_python()
  err <- tryCatch(py_eval("1 / 0"), error = identity)
  call <- py_get_attr(err, "call")
  refcount <- import("sys")$getrefcount
  echo <- py_eval("lambda x: x")

  before <- refcount(call)
  result <- echo(err)
  expect_identical(refcount(call), before)
  expect_identical(conditionCall(result), conditionCall(err))
})

test_that("py_last_error() returns R strings", {
  skip_if_no_python()

  tryCatch(py_eval("range(3)[3]"), error = identity)

  er <- py_last_error()
  expect_identical(er$type, "IndexError")
  expect_type(er$value, "character")
  expect_type(er$traceback, "character")
  expect_type(er$message, "character")

})


test_that("restoring an error with py_last_error() keeps later errors intact", {
  skip_if_no_python()
  withr::defer(py_clear_last_error())

  # Both errors must come from calling a Python function. py_eval() does not
  # reuse the R trace of the previous error.
  fns <- py_run_string("
def raise_first():
    raise ValueError('first error')

def raise_second():
    raise KeyError('second error')
", local = TRUE)

  expect_second_error <- function() {
    e <- tryCatch(fns$raise_second(), error = identity)
    expect_s3_class(e, "python.builtin.KeyError")
    expect_match(conditionMessage(e), "second error", fixed = TRUE)
    expect_identical(py_last_error()$type, "KeyError")
  }

  tryCatch(fns$raise_first(), error = identity)
  first <- py_last_error()

  missing_trace <- first
  missing_trace$r_trace <- NULL
  null_trace <- first
  null_trace["r_trace"] <- list(NULL)

  for (last_err in list(first, missing_trace, null_trace,
                        attr(first, "exception"))) {
    py_last_error(last_err)
    expect_identical(py_last_error()$type, "ValueError")
    expect_identical(py_last_error()$value, "first error")
    expect_second_error()
  }

  py_last_error(NULL)
  expect_null(py_last_error())
  expect_second_error()
})


test_that("py_last_error() returns the R error condition object", {
    skip_if_no_python()

    signal_simple_error <- function() {
      stop("Hello signal_simple_error")
    }
    raise_py_exception <- function() {
      py_run_string("raise RuntimeError('Hello raise_py_exception')")
    }
    signal_py_exception <- function() {
      stop(import_builtins()$RuntimeError("Hello signal_py_exception"))
    }

    f1 <- py_func(signal_simple_error)
    f2 <- py_func(function() f1())
    f3 <- py_func(function() f2())
    f4 <- py_func(function() f3())

    g1 <- py_func(raise_py_exception)
    g2 <- py_func(function() g1())
    g3 <- py_func(function() g2())
    g4 <- py_func(function() g3())

    h1 <- py_func(signal_py_exception)
    h2 <- py_func(function() h1())
    h3 <- py_func(function() h2())
    h4 <- py_func(function() h3())

    for (fn in list(f1, f2, f3, f4,
                    g1, g2, g3, g4,
                    h1, h2, h3, h4)) {

      e <- tryCatch( fn(), error = function(e) e )

      for (cls in  c("python.builtin.Exception",
                     "python.builtin.BaseException",
                     "python.builtin.object",
                     "error", "condition"))
        expect_s3_class(e, cls)

      expect_identical(conditionMessage(e), e$message)
      expect_identical(conditionCall(e), e$call)

      expect_match(conditionMessage(e), "Hello")
      expect_type(conditionCall(e), "language")

      expect_s3_class(e$trace, "data.frame")
      expect_s3_class(e$trace, "rlang_trace")
    }
    # test that py_last_error() reports full r_trace
    # even if python discards the exception object

    catch_and_replace_exception <- py_run_string("
def catch_and_replace_exception(fn):
    try:
      fn()
    except:
      raise RuntimeError('''It's a mystery!''')
")$catch_and_replace_exception

    catch_clear_errstatus_then_raise_new_exception <- py_run_string("
def catch_clear_errstatus_then_raise_new_exception(fn):
    failed = False
    try:
      res = fn()
    except:
      failed = True
    if failed:
      raise RuntimeError('''It's a mystery!''')
    return res
")$catch_clear_errstatus_then_raise_new_exception

    expect_match2 <- expect_match
    formals(expect_match2)$fixed <- TRUE
    formals(expect_match2)$all <- FALSE

    for (erroring_fn in list(signal_simple_error,
                             raise_py_exception,
                             signal_py_exception)) {
      f1 <- py_func(erroring_fn)
      f2 <- py_func(function() f1())
      f3 <- py_func(function() catch_and_replace_exception(f2))
      f4 <- py_func(function() f3())
      f5 <- py_func(function() f4())

      e <- tryCatch(f5(), error = identity)
      expect_s3_class(e$trace, "data.frame")
      expect_s3_class(e$trace, "rlang_trace")

      output <- suppressMessages(capture.output(print(reticulate::py_last_error())))

      expect_match2(output, "Hello")
      expect_match2(output, "It's a mystery!")
      expect_match2(output, "f1()")
      expect_match2(output, "catch_and_replace_exception(f2)")
      expect_match2(output, "f3()")
      expect_match2(output, "f4()")
      expect_match2(output, "f5()")

      f1 <- py_func(erroring_fn)
      f2 <- py_func(function() f1())
      f3 <- py_func(function() catch_clear_errstatus_then_raise_new_exception(f2))
      f4 <- py_func(function() f3())
      f5 <- py_func(function() f4())

      e <- tryCatch(f5(), error = identity)
      expect_s3_class(e$trace, "data.frame")
      expect_s3_class(e$trace, "rlang_trace")

      output <- suppressMessages(capture.output(print(reticulate::py_last_error())))

      expect_match2(output, "It's a mystery!") # python code made it a mystery
      expect_match2(output, "Hello") # we make it not a mystery by providing the R trace
      expect_match2(output, "f1()")
      expect_match2(output, "catch_clear_errstatus_then_raise_new_exception(f2)")
      expect_match2(output, "f3()")
      expect_match2(output, "f4()")
      expect_match2(output, "f5()")

    }


})


test_that("R abort restarts become Python exceptions", {
  skip_if_no_python()

  abort_state <- new.env(parent = emptyenv())

  abort_without_condition <- function() {
    invokeRestart("abort")
  }

  abort_with_condition <- function() {
    cnd <- simpleError("cancelled from R")
    cnd$trace <- rlang::trace_back()
    abort_state$trace <- cnd$trace
    invokeRestart("abort", cnd)
  }

  ordinary_error <- function() {
    stop("ordinary R error")
  }

  py_run_string("
try:
    r.abort_without_condition()
except RuntimeError as exc:
    abort_exception = exc
else:
    raise AssertionError('expected an exception')

assert str(abort_exception) == 'R evaluation aborted'
survived_first_abort = True
")

  expect_true(py$survived_first_abort)
  expect_false(py_has_attr(py$abort_exception, "trace"))

  py_run_string("
try:
    r.abort_with_condition()
except RuntimeError as exc:
    condition_exception = exc
else:
    raise AssertionError('expected an exception')

assert str(condition_exception) == 'cancelled from R'
assert r.identity(42) == 42
survived_second_abort = True
")

  expect_true(py$survived_second_abort)
  expect_identical(py$condition_exception$trace, abort_state$trace)

  py_run_string("
try:
    r.ordinary_error()
except RuntimeError as exc:
    ordinary_exception = exc
else:
    raise AssertionError('expected an exception')

assert str(ordinary_exception) == 'ordinary R error'
")

  expect_s3_class(py$ordinary_exception$trace, "rlang_trace")
})


test_that("Python errors converting R function arguments are raised in Python", {
  skip_if_no_python()

  # The dict key cannot be converted to an R name, so converting the argument
  # raises before the R function is called.
  call_r <- py_run_string("
def call_r_with_unconvertible_argument(f, keyword):
    class UnnamedKey:
        def __str__(self):
            raise ValueError('key has no name')

    value = {UnnamedKey(): 1}
    events = []
    try:
        f(x=value) if keyword else f(value)
    except ValueError as exc:
        events.append('except: ' + str(exc))
    finally:
        events.append('finally')
    return events
", local = TRUE)$call_r_with_unconvertible_argument

  called <- FALSE
  f <- function(x) called <<- TRUE

  expected <- c("except: key has no name", "finally")
  expect_identical(call_r(f, keyword = FALSE), expected)
  expect_identical(call_r(f, keyword = TRUE), expected)
  expect_false(called)

  # A background thread waits for the main thread to call the R function, and
  # must receive the error too.
  call_r_on_thread <- py_run_string("
def call_r_on_thread_with_unconvertible_argument(f):
    import threading

    class UnnamedKey:
        def __str__(self):
            raise ValueError('key has no name')

    events = []
    done = threading.Event()

    def worker():
        try:
            f({UnnamedKey(): 1})
        except ValueError as exc:
            events.append('except: ' + str(exc))
        finally:
            events.append('finally')
            done.set()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    # Waiting releases the GIL and lets the main thread run the scheduled call.
    while not done.wait(0.01):
        pass
    thread.join()
    return events
", local = TRUE)$call_r_on_thread_with_unconvertible_argument

  expect_identical(call_r_on_thread(f), expected)
  expect_false(called)
})


test_that("confirm rlang/purrr can catch the exception", {
  skip_if_no_python()

  cnd <- tryCatch(
    py_run_string("raise ZeroDivisionError"),
    error = identity
  )

  # we already Suggests on rlang
  expect_equal(rlang::cnd_type(cnd), "error")

  # don't want to Suggests on purrr
  requireNamespace_ <- requireNamespace
  if (requireNamespace_("purrr", quietly = TRUE)) {
    expect_error({
      map <- yoink("purrr", "map")
      map(1:3, function(i)
        if (i == 2)
          reticulate::py_run_string("raise Exception('fooobaar')"))
    }, regexp = "In index: 2.*fooobaar")
  }

})


test_that("a long exception message is truncated, not indexed past its end", {
  skip_if_no_python()

  # The first two lines are kept, then the tail. When they alone exceed the
  # message budget there is no tail left to index, which used to throw
  # std::out_of_range out of the C++ formatter.
  old <- options(warning.length = 1000)
  on.exit(options(old), add = TRUE)

  py_run_string("
def raise_long_first_lines(n):
    raise ValueError('y' * n + '\\nsecond line\\n')
")
  msg <- conditionMessage(tryCatch(
    import_main()$raise_long_first_lines(2000L), error = identity))
  expect_match(msg, "<...truncated...>", fixed = TRUE)
  expect_lt(nchar(msg, type = "bytes"), 1000L)

  # A SyntaxError reaches the same path through the source line Python embeds
  # in the message.
  msg <- conditionMessage(tryCatch(
    py_eval("compile('1 +* 2' + ' + 0' * 1000, '<string>', 'eval')"),
    error = identity))
  expect_match(msg, "<...truncated...>", fixed = TRUE)
  expect_lt(nchar(msg, type = "bytes"), 1000L)
})


test_that("truncated multibyte exception messages remain valid UTF-8", {
  skip_if_no_python()

  old <- options(warning.length = 1000)
  on.exit(options(old), add = TRUE)

  raise_value_error <- py_run_string("
def raise_value_error(msg):
    raise ValueError(msg)
", local = TRUE)$raise_value_error
  error_message <- function(msg) {
    msg <- conditionMessage(tryCatch(raise_value_error(msg), error = identity))
    Encoding(msg) <- "UTF-8"
    msg
  }

  # Leave room for the error hint, which can include a hyperlink in RStudio.
  chars <- c("\u00e9", "\u65e5", "\U0001f600")
  for (char in chars) {
    msg <- error_message(strrep(char, 5))
    expect_true(validUTF8(msg))
    expect_match(msg, strrep(char, 5), fixed = TRUE)
    expect_no_match(msg, "<...truncated...>", fixed = TRUE)
  }

  for (limit in c(1000L, 100L)) {
    options(warning.length = limit)

    # 2, 3 and 4 byte characters. The padding moves the start of the tail
    # through the bytes of a character.
    for (char in chars) {
      for (padding in 0:3) {
        msg <- error_message(paste0(strrep(char, limit), strrep("x", padding)))
        expect_true(validUTF8(msg))
        expect_no_error(nchar(msg))
        expect_lte(nchar(msg, type = "bytes"), limit)
        expect_match(msg, "<...truncated...>", fixed = TRUE)
      }
    }

    # The first two lines fill the budget exactly, so the tail is empty.
    budget <- limit - nchar("<...truncated...>") - 20L
    first_lines <- paste0(strrep("y", budget - nchar("ValueError: \n\n")), "\n\n")
    msg <- error_message(paste0(first_lines, strrep("\u00e9", 50)))
    expect_identical(msg, paste0("ValueError: ", first_lines, "<...truncated...>"))
  }
})


test_that("initializing Python and formatting an error do not recompute the error hint", {
  skip_if_no_python()

  # Computing the hint runs R code, which can process events that format
  # another Python error. Doing that from error formatting used to deadlock
  # (libstdc++) or abort (libc++), so the hint is computed when reticulate is
  # loaded instead (#1935). Run in a fresh session to check initialization and
  # the first error without recomputing the hint.
  withr::local_envvar(RETICULATE_PYTHON = py_config()$python)
  result <- callr::r(function() {
    library(reticulate)

    ns <- asNamespace("reticulate")
    unlockBinding(".py_last_error_hint", ns)
    assign(".py_last_error_hint", function() stop("hint computed"), envir = ns)

    stopifnot(py_available(initialize = TRUE))
    tryCatch(py_eval("1 / 0"), error = conditionMessage)
  }, timeout = 60)

  expect_match(result, "ZeroDivisionError")
  expect_match(result, "reticulate::py_last_error()", fixed = TRUE)
})


test_that("a Python error formatted from a 'traceback' load hook is handled", {
  skip_if_no_python()

  # Formatting the first error of a session used to import 'traceback', which
  # ran its load hooks (R code) while formatting that error. Formatting another
  # error from there deadlocked (libstdc++) or aborted (libc++) (#1935).
  withr::local_envvar(RETICULATE_PYTHON = py_config()$python)
  result <- callr::r(function() {
    library(reticulate)
    stopifnot(py_available(initialize = TRUE))

    py_register_load_hook("traceback", function() {
      tryCatch(py_eval("1 / 0"), error = conditionMessage)
    })

    tryCatch(py_eval("None.missing"), error = conditionMessage)
  }, timeout = 60)

  expect_match(result, "AttributeError")
})
