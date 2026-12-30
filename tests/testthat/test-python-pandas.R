context("pandas")

test_that("pandas factors and promoted integers allocate one R buffer each", {
  skip_if_no_pandas()
  skip_if_not(capabilities("profmem"))
  pd <- import("pandas", convert = FALSE)
  n <- 100000L
  labels <- rep(c("a", "b"), n / 2L)
  ids <- rep(c(1, 2^31), n / 2L)
  x <- pd$DataFrame(dict(x = pd$Categorical(labels),
                         id = pd$Series(ids, dtype = "Int64")))
  invisible(py_to_r(x))

  path <- tempfile()
  on.exit(unlink(path), add = TRUE)
  # Count buffers large enough to hold a full integer column.
  # Smaller conversion overhead varies across R versions.
  Rprofmem(path, threshold = n * 4)
  on.exit(Rprofmem(NULL), add = TRUE)
  converted <- py_to_r(x)
  Rprofmem(NULL)
  sizes <- suppressWarnings(as.numeric(sub(" .*", "", readLines(path))))

  expect_identical(converted$x, factor(labels))
  expect_identical(converted$id, ids)
  expect_length(sizes[!is.na(sizes)], 2L)
})

peak_python_allocations <- function(expr) {
  tracemalloc <- import("tracemalloc", convert = FALSE)
  skip_if(py_to_r(tracemalloc$is_tracing()))
  tracemalloc$start()
  on.exit(tracemalloc$stop())
  force(expr)
  py_to_r(tracemalloc$get_traced_memory())[[2L]]
}

test_that("factor conversion avoids expanding category labels", {
  skip_if_no_pandas()
  skip_if_no_numpy()
  np <- import("numpy", convert = FALSE)
  skip_if(package_version(py_to_r(np$`__version__`)) < "1.13")
  pd <- import("pandas", convert = FALSE)
  n <- 100000L
  before <- data.frame(x = factor(rep(c("a", "b", NA), length.out = n)))
  columns <- dict(x = r_to_py(before)$x$values)
  constructor_peak <- peak_python_allocations(pd$DataFrame(columns, columns = list("x")))
  peak <- peak_python_allocations(converted <- r_to_py(before))

  expect_equal(py_to_r(converted$shape[[0L]]), n)
  # pandas versions allocate different temporaries during frame construction.
  # Allow ten bytes per row for conversion beyond that shared overhead.
  expect_lt(peak - constructor_peak, n * 10)
})

test_that("large categorical code buffers remain independent of R", {
  skip_if_no_pandas()
  levels <- paste0("level", seq_len(32768L))
  before <- data.frame(x = factor(c(levels[1L], NA, levels[32768L]),
                                  levels = levels))
  snapshot <- unserialize(serialize(before, NULL))
  converted <- r_to_py(before)
  gc()

  mutate <- py_run_string("
def mutate(frame):
    frame.loc[0, 'x'] = frame.loc[2, 'x']
    frame.loc[1, 'x'] = frame.loc[2, 'x']
", local = TRUE)$mutate
  mutate(converted)
  expect_identical(before, snapshot)

  before$x[3L] <- levels[2L]
  expect_identical(as.character(py_to_r(converted$x)), rep(levels[32768L], 3L))
})

pandas_version <- function() {
  pd <- import("pandas", convert = TRUE)
  numeric_version(pd$`__version__`)
}

test_that("Simple Pandas data frames can be roundtripped", {
  skip_if_no_pandas()

  pd <- import("pandas")

  before <- iris
  after  <- py_to_r(r_to_py(before))
  mapply(function(lhs, rhs) {
    expect_equal(lhs, rhs)
  }, before, after)

})

test_that("Pandas data frames with character columns can be roundtripped, #1910", {
  skip_if_no_pandas()

  before <- data.frame(
    num = c(1, 2, 3),
    str = c("A", "B", "C")
  )
  after <- py_to_r(r_to_py(before))
  attr(after, "pandas.index") <- NULL

  expect_identical(after, before)
})

test_that("empty data.frames retain their columns and shape in pandas", {
  skip_if_no_pandas()

  # Empty index representations differ between pandas versions, so inspect
  # the constructed frame directly rather than roundtripping its row names.
  for (before in list(data.frame(), data.frame(z = integer()))) {
    after <- r_to_py(before)
    expect_identical(as.character(py_to_r(after$columns$tolist())), names(before))
    expect_identical(dim(after), dim(before))
  }
})

test_that("data.frame construction preserves column order and shape", {
  skip_if_no_pandas()

  frames <- list(
    data.frame(z = 1L),
    data.frame(z = 1:3, a = c("c", "b", "a"), row.names = c("x", "y", "z")),
    data.frame(z = 1:3, a = 4:6, z = c("x", "y", "z"), check.names = FALSE)
  )

  for (before in frames) {
    after <- py_to_r(r_to_py(before))
    attr(after, "pandas.index") <- NULL
    expect_identical(after, before)
  }

  # A missing name becomes "NA" in Python.
  before <- stats::setNames(data.frame(1:2, 3:4), c("NA", NA))
  after <- py_to_r(r_to_py(before))
  expect_identical(list(after[[1]], after[[2]]), list(1:2, 3:4))
})

test_that("one-row data frames preserve both scalar and list inputs", {
  skip_if_no_pandas()

  for (x in list(I(TRUE), I(list(TRUE)))) {
    df <- r_to_py(data.frame(x = x))
    expect_identical(py_to_r(df)$x, TRUE)
  }
})

test_that("converted pandas data.frames can be modified independently", {
  skip_if_no_pandas()

  before <- data.frame(z = c(1, 2), a = c(3, 4))
  snapshot <- unserialize(serialize(before, NULL))
  after <- r_to_py(before)
  py_set_item(after$iloc, tuple(0L, 0L), 99)

  expect_identical(before, snapshot)
  expect_identical(py_to_r(after$iloc[0L, 0L]), 99)
})

test_that("character vectors select pandas data frame columns", {
  skip_if_no_pandas()

  df <- r_to_py(data.frame(a = 1:2, b = 3:4, c = 5:6))
  expect_named(py_to_r(df[c("c", "a")]), c("c", "a"))
  expect_named(py_to_r(df[[c("c", "a")]]), c("c", "a"))
  expect_identical(dim(df[character()]), c(2L, 0L))
  expect_error(df[c("a", "missing")], class = "python.builtin.KeyError")

  # A single name still selects a Series, or an attribute if there is no column.
  expect_identical(py_to_r(df["a"]$tolist()), 1:2)
  expect_identical(py_to_r(df[["a"]]$tolist()), 1:2)
  expect_identical(py_to_r(df["shape"]), list(2L, 3L))
})

test_that("Ordered factors are preserved", {
  skip_if_no_pandas()

  pd <- import("pandas")

  set.seed(123)
  before <- data.frame(x = ordered(letters, levels = sample(letters)))
  after <- py_to_r(r_to_py(before))
  expect_equal(before, after, check.attributes = FALSE)

})

test_that("factor codes and levels survive pandas conversion", {
  skip_if_no_pandas()

  factors <- list(
    factor(character()),
    factor(NA_character_),
    factor("b", levels = c("unused", "b", "a")),
    ordered(c("b", NA, "a", "b"), levels = c("unused", "b", "a")),
    factor(c("level300", NA), levels = paste0("level", seq_len(300)))
  )

  for (column in factors) {
    before <- data.frame(x = column)
    snapshot <- unserialize(serialize(before, NULL))
    converted <- r_to_py(before)

    expect_identical(
      as.character(py_to_r(converted$x$cat$categories$tolist())),
      levels(column)
    )
    expect_identical(py_to_r(converted$x$cat$ordered), is.ordered(column))

    after <- py_to_r(converted)
    attr(after, "pandas.index") <- NULL
    expect_identical(after, before)
    expect_identical(before, snapshot)
  }
})

test_that("Generic methods for pandas objects produce correct results", {
  skip_if_no_pandas()

  df <- data.frame(x = c(1, 3), y = c(4, 4), z = c(5, 5))
  pdf <- r_to_py(df)

  expect_equal(length(pdf), length(df))
  expect_equal(length(pdf$x), length(df$x))

  expect_equal(dim(pdf), dim(df))
  expect_equal(dim(pdf$x), dim(df$x))

  expect_equal(dim(summary(pdf)), c(8, 3))
  expect_equal(length(summary(pdf$x)), 8)
})

test_that("Timestamped arrays in Pandas DataFrames can be roundtripped", {
  skip_if_no_pandas()

  pd <- import("pandas", convert = FALSE)
  np <- import("numpy", convert = FALSE)

  data <- list(
    'A' = 1.,
    'B' = pd$Timestamp('20130102'),
    'C' = pd$Series(1:4, dtype = 'float32'),
    'D' = np$array(rep(3L, 4), dtype = 'int32'),
    'E' = pd$Categorical(c("test", "train", "test", "train")),
    'F' = 'foo'
  )

  before <- pd$DataFrame(data)

  converted <- py_to_r(before)

  after <- r_to_py(converted)

  expect_equal(py_to_r(before$to_csv()), py_to_r(after$to_csv()))

})

test_that("data.frames with length-one factor columns can be converted", {
  skip_if_no_pandas()

  pd <- import("pandas", convert = FALSE)
  np <- import("numpy", convert = FALSE)

  before <- data.frame(x = "hello")
  converted <- r_to_py(before)
  after <- py_to_r(converted)

  expect_equal(before, after, check.attributes = FALSE)

})

test_that("py_to_r preserves a Series index as names", {
  skip_if_no_pandas()

  pd <- import("pandas", convert = FALSE)
  np <- import("numpy", convert = FALSE)

  index <- c("a", "b", "c", "d", "e")
  values <- rnorm(5)

  s <- pd$Series(values, index = as.list(index))
  s$name <- "hi"

  r <- py_to_r(s)
  expect_equal(as.numeric(r), values)
  expect_identical(names(r), index)

  x <- pd$Series(values, index = pd$RangeIndex(0L, 10L, 2L))
  expect_identical(names(py_to_r(x)), c("0", "2", "4", "6", "8"))
  x <- pd$Series(list(), index = pd$RangeIndex(0L), dtype = "Int64")
  expect_identical(names(py_to_r(x)), character())
  x <- pd$Series(1, index = pd$RangeIndex(-2^31, -2^31 + 2))
  expect_identical(names(py_to_r(x)), c("-2147483648", "-2147483647"))
})

test_that("contiguous Series indexes avoid a Python list of labels", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  n <- 100000L
  for (index in list(pd$RangeIndex(n), pd$RangeIndex(n + 7L, 7L, -1L))) {
    x <- pd$Series(1, index = index)
    invisible(py_to_r(x))
    peak <- peak_python_allocations(result <- py_to_r(x))
    expect_identical(names(result), as.character(py_to_r(index$tolist())))
    # A list would need at least one pointer per label.
    expect_lt(peak, n * .Machine$sizeof.pointer)
  }
})

test_that("pandas column labels keep their original numbering", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  x <- pd$DataFrame(list(1:3), columns = pd$RangeIndex(7L, 4L, -1L))
  expect_identical(names(py_to_r(x)), c("7", "6", "5"))
})

test_that("complex names are handled", {
  skip_if_no_pandas()

  pd <- import("pandas", convert = FALSE)

  d <- dict(col1 = list(1,2))

  d[tuple("col1", "col2")] <- list(4, 5)

  p <- pd$DataFrame(data = d)
  r <- py_to_r(p)
  expect_equal(names(r)[1], "col1")
  # pandas 2.2 removed index.format(), and users must pass custom formatters now,
  # we default to using __str__ for formatting, which given a tuple, falls back
  # to __repr__ (which prints strings with quotes).
  expect_in(names(r)[2], c("(col1, col2)", "('col1', 'col2')"))

})

test_that("single-row data.frames with rownames can be converted", {
  skip_if_no_pandas()

  before <- data.frame(A = 1, row.names = "ID01")
  after <- py_to_r(r_to_py(before))
  expect_equal(c(before), c(after))

})

test_that("explicit integer row names become the pandas index, #1924", {
  skip_if_no_pandas()

  for (row_names in list(c(1L, 2L, 4L), 1:3, 4L)) {
    df <- data.frame(x = seq_along(row_names))
    attr(df, "row.names") <- row_names

    index <- r_to_py(df)$index$tolist()
    expect_identical(py_to_r(index), row_names)
  }

  index <- r_to_py(data.frame(x = 1:3))$index$tolist()
  expect_identical(py_to_r(index), 0:2)
})

test_that("integer pandas indexes retain integer R row names", {
  skip_if_no_pandas()
  skip_if(pandas_version() < "2.0")
  pd <- import("pandas", convert = FALSE)
  np <- import("numpy", convert = FALSE)
  index <- pd$Index(np$array(c(1L, 2L, 4L), dtype = "int32"))
  frame <- pd$DataFrame(dict(x = c(10, 20, 30)), index = index)
  actual <- py_to_r(frame)
  expect_type(attr(actual, "row.names"), "integer")
  expect_identical(rownames(actual), c("1", "2", "4"))
})

test_that("default, missing and duplicate pandas indexes keep automatic row names", {
  skip_if_no_pandas()
  withr::local_envvar(TZ = "UTC")
  pd <- import("pandas", convert = FALSE)
  np <- import("numpy", convert = FALSE)
  dates <- pd$DatetimeIndex(list("2020-01-01", pd$NaT))
  indexes <- list(
    pd$RangeIndex(2L),
    dates, dates$tz_localize("America/New_York"),
    pd$DatetimeIndex(list(pd$NaT, pd$NaT)),
    pd$Index(list("a", NULL), dtype = "object"),
    pd$Index(list(1, np$nan)),
    pd$Index(c("a", "a")),
    pd$DatetimeIndex(c("2020-01-01", "2020-01-01")),
    pd$to_datetime(c(1000000000L, 1000000001L), unit = "ns"),
    pd$RangeIndex(1e15, 1e15 + 2) # both labels format as 1e+15
  )
  for (index in indexes) {
    frame <- pd$DataFrame(dict(x = c(10, 20)), index = index)
    expect_no_warning(actual <- py_to_r(frame))
    expect_identical(actual$x, c(10, 20))
    expect_identical(rownames(actual), c("1", "2"))
    expect_true(py_to_r(index$equals(attr(actual, "pandas.index"))))
    expect_identical(py_to_r(r_to_py(actual)$index$tolist()), 0:1)
  }
})

test_that("valid datetime and nondefault range indexes become R row names", {
  skip_if_no_pandas()
  withr::local_envvar(TZ = "UTC")
  pd <- import("pandas", convert = FALSE)
  index <- pd$DatetimeIndex(c("2020-01-01", "2020-01-02"))
  actual <- py_to_r(pd$DataFrame(dict(x = c(10, 20)), index = index))
  expect_identical(rownames(actual), c("2020-01-01", "2020-01-02"))

  frame <- pd$DataFrame(dict(x = c(10, 20)), index = pd$RangeIndex(10L, 12L))
  expect_identical(rownames(py_to_r(frame)), c("11", "12"))
})

test_that("Time zones are respected if available", {
  skip_if_no_pandas()

  pd <- import("pandas", convert = FALSE)

  base_stamp <- "20130102003020"
  timezones <- c(
    "America/Los_Angeles",
    "Europe/Brussels",
    "UTC",
    "Asia/Hong_Kong"
  )
  timestamp_with_tz <- function(tz) {
    pd$Timestamp(base_stamp, tz = tz)
  }

  before <- pd$DataFrame(list(
    TZ = pd$Series(lapply(timezones, timestamp_with_tz))
  ))

  converted <- py_to_r(before)
  after <- r_to_py(converted)

  expect_true(py_to_r(before$equals(after)))

  # !! this expect_equal() silently succeeds if py_to_r()
  # returns a df containing python objects.
  expect_equal(py_to_r(before), py_to_r(after))

  expect_type(unlist(py_to_r(before)), "double") # py_ref / env would fail to simplify
  expect_type(unlist(py_to_r(after)), "double") # py_ref / env would fail to simplify

  attr(converted, "pandas.index") <- NULL
  as_posixct_tz <- function(tz) {
    as.POSIXct(
      base_stamp,
      format = "%Y%m%d%H%M%OS",
      tz = tz
    )
  }

  expect_identical(converted, structure(
    list(TZ = lapply(timezones, as_posixct_tz)),
    row.names = c(NA, -4L),
    class = "data.frame"
  ))

})

test_that("NaT is converted to NA", {
  skip_if_no_pandas()

  pd <- import("pandas", convert = FALSE)
  np <- import("numpy")

  before <- pd$DataFrame(pd$Series(
    c(
      pd$Timestamp(NULL),
      pd$Timestamp(np$nan)
    )
  ))

  converted <- py_to_r(before)
  after <- r_to_py(converted)

  expect_equal(py_to_r(before), py_to_r(after))

})

test_that("pandas datetime columns retain timestamps and missing values", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  values <- list(pd$Timestamp("1969-12-31 23:59:59.5"),
                 pd$Timestamp("2020-01-01 00:00:00.25"), pd$NaT)
  expected <- c(-0.5, 1577836800.25, NA_real_)

  for (tz in list(NULL, "America/New_York")) {
    dates <- pd$DatetimeIndex(values)$tz_localize(tz)
    for (index in list(c("x", "y", "z"), c("x", "x", "z"))) {
      frame <- pd$DataFrame(dict(x = dates), index = index)
      expect_no_warning(converted <- py_to_r(frame))
      actual <- converted$x
      expect_s3_class(actual, "POSIXct")
      expect_identical(attr(actual, "tzone"), tz)
      offset <- if (is.null(tz)) 0 else 5 * 3600
      expect_equal(as.numeric(actual), expected + offset)
    }
  }

  empty <- pd$DataFrame(dict(x = pd$DatetimeIndex(list())))
  actual <- py_to_r(empty)$x
  expect_s3_class(actual, "POSIXct")
  expect_length(actual, 0L)
})

test_that("pandas timestamps retain UTC without treating offset labels as zones", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  dt <- import("datetime", convert = FALSE)
  fixed <- dt$timezone(dt$timedelta(hours = -5L), "America/Chicago")
  utc <- pd$to_datetime(list(0L, NULL), unit = "s", utc = TRUE)
  df <- py_to_r(pd$DataFrame(list(utc = utc, fixed = utc$tz_convert(fixed))))
  expect_identical(df$utc, .POSIXct(c(0, NA), tz = "UTC"))
  expect_identical(df$fixed, .POSIXct(c(0, NA)))
})

test_that("pandas timedelta columns convert to difftime", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  values <- pd$to_timedelta(c("1.5s", "-0.25s", "NaT"))
  actual <- py_to_r(pd$DataFrame(dict(x = values)))$x
  expect_identical(actual, as.difftime(c(1.5, -0.25, NA_real_), units = "secs"))
  expect_identical(unname(py_to_r(pd$Series(values))), actual)

  empty <- pd$DataFrame(dict(x = pd$to_timedelta(list())))
  expect_identical(py_to_r(empty)$x, as.difftime(numeric(), units = "secs"))

  nanos <- pd$to_timedelta(c(-1L, 0L, 1L), unit = "ns")
  actual <- py_to_r(pd$DataFrame(dict(x = nanos)))$x
  expect_equal(as.numeric(actual), c(-1e-9, 0, 1e-9), tolerance = 1e-20)
})

test_that("second-resolution pandas durations need not fit in microseconds", {
  skip_if_no_pandas()
  skip_if(pandas_version() < "2.0")
  pd <- import("pandas", convert = FALSE)
  np <- import("numpy", convert = FALSE)
  values <- py_eval("[-10**13, 10**13, None]", convert = FALSE)
  expected <- as.difftime(c(-1e13, 1e13, NA_real_), units = "secs")
  x <- pd$Series(np$array(values, dtype = "timedelta64[s]"))
  expect_identical(unname(py_to_r(x)), expected)
  expect_identical(py_to_r(x$to_frame("x"))$x, expected)
})

skip_if_no_pandas_arrow <- function(min_version = "2.0") {
  skip_if_no_pandas()
  skip_if_not(py_module_available("pyarrow"))
  skip_if(pandas_version() < min_version)
}

test_that("Arrow conversion requires NumPy at Python initialization", {
  skip_if_no_pandas_arrow()
  message <- in_fresh_r({
    library(reticulate)
    pd <- import("pandas", convert = FALSE)
    pa <- import("pyarrow", convert = FALSE)
    x <- pd$Series(list(NULL), dtype = pd$ArrowDtype(pa$timestamp("us")))
    tryCatch(py_to_r(x), error = conditionMessage)
  }, python = py_exe(), delay_numpy = TRUE)
  expect_match(message, "Required version of NumPy not available")
})

test_that("Arrow date columns and Series preserve dates and nulls", {
  skip_if_no_pandas_arrow()
  pd <- import("pandas", convert = FALSE)
  pa <- import("pyarrow", convert = FALSE)
  datetime <- import("datetime", convert = FALSE)

  dates <- list(datetime$date(1937L, 1L, 1L), NULL, datetime$date(2500L, 1L, 1L))
  for (type in list(pa$date32(), pa$date64())) {
    for (values in list(dates, list(NULL))) {
      column <- pd$Series(values, dtype = pd$ArrowDtype(type))
      expected <- if (length(values) == 1L) as.Date(NA) else
        as.Date(c("1937-01-01", NA, "2500-01-01"))
      expect_identical(py_to_r(column$to_frame("x"))$x, expected)
      expect_identical(unname(py_to_r(column)), expected)
    }
  }
})

test_that("Arrow temporal values distinguish the minimum int64 from null", {
  skip_if_no_pandas_arrow()
  pd <- import("pandas", convert = FALSE)
  pa <- import("pyarrow", convert = FALSE)

  values <- py_eval("[-2**63, None, -1, 0, 1]", convert = FALSE)
  expected <- c(-2^63 / 1e9, NA_real_, -1e-9, 0, 1e-9)
  for (type in list(pa$timestamp("ns"), pa$duration("ns"))) {
    # Reconstructing a duration Series from its dtype can turn INT64_MIN
    # into a null in pandas 2.0.3 with PyArrow 10.
    x <- pd$Series(pd$arrays$ArrowExtensionArray(pa$array(values, type = type)))
    expect_identical(as.numeric(py_to_r(x$to_frame("x"))$x), expected)
    expect_identical(as.numeric(py_to_r(x)), expected)
  }
})

test_that("Arrow timestamp columns and Series preserve values and nulls", {
  skip_if_no_pandas_arrow()
  pd <- import("pandas", convert = FALSE)
  pa <- import("pyarrow", convert = FALSE)

  for (tz in list(NULL, "America/New_York")) {
    # Exercise both UTC offsets and a year outside the nanosecond range.
    dates <- list(pd$Timestamp("2020-07-01", tz = tz),
                  pd$Timestamp("2500-01-01", tz = tz), NULL)
    for (values in list(list(NULL), dates)) {
      column <- pd$Series(values, dtype = pd$ArrowDtype(pa$timestamp("us", tz = tz)))
      actual <- py_to_r(column$to_frame("x"))$x
      expect_s3_class(actual, "POSIXct")
      expect_identical(attr(actual, "tzone"), tz)
      offset <- if (is.null(tz)) 0 else c(4, 5, NA) * 3600
      expected <- if (length(values) == 1L) NA_real_ else
        c(1593561600, 16725225600, NA_real_) + offset
      expect_identical(as.numeric(actual), expected)
      expect_identical(unname(py_to_r(column)), actual)
    }
  }
})

test_that("Arrow duration columns preserve values and nulls", {
  skip_if_no_pandas_arrow()
  pd <- import("pandas", convert = FALSE)
  datetime <- import("datetime", convert = FALSE)
  pa <- import("pyarrow", convert = FALSE)

  dtype <- pa$duration("s")
  values <- py_eval("[-10**13, 10**13, None]", convert = FALSE)
  x <- pd$Series(pa$array(values, type = dtype), dtype = pd$ArrowDtype(dtype))
  expected <- as.difftime(c(-1e13, 1e13, NA_real_), units = "secs")
  expect_identical(unname(py_to_r(x)), expected)
  expect_identical(py_to_r(x$to_frame("x"))$x, expected)

  durations <- list(datetime$timedelta(seconds = 1.5),
                    datetime$timedelta(microseconds = -1L),
                    datetime$timedelta(days = 1000000L), NULL)
  for (values in list(list(NULL), durations)) {
    dtype <- pa$duration("us")
    column <- pd$Series(pa$array(values, type = dtype), dtype = pd$ArrowDtype(dtype))
    actual <- py_to_r(column$to_frame("x"))$x
    expected <- if (length(values) == 1L) NA_real_ else
      c(1.5, -1e-6, 86400000000, NA_real_)
    expect_identical(actual, as.difftime(expected, units = "secs"))
    expect_identical(unname(py_to_r(column)), actual)
  }
})

test_that("pandas datetime columns and Series preserve nanosecond fractions", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  values <- pd$Series(pd$to_datetime(c(-1L, 0L, 1L), unit = "ns"))
  expected <- c(-1e-9, 0, 1e-9)
  for (tz in list(NULL, "America/New_York")) {
    x <- values$dt$tz_localize("UTC")$dt$tz_convert(tz)
    series <- py_to_r(x)
    column <- py_to_r(x$to_frame("x"))$x
    expect_identical(as.numeric(series), expected)
    expect_identical(attr(series, "tzone"), tz)
    expect_identical(dim(series), 3L)
    expect_identical(names(series), c("0", "1", "2"))
    expect_identical(column, .POSIXct(expected, tz = tz))
  }
})

test_that("zoned pandas datetimes retain dates outside the nanosecond range", {
  skip_if_no_pandas()
  skip_if(pandas_version() < "2.0")
  pd <- import("pandas", convert = FALSE)
  np <- import("numpy", convert = FALSE)
  dates <- np$array(c("2500-01-01", "NaT"), dtype = "datetime64[us]")
  tz <- "America/New_York"
  x <- pd$Series(dates)$dt$tz_localize(tz)
  expected <- c(16725243600, NA_real_) # Midnight in New York is 05:00 UTC.
  expect_identical(as.numeric(py_to_r(x)), expected)
  expect_identical(py_to_r(x$to_frame("x"))$x, .POSIXct(expected, tz = tz))
})

test_that("sparse temporal columns remain Python SparseArrays", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  np <- import("numpy", convert = FALSE)
  bt <- import("builtins")

  for (dtype in c("datetime64[ns]", "timedelta64[ns]")) {
    first <- if (dtype == "datetime64[ns]") "2020-01-01" else "1"
    for (values in list(c(first, "NaT"), c("NaT", "NaT"), character())) {
      sparse <- pd$arrays$SparseArray(np$array(values, dtype = dtype),
                                     dtype = pd$SparseDtype(dtype))
      ordinary <- as.numeric(seq_along(values))
      frame <- pd$DataFrame(dict(x = sparse, y = ordinary))
      actual <- py_to_r(frame)
      expect_true(bt$isinstance(actual$x, pd$arrays$SparseArray))
      expect_identical(py_id(actual$x), py_id(frame$x$values))
      expect_identical(nrow(actual), length(values))
      expect_identical(actual$y, ordinary)
    }
  }
})

test_that("pandas periods remain Python objects in a list column", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  bt <- import("builtins")
  for (freq in c("M", "D")) {
    values <- pd$PeriodIndex(list("2020-01-01", NULL), freq = freq)
    actual <- py_to_r(pd$DataFrame(dict(x = values)))$x
    expect_type(actual, "list")
    expect_true(bt$isinstance(actual[[1L]], pd$Period))
    expect_true(py_to_r(actual[[1L]]$`__eq__`(values[[0L]])))
    expect_identical(actual[[2L]], NA)
    series <- py_to_r(pd$Series(values))
    expect_true(py_to_r(series[[1L]]$`__eq__`(values[[0L]])))
    expect_identical(series[[2L]], NA)
  }

  empty <- pd$DataFrame(dict(x = pd$PeriodIndex(list(), freq = "M")))
  expect_identical(py_to_r(empty)$x, list())
})

test_that("pandas conversion propagates dtype errors", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  mock <- import("unittest.mock", convert = FALSE)
  frame <- pd$DataFrame(dict(x = pd$Series(1:2, dtype = "Int64")))
  error <- import_builtins(convert = FALSE)$ValueError("cannot determine dtype kind")
  kind <- mock$PropertyMock(side_effect = error)
  with(mock$patch$object(pd$Int64Dtype, "kind", kind), {
    expect_error(py_to_r(frame), "ValueError: cannot determine dtype kind")
  })
})

test_that("pandas NAs are converted to R NAs", {
  skip_if_no_pandas()

  code <- "
import pandas as pd
df = pd.DataFrame({'a': [1, 2, 3], 'b': [10, 20, pd.NA]})
"

  locals <- py_run_string(code, local = TRUE, convert = TRUE)

  df <- locals$df
  expect_true(is.na(df$b[[3]]))

  pd <- import("pandas", convert = FALSE)
  pdNA <- py_to_r(py_get_attr(pd, "NA"))
  expect_true(is.na(pdNA))

})

test_that("categorical NAs are handled", {
  skip_if_no_pandas()

  df <- data.frame(x = factor("a", NA))
  pdf <- r_to_py(df)
  rdf <- py_to_r(pdf)
  attr(rdf, "pandas.index") <- NULL
  expect_equal(df, rdf)

})



test_that("ordered categoricals are handled correctly, #1234", {
  skip_if_no_pandas()

  p_df <- py_run_string(
'import pandas as pd

# Create Dataframe with Unordered & Ordered Factors
df = pd.DataFrame({"FCT": pd.Categorical(["No", "Yes"]),
                   "ORD": pd.Categorical(["No", "Yes"], ordered=True)})
', local = TRUE)$df

  r_df <- data.frame("FCT" = factor(c("No", "Yes")),
                     "ORD" = factor(c("No", "Yes"), ordered = TRUE))

  attr(p_df, "pandas.index") <- NULL

  expect_identical(p_df, r_df)

})

test_that("direct pandas categoricals are converted to factors", {
  skip_if_no_pandas()

  pd <- import("pandas", convert = FALSE)
  p_cat <- pd$Categorical(list("a", "b", NULL), ordered = TRUE)
  r_cat <- py_to_r(p_cat)

  expect_true(is.factor(r_cat))
  expect_true(is.ordered(r_cat))
  expect_identical(as.character(r_cat), c("a", "b", NA_character_))

  categories <- list(TRUE, "True", pd$Period("2020Q1"))
  mixed <- pd$Categorical(categories, categories = categories)
  expect_identical(as.character(py_to_r(mixed)), c("TRUE", "True", "2020Q1"))
  pair <- pd$Categorical(list(tuple(1L, 2L), as.Date("2020-01-02")))
  expect_identical(as.character(py_to_r(pair))[[2L]], "2020-01-02")
  periods <- pd$Categorical(pd$period_range("2020Q1", periods = 2L, freq = "Q"))
  expect_identical(levels(py_to_r(periods)), c("2020Q1", "2020Q2"))
})

test_that("datetime category labels do not require a Unix timestamp", {
  skip_if_no_pandas()

  pd <- import("pandas", convert = FALSE)
  dt <- import("datetime", convert = FALSE)$datetime
  dates <- pd$Index(list(dt(1L, 1L, 1L), dt(2000L, 1L, 1L)), dtype = "object")
  x <- pd$Categorical$from_codes(c(1L, -1L, 0L), categories = dates)
  expect_identical(levels(py_to_r(x)),
                   c("0001-01-01 00:00:00", "2000-01-01 00:00:00"))
})

test_that("categorical date labels respect custom py_to_r methods", {
  skip_if_no_pandas()

  pd <- import("pandas", convert = FALSE)
  holiday <- py_run_string("
from datetime import date
class Holiday(date): pass
holiday = Holiday(2024, 1, 1)
", local = TRUE, convert = FALSE)$holiday
  cls <- class(holiday)[[1L]]
  registerS3method("py_to_r", cls, function(x) I("New Year's Day"),
                   asNamespace("reticulate"))
  on.exit(rm(list = paste0("py_to_r.", cls),
             envir = environment(py_to_r)$.__S3MethodsTable__.))

  single <- pd$Categorical(list(holiday))
  mixed <- pd$Categorical(list(as.Date("2023-12-31"), holiday))
  expect_identical(levels(py_to_r(single)), "New Year's Day")
  expect_identical(levels(py_to_r(mixed)), c("2023-12-31", "New Year's Day"))
})

test_that("categorical levels distinguish repeated times across a DST change", {
  skip_if_no_pandas()

  pd <- import("pandas", convert = FALSE)
  dates <- pd$date_range("2024-11-03", periods = 3L, freq = "h",
                         tz = "America/New_York")
  labels <- c("2024-11-03 00:00:00-04:00", "2024-11-03 01:00:00-04:00",
              "2024-11-03 01:00:00-05:00")
  expected <- ordered(labels[c(2L, NA, 3L, 2L)], levels = labels)
  fixed <- pd$Index(lapply(labels, pd$Timestamp), dtype = "object")
  for (index in list(dates, pd$Index(dates, dtype = "object"), fixed)) {
    x <- pd$Categorical$from_codes(c(1L, -1L, 2L, 1L), categories = index,
                                   ordered = TRUE)
    s <- pd$Series(x)
    expect_identical(py_to_r(s$to_frame("x"))$x, expected)
    expect_identical(py_to_r(x), expected)
    expect_identical(unname(py_to_r(s)), expected)
  }
})

test_that("interval categoricals get one label per interval", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  x <- pd$cut(c(0, 0.5, 1), bins = 2L)
  bins <- py_to_r(x)
  expect_identical(nlevels(bins), 2L)
  expect_identical(as.character(bins), levels(bins)[c(1L, 1L, 2L)])
  expect_identical(py_to_r(pd$Series(x)$to_frame("x"))$x, bins)
})

test_that("can cast from pandas nullable types", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  data <- list(
    list(name = "Int8", type = pd$Int8Dtype(), data = list(NULL, 1L, 2L)),
    list(name = "Int16", type = pd$Int16Dtype(), data = list(NULL, 1L, 2L)),
    list(name = "Int32", type = pd$Int32Dtype(), data = list(NULL, 1L, 2L)),
    list(name = "Int64", type = pd$Int64Dtype(), data = list(NULL, 1L, 2L)),
    list(name = "UInt8", type = pd$UInt8Dtype(), data = list(NULL, 1L, 2L)),
    list(name = "UInt16", type = pd$UInt16Dtype(), data = list(NULL, 1L, 2L)),
    list(name = "UInt32", type = pd$UInt32Dtype(), data = list(NULL, 1L, 2L)),
    list(name = "UInt64", type = pd$UInt64Dtype(), data = list(NULL, 1L, 2L)),
    list(name = "boolean", type = pd$BooleanDtype(), data = list(NULL, TRUE, FALSE)),
    list(name = "string", type = pd$StringDtype(), data = list(NULL, "a", "b"))
  )

  # Float32 was added sometime after v1.1.5
  if (reticulate::py_has_attr(pd, "Float32Dtype")) {
    data <- append(
      data,
      list(
        list(name = "Float32", type = pd$Float32Dtype(), data = list(NULL, 0.5, 0.3)),
        list(name = "Float64", type = pd$Float64Dtype(), data = list(NULL, 0.5, 0.3))
      )
    )
  }

  for (el in data) {
    p_df <- pd$DataFrame(list("x" = pd$Series(el$data, dtype = el$type)))
    expect_equal(py_to_r(p_df$x$dtype$name), el$name)
    r_df <- py_to_r(p_df)

    expected <- unlist(lapply(el$data, function(x) if (is.null(x)) NA else x))
    expect_equal(r_df$x, expected)
    if (el$name == "string")
      expected <- array(expected)
    expect_equal(py_to_r(p_df$x), setNames(expected, 0:2))
  }

})

test_that("nullable integers outside R's integer range promote to double", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  for (dtype in c("Int32", "Int64", "UInt32", "UInt64")) {
    value <- if (dtype == "Int32") -2^31 else 2^31
    expected <- c(1, NA, value, 2, NA)
    x <- pd$Series(list(1L, NULL, value, 2L, NULL), dtype = dtype)
    expect_identical(py_to_r(x), setNames(expected, 0:4))
    expect_identical(py_to_r(x$to_frame("x"))$x, expected)
  }
})

test_that("sliced nullable columns use the mask independently of the values", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  skip_if_not(py_has_attr(pd, "Float64Dtype"))
  x <- py_run_string("
import numpy as np
import pandas as pd
mask = np.array([True, False, False, False])
ints = pd.arrays.IntegerArray(np.array([2**31, -1, 2, 0], dtype=np.int64), mask)
floats = pd.arrays.FloatingArray(np.array([1., np.nan, np.inf, 0.]), mask)
df = pd.DataFrame({'i': ints, 'f': floats}).iloc[::-1]
", local = TRUE, convert = FALSE)$df
  result <- py_to_r(x)
  expect_identical(result$i, c(0L, 2L, -1L, NA))
  expect_identical(result$f, c(0, Inf, NaN, NA))
})

test_that("nullable strings reject embedded NULs", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  values <- py_eval("['id\\x00A', 'id\\x00B', None]", convert = FALSE)
  x <- pd$Series(values, dtype = "string")
  expect_error(py_to_r(x), "Embedded NUL in string")
  expect_error(py_to_r(x$to_frame("x")), "Embedded NUL in string")
})

test_that("pandas strings avoid a temporary Python object array", {
  skip_if_no_pandas()
  skip_if(pandas_version() < "1.3")
  pd <- import("pandas", convert = FALSE)
  n <- 100000L
  values <- rep(c("east", "west", "north", "south"), n / 4L)
  types <- c("object", "string[python]",
             if (py_module_available("pyarrow")) "string[pyarrow]",
             if (pandas_version() >= "3") "str")
  for (dtype in types) {
    x <- pd$Series(values, dtype = dtype)
    invisible(py_to_r(x))
    peak <- peak_python_allocations(result <- py_to_r(x))
    expect_identical(as.vector(result), values)
    expect_lt(peak, n * .Machine$sizeof.pointer)
  }
})

test_that("Arrow string chunks preserve slice offsets, empty strings and nulls", {
  skip_if_no_pandas_arrow("1.3")
  x <- py_run_string("
import pandas as pd
part = pd.Series(['skip', 'a', None, '', '\\u03bb'], dtype='string[pyarrow]')
s = pd.concat([part.iloc[1:4], part.iloc[2:]], ignore_index=True)
", local = TRUE, convert = FALSE)$s
  expected <- c("a", NA, "", NA, "", "\u03bb")
  expect_identical(py_to_r(x$array), array(expected))
  expect_identical(py_to_r(x), setNames(array(expected), 0:5))
  expect_identical(py_to_r(x$to_frame("x"))$x, expected)
})

test_that("custom Arrow type formatting leaves pandas strings intact", {
  skip_if_no_pandas_arrow("2.2")
  pd <- import("pandas", convert = FALSE)
  x <- pd$Series(c("a", "bb"), dtype = "string[pyarrow]")
  cls <- class(x$array$`__arrow_array__`()$type)[[1L]]
  registerS3method("py_str", cls, function(object, ...) "string",
                   asNamespace("reticulate"))
  on.exit(rm(list = paste0("py_str.", cls),
             envir = environment(py_str)$.__S3MethodsTable__.))

  expect_identical(py_to_r(x$to_frame("x"))$x, c("a", "bb"))
})

test_that("dictionary-encoded pandas strings preserve nulls", {
  skip_if_no_pandas_arrow("2.2")
  pd <- import("pandas", convert = FALSE)
  pa <- import("pyarrow", convert = FALSE)
  values <- pa$array(list("a", NULL, "a", "b"), type = pa$large_string())
  x <- pd$Series(pd$arrays$ArrowStringArray(values$dictionary_encode()))
  expected <- c("a", NA, "a", "b")
  expect_identical(py_to_r(x), setNames(array(expected), 0:3))
  expect_identical(py_to_r(x$to_frame("x"))$x, expected)
})

test_that("NA in string columns don't prevent simplification", {
  skip_if_no_pandas()
  
  pd <- import("pandas", convert = FALSE)
  np <- import("numpy", convert = FALSE)

  x <- pd$Series(list("a", pd$`NA`, NULL, np$nan))
  expect_equal(py_to_r(x$dtype$name), if (pandas_version() < "3") "object" else "str")

  r <- py_to_r(x)

  expect_equal(typeof(r), "character")
  expect_equal(as.logical(is.na(r)), c(FALSE, TRUE, TRUE, TRUE))

})

test_that("pandas NA allows string object arrays to simplify", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  np <- import("numpy", convert = FALSE)
  x <- np$array(list("a", pd$`NA`), dtype = "object")
  expect_identical(py_to_r(x), array(c("a", NA_character_)))
})

test_that("NA's are preserved in pandas columns", {
  skip_if_no_pandas()
  pd <- import("pandas")
  if (numeric_version(pd$`__version__`) < "1.5") {
    skip("Nullable data types require pandas version >= 1.5 to work fully.")
  }

  df <- data.frame(
    int = c(NA, 1:10),
    num = c(NA, rnorm(10)),
    bool = c(NA, rep(c(TRUE, FALSE), 5)),
    string = c(NA, letters[1:10])
  )

  withr::with_options(c(reticulate.pandas_use_nullable_dtypes = TRUE), {
    p_df <- r_to_py(df)
  })

  r_df <- py_to_r(p_df)

  expect_identical(r_df$num, df$num)
  expect_identical(r_df$int, df$int)
  expect_identical(r_df$bool, df$bool)
  expect_identical(r_df$string, df$string)
})

test_that("repeated nullable pandas conversions preserve False references", {
  skip_if_no_pandas()
  skip_if(pandas_version() < "1.2")
  # Python 3.12+ makes booleans immortal, masking reference ownership errors.
  skip_if(py_version() >= "3.12")
  withr::local_options(reticulate.pandas_use_nullable_dtypes = TRUE)

  df <- data.frame(
    int = c(1L, NA_integer_),
    num = c(1, NA_real_),
    bool = c(FALSE, NA)
  )
  refcount <- py_eval("lambda: __import__('sys').getrefcount(False)")
  collect <- import("gc")$collect

  # Initialize pandas caches and release temporary conversion objects first.
  invisible(r_to_py(df))
  gc()
  collect()
  before <- refcount()

  for (i in seq_len(25L))
    invisible(r_to_py(df))
  gc()
  collect()

  expect_identical(refcount(), before)
})

test_that("Round strip for string columns with NA's work correctly", {
  skip_if_no_pandas()
  df <- data.frame(string = c(NA, letters[1:10]))
  p <- r_to_py(df)

  expect_true(py_to_r(p$string$isna()[0]))

  r <- py_to_r(p)
  expect_true(is.na(r$string[1]))
})



if(getRversion() < "4")
  list2DF <- function (x = list(), nrow = 0L)
  {
    stopifnot(is.list(x), is.null(nrow) || nrow >= 0L)
    if (n <- length(x)) {
      if (length(nrow <- unique(lengths(x))) > 1L)
        stop("all variables should have the same length")
    }
    else {
      if (is.null(nrow))
        nrow <- 0L
    }
    if (is.null(names(x)))
      names(x) <- character(n)
    class(x) <- "data.frame"
    attr(x, "row.names") <- .set_row_names(nrow)
    x
  }

test_that("pandas simplification behavior", {
  skip_if_no_pandas()
  # https://github.com/rstudio/reticulate/issues/1534
  py_run_string("
import pandas
df = pandas.DataFrame({'col1':[True]})
df_none = pandas.DataFrame({'col1':[True, None]})
")

  expect_equal_df <- function(x, y, ...) {
    attr(x, "pandas.index") <- NULL
    attr(y, "pandas.index") <- NULL
    expect_equal(x, y, ...)
  }


  expect_equal_df(py$df, list2DF(list(col1 = TRUE)))
  expect_equal_df(py$df_none, list2DF(list(col1 = list(TRUE, NULL))))

  py_run_string("df_none['col1'] = df_none['col1'].astype('boolean')")
  expect_equal_df(py$df_none, list2DF(list(col1 = c(TRUE, NA))))

  simplify_nullable_logical_columns <- function(df) {
    df[] <- lapply(df, function(col) {
      if (is.list(col)) {
        # bail early if we can't simplify
        for (el in col)
          switch(typeof(el),
                 "NULL" = next,
                 "logical" = if (length(el) != 1) return(col),
                 return(col))

        col <- vapply(col, function(x) if(is.null(x)) NA else x, TRUE,
                      USE.NAMES = FALSE)
      }
      col
    })
    df
  }


  py_run_string("
import pandas
df = pandas.DataFrame({
  'col1': [True, None, False, None],
  'col2': [True, False, 1, None],
})")

  expect_equal_df(py$df, list2DF(list(col1 = list(TRUE, NULL, FALSE, NULL),
                                      col2 = list(TRUE, FALSE, 1L, NULL))))

  expect_equal_df(
    simplify_nullable_logical_columns(py$df),
    list2DF(list(col1 = c(TRUE, NA, FALSE, NA),
                 col2 = list(TRUE, FALSE, 1L, NULL))))


})

test_that("Additional S3 methods don't break pandas conversion", {
  # anndata exports a py_to_r.pandas.core.indexes.base.Index method
  # https://github.com/rstudio/reticulate/issues/1591

  df <- data.frame(row.names = c("s1", "s2"),
                   group = c("a", "b"))

  registerS3method("py_to_r", "pandas.core.indexes.base.Index",
                   function(x) stop("Method should not be called here"))

  on.exit({
    rm(list = "py_to_r.pandas.core.indexes.base.Index",
       envir = environment(py_to_r)$.__S3MethodsTable__.)
  })

  expect_no_error({
    df2 <- py_to_r(r_to_py(df))
  })

  attr(df2, "pandas.index") <- NULL
  expect_identical(df, df2)

})

test_that("pandas from records convert successfully", {
  pd <- import("pandas")
  df <- pd$DataFrame$from_records(list(list(n = 1L),
                                       list(n = 2L)))
  attr(df, "pandas.index") <- NULL
  expect_equal(df, data.frame(n = 1:2))
})

test_that("fractional keys select the matching pandas label", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  s <- pd$Series(c("zero", "half", "one"), index = c(0, 0.5, 1))

  expect_identical(py_to_r(s$loc[0.5]), "half")
  expect_identical(py_to_r(s$loc[[0.5]]), "half")
  expect_identical(py_to_r(s$loc[1]), "one")
  expect_identical(py_to_r(s$loc[c(0.5, 1)]$tolist()), c("half", "one"))
})

test_that("item assignment works on R-owned pandas DataFrames and Series", {
  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)

  df <- pd$DataFrame(dict(a = 1:2))
  df["z"] <- 0
  df["a"] <- 3:4
  py_set_item(df, "w", 5L)
  expect_identical(py_to_r(df$a$tolist()), c(3L, 4L))
  expect_identical(py_to_r(df$z$tolist()), c(0, 0))
  expect_identical(py_to_r(df$w$tolist()), c(5L, 5L))

  s <- pd$Series(c(1L, 2L))
  s[0L] <- 9L
  py_set_item(s, 1L, 8L)
  expect_identical(py_to_r(s$tolist()), c(9L, 8L))

  if (pandas_version() >= "3.0") {
    cow_df <- pd$DataFrame(dict(a = 1:2))
    cow_s <- cow_df[["a"]]
    cow_s[0L] <- 99L
    expect_identical(py_to_r(cow_s$tolist()), c(99L, 2L))
    expect_identical(py_to_r(cow_df$a$tolist()), 1:2)
  }

  expect_error(df["bad"] <- 1:3, class = "python.builtin.ValueError")
  expect_identical(py_eval("1 + 1"), 2L)

  d <- dict(a = 1L)
  d["b"] <- 2L
  py_set_item(d, "c", 3L)
  expect_identical(py_to_r(d), list(a = 1L, b = 2L, c = 3L))
})
