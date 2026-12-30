context("datetime")

test_that("Python lists of dates simplify to Date vectors", {
  skip_if_no_python()

  dates <- as.Date(c("2019-04-06", "2024-01-01"))
  expect_identical(py_to_r(r_to_py(as.list(dates))), dates)
  expect_identical(py_to_r(r_to_py(lapply(dates, list))), as.list(dates))
})

test_that("custom conversions alongside dates preserve the surrounding list", {
  skip_if_no_python()

  day <- as.Date("2024-01-01")
  expect_list <- function(obj, value, other = day) {
    cls <- class(obj)[[1L]]
    registerS3method("py_to_r", cls, function(x) value, asNamespace("reticulate"))
    on.exit(rm(list = paste0("py_to_r.", cls),
               envir = environment(py_to_r)$.__S3MethodsTable__.))
    expected <- list(value, py_to_r(other))
    expect_identical(py_to_r(r_to_py(list(obj, other))), expected)
    expect_identical(py_to_r(r_to_py(list(other, obj))), rev(expected))
  }

  entry <- py_eval("type('CalendarEntry', (), {})()", convert = FALSE)
  for (value in list(day, NULL, NA, NaN))
    expect_list(entry, value)

  dt <- import("datetime", convert = FALSE)
  subdate <- py_eval("type('SpecialDate', (__import__('datetime').date,), {})",
                     convert = FALSE)
  expect_list(subdate(2024L, 1L, 1L), as.Date(NA),
              dt$datetime$fromtimestamp(1e9, dt$timezone$utc))

  if (py_module_available("numpy")) {
    np <- import("numpy", convert = FALSE)
    expect_list(np$timedelta64(7L, "D"), NaN)
  }
  if (py_module_available("pandas")) {
    pd <- import("pandas", convert = FALSE)
    expect_list(pd$NaT, "missing", "x")
  }
})

test_that("leading missing values do not determine the date or datetime type", {
  skip_if_no_pandas()

  pd <- import("pandas", convert = FALSE)
  np <- import("numpy", convert = FALSE)
  day <- as.Date("2024-01-01")
  utc <- pd$Timestamp(1e9, unit = "s", tz = "UTC")
  expect_identical(py_to_r(pd$NaT), NA)
  roundtrip <- function(...) py_to_r(r_to_py(list(...)))
  for (x in list(NULL, NaN, pd$`NA`, pd$NaT, np$datetime64("NaT", "s"))) {
    expect_identical(roundtrip(x, day), c(as.Date(NA), day))
    expect_identical(roundtrip(x, utc), .POSIXct(c(NA, 1e9), tz = "UTC"))
  }
  expect_identical(roundtrip(pd$NaT, NULL), list(NA, NULL))
})

test_that("missing R dates are converted to None", {
  skip_if_no_python()

  dates <- as.Date(c(NA, "2024-01-01", NA))
  expect_identical(py_to_r(r_to_py(dates)), dates)
  expect_true(py_eval("lambda x: x is None")(dates[1]))
  expect_identical(py_to_r(r_to_py(dates[c(1, 3)])), list(NULL, NULL))
})

test_that("a one-row data frame of dates keeps its row", {
  skip_if_no_pandas()

  day <- as.Date("2024-01-01")
  df <- r_to_py(data.frame(day = day, missing = as.Date(NA)))
  expect_equal(dim(df), c(1L, 2L))
  expect_identical(py_to_r(df$day$tolist()), day)
  expect_equal(py_to_r(df$missing$tolist()), list(NULL))

  expect_equal(dim(r_to_py(data.frame(day = day))), c(1L, 1L))
  expect_equal(dim(r_to_py(data.frame(day = as.Date(NA)))), c(1L, 1L))
})

test_that("R times can be converted to / from Python datetimes", {
  skip_if_no_numpy()

  before <- Sys.time()
  attr(before, "tzone") <- "UTC"
  after <- py_to_r(r_to_py(before))

  expect_equal(as.numeric(before), as.numeric(after))
})

test_that("datetimes simplify only when their time zones agree", {
  skip_if_no_python()

  dt <- import("datetime", convert = FALSE)
  utc <- dt$datetime$fromtimestamp(1e9, dt$timezone$utc)
  naive <- dt$datetime$fromtimestamp(1e9)
  day <- as.Date("2024-01-01")
  roundtrip <- function(...) py_to_r(r_to_py(list(...)))

  expect_identical(roundtrip(utc, NULL, utc$replace(microsecond = 250000L)),
                   .POSIXct(c(1e9, NA, 1e9 + 0.25), tz = "UTC"))
  expect_identical(roundtrip(NULL, naive), .POSIXct(c(NA, 1e9)))
  expect_identical(roundtrip(utc, naive), list(py_to_r(utc), py_to_r(naive)))
  expect_identical(roundtrip(day, utc), list(day, py_to_r(utc)))
})

test_that("missing zoned datetimes round-trip as None", {
  skip_if_no_python()

  dt <- import("datetime", convert = FALSE)
  zone <- dt$timezone(dt$timedelta(hours = 3L))
  stamp <- dt$datetime$fromtimestamp(1e9, zone)
  times <- py_to_r(r_to_py(list(stamp, NULL)))
  expect_true(py_eval("lambda x: x[1] is None")(times))
  expect_identical(py_to_r(r_to_py(times)), times)

  # A missing value doesn't need a resolvable time zone.
  expect_true(py_eval("lambda x: x is None")(.POSIXct(NA_real_, tz = "EDT")))
})

test_that("a display name or current offset alone doesn't identify a time zone", {
  skip_if_no_python()
  skip_if_not(py_module_available("dateutil.tz"))

  tz <- import("dateutil.tz", convert = FALSE)
  naive <- import("datetime", convert = FALSE)$datetime(2024L, 1L, 1L)
  east1 <- naive$replace(tzinfo = tz$tzoffset(NULL, 3600L))
  east2 <- naive$replace(tzinfo = tz$tzoffset(NULL, 7200L))
  fixed <- naive$replace(tzinfo = tz$tzoffset("EST", -18000L))
  seasonal <- naive$replace(tzinfo = tz$tzstr("EST5EDT,M3.2.0,M11.1.0"))

  for (x in list(list(east1, naive), list(east1, east2), list(fixed, seasonal)))
    expect_identical(py_to_r(r_to_py(x)), lapply(x, py_to_r))
})

test_that("datetimes simplify by zone identifier across a DST change", {
  skip_if_no_python()
  skip_if(py_version() < "3.9")

  tz <- "America/New_York"
  zone <- import("zoneinfo", convert = FALSE)$ZoneInfo$no_cache
  dt <- import("datetime", convert = FALSE)
  first <- dt$datetime(2024L, 11L, 3L, 1L, 30L, tzinfo = zone(tz))
  second <- first$replace(fold = 1L, tzinfo = zone(tz))
  expect_identical(py_to_r(r_to_py(list(first, second))),
                   .POSIXct(c(1730611800, 1730615400), tz = tz))

  # A fixed offset can share the zone's name and match one of the two hours.
  fixed <- dt$timezone(dt$timedelta(hours = -5L), tz)
  times <- list(second, first, second$replace(tzinfo = fixed))
  utc <- list(first$astimezone(zone("UTC")), first$astimezone(dt$timezone$utc))
  for (x in list(times, rev(times), utc))
    expect_identical(py_to_r(r_to_py(x)), lapply(x, py_to_r))
})

test_that("NumPy object arrays preserve dates, missing values and dimensions", {
  skip_if_no_numpy()

  np <- import("numpy", convert = FALSE)
  day <- as.Date("2024-01-01")
  x <- np$array(list(list(np$nan, day), list(NULL, day + 1)), dtype = "object")
  expected <- as.Date(c(NA, NA, "2024-01-01", "2024-01-02"))
  dim(expected) <- c(2L, 2L)
  expect_identical(py_to_r(x), expected)

  stamp <- np$datetime64("1970-01-01T00:00:07")
  expect_identical(py_to_r(r_to_py(list(NULL, stamp))), .POSIXct(c(NA, 7)))
})

test_that("pandas object columns simplify dates and datetimes with missing values", {
  skip_if_no_pandas()

  dates <- as.Date(c("2024-01-01", NA, "2024-01-03"))
  expect_identical(py_to_r(r_to_py(data.frame(day = dates)))$day, dates)

  pd <- import("pandas", convert = FALSE)
  utc <- pd$Timestamp(1e9, unit = "s", tz = "UTC")
  x <- pd$Series(list(pd$NaT, utc, pd$`NA`), dtype = "object")
  expect_identical(py_to_r(x$to_frame("time"))$time,
                   .POSIXct(c(NA, 1e9, NA), tz = "UTC"))
  expect_identical(names(py_to_r(x)), c("0", "1", "2"))
})

test_that("zoned object columns round-trip inside and outside the nanosecond range", {
  skip_if_no_pandas()

  pd <- import("pandas", convert = FALSE)
  dt <- import("datetime", convert = FALSE)
  zones <- list(dt$timezone(dt$timedelta(hours = 3L)))
  if (py_version() >= "3.9")
    zones[[2L]] <- import("zoneinfo", convert = FALSE)$ZoneInfo("America/New_York")
  # Near the upper bound either UTC or local time can be out of range.
  stamps <- list(dt$datetime(2024L, 1L, 1L, microsecond = 1000L),
                 dt$datetime(2040L, 7L, 1L, 0L, 30L),
                 dt$datetime(2262L, 4L, 11L, 22L, 30L),
                 dt$datetime(2262L, 4L, 12L),
                 dt$datetime(2500L, 7L, 1L, 0L, 30L))
  for (zone in zones) for (stamp in stamps) {
    stamp <- stamp$replace(tzinfo = zone)
    frame <- pd$Series(list(stamp, NULL), dtype = "object")$to_frame("time")
    result <- r_to_py(py_to_r(frame))$time
    expect_identical(py_to_r(result$iloc[[0L]]$isoformat()),
                     py_to_r(stamp$isoformat()))
    expect_true(py_to_r(pd$isna(result$iloc[[1L]])))
  }
})

test_that("zoned timestamps near and beyond the nanosecond limit keep their rows", {
  skip_if_no_pandas()

  pd <- import("pandas", convert = FALSE)
  # Within a day of the limit, and in the year 2500.
  near <- .POSIXct(c(9223358400, NA), tz = "UTC")
  far <- .POSIXct(c(1e9, 16725225600), tz = "UTC")
  df <- data.frame(near = near, far = far)
  df$value <- pd$Series(c(10, 20), index = c("a", "b"))

  result <- py_to_r(r_to_py(df))
  expect_identical(rownames(result), c("a", "b"))
  expect_identical(result$near, near)
  expect_identical(result$far, far)
  expect_identical(result$value, c(10, 20))

  # A dictionary supplies values by key, even in reverse insertion order.
  df$value <- py_eval("{1: 20.0, 0: 10.0}", convert = FALSE)
  result <- py_to_r(r_to_py(df))
  expect_identical(result$far, far)
  expect_identical(result$value, c(10, 20))
})

test_that("sub-microsecond values survive alongside exact milliseconds", {
  skip_if_no_pandas()

  times <- .POSIXct(c(-1e-9, 1e-9, 1704085200.001))
  frame <- r_to_py(data.frame(time = times))
  expect_identical(py_to_r(frame$time$dt$nanosecond$tolist()), c(999L, 1L, 0L))
})

test_that("unzoned times outside the nanosecond range keep their instants", {
  skip_if_no_pandas()
  withr::local_envvar(TZ = "America/New_York")

  # A date in 2500 forces microsecond precision. The two instants in 2107
  # must stay one microsecond apart.
  times <- .POSIXct(c(4323283200.000006, 4323283200.000007, 16725225600, NA))
  expect_identical(as.numeric(py_to_r(r_to_py(times))), as.numeric(times))
  frame <- r_to_py(data.frame(time = times))
  expect_identical(py_to_r(frame)$time, times)
})

test_that("R times are converted to NumPy datetime64", {
  skip_if_no_numpy()

  np <- import("numpy", convert = TRUE)

  before <- rep(Sys.time(), 3)
  converted <- r_to_py(before)
  expect_true(np$issubdtype(converted$dtype, np$datetime64))

  after <- py_to_r(converted)
  expect_equal(
    as.numeric(as.POSIXct(before)),
    as.numeric(as.POSIXct(after))
  )

})

test_that("R datetimes can be passed to Python functions", {
  skip_if_no_python()
  py_run_string("def identity(x): return x")
  main <- import_main()
  date <- Sys.Date()
  expect_equal(date, main$identity(Sys.Date()))
})

test_that("timezone information is not lost during conversion", {

  skip_if_no_python()
  skip_if(py_version() < "3")

  datetime <- import("datetime", convert = FALSE)
  if (!py_has_attr(datetime, "timezone"))
    skip("datetime.timezone is not available")

  pdt <- datetime$datetime(
    year   = 2020L,
    month  = 8L,
    day    = 24L,
    hour   = 3L,
    minute = 4L,
    second = 5L,
    tzinfo = datetime$timezone$utc
  )

  rdt <- py_to_r(pdt)

  tzone <- attr(rdt, "tzone", exact = TRUE)
  expect_identical(tzone, "UTC")

  expect_identical(
    format(rdt, "%Y-%m-%dT%H:%M:%S%z"),
    "2020-08-24T03:04:05+0000")
  # py_to_r(pdt$isoformat(timespec="seconds")))

  if (py_version() >= "3.9") {
    zoneinfo <- import("zoneinfo")
    pdt <- datetime$datetime$now(zoneinfo$ZoneInfo("America/New_York"))
    rdt <- py_to_r(pdt)
    expect_identical(attr(rdt, "tzone", TRUE), "America/New_York")
    expect_identical(format(rdt, "%Y-%m-%dT%H:%M:%S%z"),
                     py_to_r(pdt$strftime("%Y-%m-%dT%H:%M:%S%z")))
  }

})

test_that("lists of Python dates convert like single dates", {
  skip_if_no_python()

  date <- import("datetime", convert = FALSE)$date
  dates <- as.Date(c("0001-01-01", "1969-12-31", "1970-01-01", "2000-02-29",
                     "9999-12-31"))
  py_dates <- lapply(strsplit(format(dates, "%Y %m %d"), " "), function(x)
    do.call(date, as.list(as.integer(x))))
  expect_identical(py_to_r(r_to_py(py_dates)), dates)
  expect_identical(py_to_r(r_to_py(c(py_dates[4:5], "x"))),
                   list(dates[4], dates[5], "x"))

  # Subclasses keep their own methods.
  local_date <- py_eval("type('LocalDate', (__import__('datetime').date,), {})",
                        convert = FALSE)(2024L, 3L, 15L)
  mixed <- r_to_py(list(py_dates[[4]], local_date, py_dates[[5]]))
  expect_identical(py_to_r(mixed), c(dates[4], as.Date("2024-03-15"), dates[5]))
  method <- paste0("py_to_r.", class(local_date)[[1L]])
  registerS3method("py_to_r", class(local_date)[[1L]], function(x) "custom",
                   asNamespace("reticulate"))
  on.exit(rm(list = method, envir = environment(py_to_r)$.__S3MethodsTable__.))
  expect_identical(py_to_r(mixed), list(dates[4], "custom", dates[5]))

  # Another type can have the same name in both Python and R.
  same_name <- py_eval("[type('datetime.date', (), {'__module__': '',
    'isoformat': lambda self: '2020-01-01'})()] * 2", convert = FALSE)
  expect_identical(py_to_r(same_name), as.Date(c("2020-01-01", "2020-01-01")))

  skip_if_no_pandas()
  pd <- import("pandas", convert = FALSE)
  df <- pd$DataFrame(list(d = list(py_dates[[4]], NULL, NaN, pd$NaT, py_dates[[5]])))
  expect_identical(py_to_r(df)$d, dates[c(4, NA, NA, NA, 5)])
})

test_that("lists of Python datetimes convert like single datetimes", {
  skip_if_no_python()

  dt <- import("datetime", convert = FALSE)
  naive <- list(dt$datetime(2000L, 2L, 29L),
                dt$datetime(2024L, 7L, 15L, 12L, 30L, 45L, 654321L),
                dt$datetime(2024L, 11L, 3L, 1L, 30L, fold = 0L),
                dt$datetime(2024L, 11L, 3L, 1L, 30L, fold = 1L))
  naive <- rep(naive, 5)
  times <- do.call(c, lapply(naive, py_to_r))
  expect_identical(py_to_r(r_to_py(naive)), times)
  expect_identical(py_to_r(r_to_py(c(naive, "x"))), c(as.list(times), "x"))

  # Datetimes with a time zone and subclasses still use their methods.
  utc <- dt$datetime(2024L, 1L, 15L, tzinfo = dt$timezone$utc)
  expect_identical(py_to_r(r_to_py(c(naive, utc))),
                   c(as.list(times), list(py_to_r(utc))))
  expect_identical(py_to_r(r_to_py(c(utc, naive))),
                   c(list(py_to_r(utc)), as.list(times)))
  sub <- py_eval("type('LocalDatetime', (__import__('datetime').datetime,), {})",
                 convert = FALSE)(2024L, 11L, 3L)
  registerS3method("py_to_r", class(sub)[[1L]], function(x) "custom",
                   asNamespace("reticulate"))
  on.exit(rm(list = paste0("py_to_r.", class(sub)[[1L]]),
             envir = environment(py_to_r)$.__S3MethodsTable__.), add = TRUE)
  expect_identical(py_to_r(r_to_py(c(naive, sub))), c(as.list(times), "custom"))

  # A custom `$` method can change the timestamp.
  assign("$.datetime.datetime", envir = globalenv(), function(x, name)
    if (name == "timestamp") function() 0 else NextMethod())
  on.exit(rm("$.datetime.datetime", envir = globalenv()), add = TRUE)
  expect_identical(py_to_r(r_to_py(naive)), .POSIXct(rep(0, 20)))
})

test_that("lists of Python datetimes use methods for their timestamp method", {
  skip_if_no_python()

  result <- in_fresh_r({
    library(reticulate)
    timestamp_class <- "wrapped"
    register_class_filter(function(classes)
      sub("python.builtin.builtin_function_or_method", timestamp_class, classes))
    py_to_r_wrapper.wrapped <- function(x) function(...) 1
    py_to_r.converted <- function(x) function(...) 2
    x <- py_eval("[__import__('datetime').datetime(2024, 1, 15)] * 20",
                 convert = FALSE)
    lapply(c("wrapped", "converted"), function(class) {
      timestamp_class <<- class
      py_to_r(x)
    })
  })
  expect_identical(result, list(.POSIXct(rep(1, 20)), .POSIXct(rep(2, 20))))
})

test_that("zoned POSIXt vectors convert in bulk and round-trip", {
  skip_if_no_python()
  skip_if(py_version() < "3.9" && !py_module_available("pytz"))

  # Zoned POSIXct with fractional seconds, NA, NaN, and round trip.
  utc <- .POSIXct(c(1e9, 1e9 + 0.25, NA_real_, NaN, 1e9 + 0.000125), tz = "UTC")
  py_utc <- r_to_py(utc)
  expect_identical(py_to_r(py_utc[2L]), NULL)
  expect_identical(py_to_r(py_utc[3L]), NULL)
  expect_identical(py_to_r(py_utc), .POSIXct(c(1e9, 1e9 + 0.25, NA, NA, 1e9 + 0.000125), tz = "UTC"))

  # Empty and all-missing vectors do not force timezone resolution.
  expect_identical(py_to_r(r_to_py(.POSIXct(numeric(), tz = "EDT"))), list())
  expect_identical(py_to_r(r_to_py(.POSIXct(c(NA_real_, NaN), tz = "EDT"))), list(NULL, NULL))

  # POSIXlt and infinities.
  lt <- as.POSIXlt(.POSIXct(c(1e9, NA_real_, 1e9 + 0.5), tz = "UTC"))
  expect_identical(py_to_r(r_to_py(lt)), as.POSIXct(lt))
  expect_error(r_to_py(.POSIXct(c(1e9, Inf), tz = "UTC")))
  expect_error(r_to_py(.POSIXct(c(-Inf, 1e9), tz = "UTC")))

  # Named POSIXct drops names via as.double(); a POSIXt subclass keeping names becomes a dict.
  named <- setNames(.POSIXct(c(1e9, 1e9 + 1), tz = "UTC"), c("a", "b"))
  expect_identical(py_to_r(r_to_py(named)), unname(named))
  cls <- "reticulate_named_posixt"
  registerS3method("as.double", cls, function(x, ...) setNames(unclass(x), attr(x, "k")),
                   envir = asNamespace("base"))
  on.exit(rm(list = paste0("as.double.", cls), envir = asNamespace("base")$.__S3MethodsTable__.))
  sub <- structure(c(1e9, NA_real_), k = c("a", "b"), tzone = "UTC", class = c(cls, "POSIXt"))
  expect_identical(py_to_r(r_to_py(sub)), list(a = .POSIXct(1e9, tz = "UTC"), b = NULL))

  if (py_version() >= "3.9") {
    # DST fall-back fold and spring-forward gap in America/New_York.
    ny <- .POSIXct(c(1710053999, 1710054000, 1730611800, 1730615400), tz = "America/New_York")
    py_ny <- r_to_py(ny)
    expect_identical(c(py_to_r(py_ny[2L]$fold), py_to_r(py_ny[3L]$fold)), c(0L, 1L))
    expect_identical(py_to_r(py_ny), ny)
  }

  skip_if_no_pandas()
  # One-row data frame hitting the out-of-range zoned fallback keeps its row.
  far_one <- data.frame(time = .POSIXct(16725225600, tz = "UTC"))
  py_df <- r_to_py(far_one)
  expect_identical(dim(py_df), c(1L, 1L))
  expect_identical(py_to_r(py_df)$time, far_one$time)
})
