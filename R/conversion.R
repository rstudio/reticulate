#' Convert between Python and R objects
#'
#' @inheritParams import
#' @param x A Python object.
#'
#' @return An \R object, as converted from the Python object.
#'
#' @name r-py-conversion
#' @export
r_to_py <- function(x, convert = FALSE) {
  ensure_python_initialized()
  UseMethod("r_to_py")
}

#' @rdname r-py-conversion
#' @export
py_to_r <- function(x) {
  if(!is_py_object(x <- py_to_r_cpp(x))) # simple obj
    return(x)
  # Note, the new `x` here (with convert=TRUE) won't be visible to S3 methods
  # UseMethod() doesn't allow modifying the original call args
  UseMethod("py_to_r")
}


#' @export
r_to_py.default <- function(x, convert = FALSE) {
  r_to_py_impl(x, convert = convert)
}

#' @export
py_to_r.default <- function(x) {
  py_to_r_cpp(x)
}

#' R wrapper for Python objects
#'
#' S3 method to create a custom R wrapper for a Python object.
#' The default wrapper is either an R environment or an R function
#' (for callable python objects).
#'
#' @param x Python object
#'
#' @keywords internal
#'
#' @export
py_to_r_wrapper <- function(x) {
  UseMethod("py_to_r_wrapper")
}

#' @export
py_to_r_wrapper.default <- function(x) {
  x
}


#' @export
r_to_py.factor <- function(x, convert = FALSE) {
  if (inherits(x, "ordered"))
    warning("converting ordered factor to character; ordering will be lost")
  r_to_py_impl(as.character(x), convert = convert)
}



posix_tzone <- function(x) {
  tz <- attr(x, "tzone", TRUE)
  # POSIXlt may have three entries. An empty first entry means local time.
  if (length(tz))
    tz[[1L]] %""% NULL
}

# Resolve named zones the same way for standalone vectors and data frames.
# Older pandas versions interpret string names using pytz, whose transition
# tables can end in 2037 even when zoneinfo knows later DST rules.
python_timezone <- function(tz) {
  if (is.null(tz))
    return(NULL)
  if (grepl("^UTC[+-]", tz)) {
    # Round-trip labels from Python's datetime.timezone, e.g. UTC+03:00.
    time <- import("datetime", convert = FALSE)$time
    return(time$fromisoformat(paste0("00:00:00", substring(tz, 4L)))$tzinfo)
  }
  if (py_version() >= "3.9")
    import("zoneinfo", convert = FALSE)$ZoneInfo(tz)
  else
    import("pytz", convert = FALSE)$timezone(tz)
}

#' @export
r_to_py.POSIXt <- function(x, convert = FALSE) {
  tz <- posix_tzone(x)
  seconds <- as.double(x)

  # NumPy datetime64 has no time zone.
  if (is.null(tz) && py_module_available("numpy"))
    return(numpy_datetime64(seconds) %||% numpy_datetime64(seconds, microseconds = TRUE))

  python_datetimes(seconds, python_timezone(tz))
}

python_datetimes <- function(x, tz, scalar = length(x) == 1L) {
  if (scalar) {
    if (is.na(x))
      return(py_none())
    fromtimestamp <- import("datetime", convert = FALSE)$datetime$fromtimestamp
    return(fromtimestamp(x, tz = tz))
  }

  # Avoid forcing `tz` when there are no non-missing timestamps to convert.
  py_tz <- if (length(x) && (!is.na(x[[1L]]) || !all(is.na(x)))) tz
  r_convert_posixt(x, py_tz)
}


#' @export
py_to_r.datetime.datetime <- function(x) {
  tz <- NULL
  if (!is.null(x$tzinfo)) {

    # in Python 3.9, there is a new zoneinfo.ZoneInfo class that
    # accepts Olsonnames, similar to R's tz= semantics.
    # Try to find the user supplied value in that case.
    # Note that accessing `ZoneInfo.tzname()` is lossy. Eg.
    # doing `ZoneInfo("America/New_York").tzname()` returns "EDT", which is
    # not in R's OlsonNames() database, and also not stable wrt DST status.

    # pytz.zone, round-trips better
    if(is.null(tz))
      tz <- as_r_value(py_get_attr(x$tzinfo, "zone", TRUE))

    # zoneinfo.ZoneInfo(), roundtrip lossy (standardized), but in py stdlib
    if (is.null(tz))
      tz <- as_r_value(py_get_attr(x$tzinfo, "key", TRUE))

    # common to pytz.timezone, ZoneInfo, other subclasses
    if (is.null(tz))
      tryCatch(tz <- as_r_value(x$tzname()), error = identity)
  }

  # TODO: if tzname() raised NotImplemented,
  #   - restore last user facing python exception,
  #   - have a fallback trying to construct a tz string w/ utcoffset().
  .POSIXct(as_r_value(x$timestamp()), tz = tz)
}



# py_to_r.datetime.datetime() calls x$timestamp(). That uses `$` on x, then
# py_to_r_wrapper() and py_to_r() on the Python method it returns.
has_datetime_method <- function(x) {
  has_method <- function(generic, classes)
    any(vapply(classes, function(class)
      !is.null(utils::getS3method(generic, class, optional = TRUE)), NA))
  timestamp <- py_filter_classes(c("python.builtin.builtin_function_or_method",
                                   "python.builtin.object"))
  has_method("$", setdiff(class(x), "python.builtin.object")) ||
    has_method("py_to_r_wrapper", timestamp) || has_method("py_to_r", timestamp)
}

#' @export
r_to_py.Date <- function(x, convert = FALSE) {
  r_convert_date(x, convert)
}

#' @export
py_to_r.datetime.date <- function(x) {
  iso <- as_r_value(x$isoformat())
  as.Date.character(iso)
}


#' @export
py_to_r.collections.OrderedDict <- function(x) {
  keys <- py_dict_get_keys(x)
  py_set_convert(keys, FALSE)

  local_conversion_scope(x, TRUE)
  result <- lapply(seq_len(length(keys)) - 1L, function(i) {
    py_dict_get_item(x, keys[i])
  })

  names(result) <- py_dict_get_keys_as_str(x)
  result
}


#' @export
py_to_r.collections.defaultdict <- function(x) {
  import_builtins()$dict(x)
}


pandas_range_index_classes <- c("pandas.core.indexes.range.RangeIndex",
                                "pandas.indexes.range.RangeIndex",
                                "pandas.RangeIndex")

pandas_index_names <- function(index) {
  if (inherits(index, pandas_range_index_classes)) {
    n <- py_len(index)
    if (!n)
      return(character())

    # Both operations use ALTREP here. `:` stores a compact integer sequence
    # and `as.character()` defers formatting its labels. Let Python format
    # labels outside R's non-missing integer range, including -2^31.
    first <- as_r_value(index[[0L]])
    last <- as_r_value(index[[-1L]])
    if (is.integer(first) && is.integer(last) &&
        isTRUE(abs(as.double(last) - first) == n - 1L))
      return(as.character(first:last))
  }

  bt <- import("builtins")
  as.character(bt$list(index$map(bt$str)))
}

#' @export
py_to_r.pandas.core.series.Series <- function(x) {
  local_conversion_scope(x, FALSE)
  values <- py_convert_pandas_series(x)
  # Dispatch here so R can attach the index to a fresh result without
  # copying it, e.g. for ArrowStringArray.
  if (is_py_object(values))
    values <- py_to_r(values)
  names(values) <- pandas_index_names(py_to_r(x$index))
  values
}

#' @export
py_to_r.pandas.Series <- py_to_r.pandas.core.series.Series

#' @export
py_to_r.pandas.core.categorical.Categorical <- function(x) {
  local_conversion_scope(x, FALSE)
  # Use the same codes and levels as a categorical DataFrame column.
  pd <- import("pandas", convert = FALSE)
  py_convert_pandas_series(pd$Series(x))
}

#' @export
py_to_r.pandas.core.arrays.categorical.Categorical <-
  py_to_r.pandas.core.categorical.Categorical

#' @export
py_to_r.pandas.Categorical <- py_to_r.pandas.core.categorical.Categorical

# Skip scalar conversion only when no custom py_to_r method takes precedence.
pandas_can_format_categories <- function(classes) {
  temporal <- c("datetime.date", "pandas.Period", "pandas._libs.tslibs.period.Period")
  if (!any(classes %in% temporal))
    return(FALSE)

  for (cls in classes) {
    method <- utils::getS3method("py_to_r", cls, optional = TRUE)
    if (!is.null(method))
      return(identical(method, py_to_r.datetime.date) ||
             identical(method, py_to_r.datetime.datetime))
  }
  TRUE # Periods normally have no py_to_r method.
}

# Keep labels supplied by custom methods. Use the original index for Python
# objects and built-in timestamps, whose offsets and subseconds R can lose.
pandas_category_labels <- function(index, values) {
  labels <- function(x) py_to_r(x$astype("str")$to_numpy())
  if (is.null(values) || is_py_object(values))
    return(labels(index))
  if (inherits(values, "POSIXct"))
    values <- as.list(values)
  if (is.object(values))
    return(as.character(values))

  use_index <- function(i) {
    value <- values[[i]]
    if (!inherits(value, "POSIXct"))
      return(is_py_object(value))
    classes <- class(index$values[[i - 1L]])
    "numpy.datetime64" %in% classes || pandas_can_format_categories(classes)
  }
  positions <- which(vapply(values, is.object, logical(1)))
  from_index <- positions[vapply(positions, use_index, logical(1))]
  if (length(from_index))
    values[from_index] <- labels(index$take(as.list(from_index - 1L)))
  # as.character(list(...)) would drop the classes of individual labels.
  values[positions] <- lapply(values[positions], as.character)
  as.character(values)
}

#' @export
py_to_r.pandas.arrays.NumpyExtensionArray <- function(x) {
  py_to_r(x$to_numpy())
}

#' @export
py_to_r.pandas.core.arrays.string_arrow.ArrowStringArray <- function(x) {
  py_convert_arrow_strings(x)
}

#' @export
py_to_r.pandas.arrays.ArrowStringArray <-
  py_to_r.pandas.core.arrays.string_arrow.ArrowStringArray

#' @export
py_to_r.pandas._libs.missing.NAType <- function(x) {
  NA
}

#' @export
py_to_r.pandas._libs.missing.C_NAType <- function(x) {
  NA
}

# NaT is a datetime subclass whose timestamp() raises. The public NaTType
# moved in pandas 3.1, but its _NaT base class has the same name.
#' @export
py_to_r.pandas._libs.tslibs.nattype._NaT <- function(x) {
  NA
}

py_object_shape <- function(object) {
  unlist(as_r_value(object$shape))
}

#' @export
summary.pandas.core.series.Series <- function(object, ...) {
  if (py_is_null_xptr(object) || !py_available())
    str(object)
  else
    object$describe()
}

#' @export
summary.pandas.Series <- summary.pandas.core.series.Series

#' @export
length.pandas.core.series.Series <- function(x) {
  if (py_is_null_xptr(x) || !py_available())
    0L
  else {
    py_object_shape(x)[[1]]
  }
}

#' @export
length.pandas.Series <- length.pandas.core.series.Series

#' @export
dim.pandas.core.series.Series <- function(x) {
  NULL
}

#' @export
dim.pandas.Series <- dim.pandas.core.series.Series

#' @export
r_to_py.data.frame <- function(x, convert = FALSE) {

  # if we don't have pandas, just use default implementation
  if (!py_module_available("pandas"))
    return(r_to_py_impl(x, convert = convert))

  pd <- import("pandas", convert = FALSE)

  # columns are collected in a dict, so repeated names need temporary keys
  # (a missing name becomes "NA")
  labels <- unname(names(x))
  repeated <- anyDuplicated(labels) > 0L ||
    (anyNA(labels) && "NA" %in% labels)
  if (repeated)
    attr(x, "names") <- as.character(seq_along(x))

  # manually convert each column to associated Python vector type
  columns <- r_convert_dataframe(x, convert = convert)

  datetimes <- attr(columns, "object_datetimes")
  if (length(datetimes))
    align_object_datetimes(pd, columns, names(x), datetimes)

  # preserve column order without reindexing and copying the completed frame
  pdf <- pd$DataFrame(columns, columns = as.list(names(x)))
  if (repeated)
    pdf$columns <- as.list(labels)

  # copy over row names if they exist
  rni <- .row_names_info(x, type = 0L)
  if (.row_names_info(x, type = 1L) > 0L) {
    if (length(rni) == 2L && is.na(rni[[1L]]))
      rni <- seq_len(rni[[2L]])
    if (is.integer(rni) && is.null(attributes(rni)) &&
        length(rni) >= 2000L && py_numpy_available()) {
      dim(rni) <- length(rni)
      pdf$index <- pd$Index(r_to_py_impl(rni, convert = FALSE), dtype = "int64")
    } else {
      if (length(rni) == 1L)
        rni <- as.list(rni)
      pdf$index <- rni
    }
  }

  pdf

}

align_object_datetimes <- function(pd, columns, names, positions) {
  # Before pandas 2.1, an object Index can be coerced back to nanoseconds
  # and overflow on conversion to UTC. All versions reject mixing an Index
  # with a dict because the row order is ambiguous.
  values <- lapply(names, function(name) py_get_item(columns, name))
  if (!any(vapply(values, inherits, logical(1), "python.builtin.dict")) &&
      numeric_version(clean_version(as_r_value(pd$`__version__`))) >= "2.1")
    return()

  # Use the labels of any existing Series so our own Series doesn't add rows.
  series <- vapply(values, inherits, logical(1),
                   c("pandas.Series", "pandas.core.series.Series"))
  index <- if (any(series))
    pd$DataFrame(columns, columns = as.list(names[series]), copy = FALSE)$index

  for (i in positions) {
    value <- pd$Series(values[[i]], index = index, dtype = "object")
    py_set_item(columns, names[i], value)
  }
}

#' @export
py_to_r.datatable.Frame <- function(x) {
  # TODO: it would be nice to avoid the extra conversion to pandas
  py_to_r(x$to_pandas())
}

#' @export
py_to_r.pandas.core.frame.DataFrame <- function(x) {
  local_conversion_scope(x, FALSE)

  np <- import("numpy", convert = TRUE)

  df <- lapply(py_convert_pandas_df(x), function(col) {
    if (identical(length(dim(col)), 1L))
      dim(col) <- NULL
    col
  })

  names(df) <- pandas_index_names(x$columns)
  attr(df, "row.names") <- c(NA_integer_, py_to_r(-x$shape[[0L]]))
  class(df) <- "data.frame"

  # Keep the original index even when it can't be used as R row names.
  index <- x$index
  attr(df, "pandas.index") <- index

  if (inherits(index, c("pandas.core.indexes.base.Index",
                        "pandas.indexes.base.Index",
                        "pandas.Index"
                      ))) {

    is_range <- inherits(index, pandas_range_index_classes) &&
      np$issubdtype(index$dtype, np$number)
    if (is_range) {
      # NOTE: `_start` and friends were deprecated with Pandas 0.25.0,
      # with non-private versions preferred for access instead
      if (reticulate::py_has_attr(index, "start"))
      {
        start <- py_to_r(index[["start"]])
        stop  <- py_to_r(index[["stop"]])
        step  <- py_to_r(index[["step"]])
      }
      else
      {
        start <- py_to_r(index[["_start"]])
        stop  <- py_to_r(index[["_stop"]])
        step  <- py_to_r(index[["_step"]])
      }

      # Keep R's compact automatic row names without materializing the index.
      if (start == 0L && stop == nrow(df) && step == 1L)
        return(df)
    }

    converted <- tryCatch(py_to_r(index$values), error = identity)
    if (is_range && is.numeric(converted)) {
      # Preserve the existing one-based adjustment for nondefault ranges.
      converted <- converted + 1
    } else if (inherits(index, c("pandas.core.indexes.datetimes.DatetimeIndex",
                                 "pandas.tseries.index.DatetimeIndex",
                                 "pandas.DatetimeIndex"))) {
      tz <- index[["tz"]]
      if (inherits(tz, c("pytz.tzinfo.BaseTzInfo", "pytz.UTC"))) {
        zone <- tryCatch(py_to_r(tz$zone), error = function(e) NULL)
        if (!is.null(zone) && zone %in% OlsonNames())
          attr(converted, "tzone") <- zone
      }
    }

    # int64 labels arrive as doubles, and as.character(100000) is "1e+05".
    # Check the bounds without allocating two vectors the size of the index.
    # Including zero keeps min() and max() defined for empty indexes.
    if (is.double(converted) && !is.object(converted) &&
        (is_range ||
         isTRUE(tryCatch(py_to_r(index$dtype$kind) %in% c("i", "u"),
                         error = function(e) FALSE))) &&
        isTRUE(min(0, converted) >= -.Machine$integer.max &&
               max(0, converted) <= .Machine$integer.max)) {
      converted <- as.integer(converted)
      # Shifted range labels stay text, so they don't return as other integers.
      if (is_range)
        converted <- as.character(converted)
    }

    if (is.character(converted) || is.numeric(converted) ||
        inherits(converted, "POSIXct")) {
      # Check for missing values before formatting turns NaN into "NaN".
      # make.names = NA uses automatic row names if formatted labels collide.
      if (!anyNA(converted))
        .rowNamesDF(df, make.names = NA) <- converted
    }
  }

  df

}

#' @export
py_to_r.pandas.DataFrame <- py_to_r.pandas.core.frame.DataFrame

#' @export
summary.pandas.core.frame.DataFrame <- summary.pandas.core.series.Series

#' @export
summary.pandas.DataFrame <- summary.pandas.core.frame.DataFrame

#' @export
length.pandas.core.frame.DataFrame <- function(x) {
  if (py_is_null_xptr(x) || !py_available())
    0L
  else {
    py_object_shape(x)[[2]]
  }
}

#' @export
length.pandas.DataFrame <- length.pandas.core.frame.DataFrame

#' @export
dim.pandas.core.frame.DataFrame <- function(x) {
  if (py_is_null_xptr(x) || !py_available())
    NULL
  else
    py_object_shape(x)
}

#' @export
dim.pandas.DataFrame <- dim.pandas.core.frame.DataFrame


# Scipy sparse matrices
#' @importFrom Matrix Matrix

#' @export
dim.scipy.sparse.base.spmatrix <- function(x) {
  if (py_is_null_xptr(x) || !py_available())
    NULL
  else
    py_object_shape(x)
}

#' @export
length.scipy.sparse.base.spmatrix <- function(x) {
  if (py_is_null_xptr(x) || !py_available())
    0L
  else
    prod(py_object_shape(x))
}

#' @export
py_to_r.scipy.sparse.base.spmatrix <- function(x) {
  py_to_r(x$tocsc())
}

#' @importFrom methods as
#' @export
r_to_py.sparseMatrix <- function(x, convert = FALSE) {
  x <- if (package_version(as.vector(getNamespaceVersion("Matrix"))) >= "1.4-2")
    as(as(as(x, "dMatrix"), "generalMatrix"), "CsparseMatrix")
  else
    as(x, "dgCMatrix")
  r_to_py(x, convert = convert)
}

# Conversion between `Matrix::dgCMatrix` and `scipy.sparse.csc.csc_matrix`.
# Scipy CSC Matrix: https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csc_matrix.html

#' @export
r_to_py.dgCMatrix <- function(x, convert = FALSE) {
  # use default implementation if scipy is not available
  if (!py_module_available("scipy"))
    return(r_to_py_impl(x, convert = convert))
  sp <- import("scipy.sparse", convert = FALSE)
  csc_x <- sp$csc_matrix(
    tuple(
      np_array(x@x), # Data array of the matrix
      np_array(x@i), # CSC format index array
      np_array(x@p), # CSC format index pointer array
      convert = FALSE
    ),
    shape = dim(x)
  )
  if (any(dim(x) != dim(csc_x)))
    stop(
      paste(
        "Failed to convert: dimensions of the original Matrix::dgCMatrix ",
        "object (", dim(x), ") and the converted Scipy CSC matrix (",
        dim(csc_x), ") do not match", sep="", collapse=", "))
  csc_x
}

#' @importFrom methods new
#' @export
py_to_r.scipy.sparse.csc.csc_matrix <- function(x) {
  x <- import("rpytools.sparse", convert = FALSE)$prepare_matrix(x)
  new(
    "dgCMatrix",
    i = as.integer(as_r_value(x$indices)),
    p = as.integer(as_r_value(x$indptr)),
    x = as.vector(as_r_value(x$data)),
    Dim = as.integer(dim(x))
  )

}

# Conversion between `Matrix::dgRMatrix` and `scipy.sparse.csr.csr_matrix`.
# Scipy CSR Matrix: https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html

#' @export
r_to_py.dgRMatrix <- function(x, convert = FALSE) {
  # use default implementation if scipy is not available
  if (!py_module_available("scipy"))
    return(r_to_py_impl(x, convert = convert))
  sp <- import("scipy.sparse", convert = FALSE)
  csr_x <- sp$csr_matrix(
    tuple(
      np_array(x@x), # Data array of the matrix
      np_array(x@j), # CSR format index array
      np_array(x@p), # CSR format index pointer array
      convert = FALSE
    ),
    shape = dim(x)
  )
  if (any(dim(x) != dim(csr_x)))
    stop(
      paste(
        "Failed to convert: dimensions of the original Matrix::dgRMatrix ",
        "object (", dim(x), ") and the converted Scipy CSR matrix (",
        dim(csr_x), ") do not match", sep="", collapse=", "))
  csr_x
}

#' @export
py_to_r.scipy.sparse.csr.csr_matrix <- function(x) {
  x <- import("rpytools.sparse", convert = FALSE)$prepare_matrix(x)
  new(
    "dgRMatrix",
    j = as.integer(as_r_value(x$indices)),
    p = as.integer(as_r_value(x$indptr)),
    x = as.vector(as_r_value(x$data)),
    Dim = as.integer(dim(x))
  )

}

# Conversion between `Matrix::dgTMatrix` and `scipy.sparse.coo.coo_matrix`.
# Scipy COO Matrix: https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.coo_matrix.html

#' @export
r_to_py.dgTMatrix <- function(x, convert = FALSE) {
  # use default implementation if scipy is not available
  if (!py_module_available("scipy"))
    return(r_to_py_impl(x, convert = convert))
  sp <- import("scipy.sparse", convert = FALSE)
  coo_x <- sp$coo_matrix(
    tuple(
      np_array(x@x), # Data array of the matrix
      tuple(
        np_array(x@i),
        np_array(x@j),
        convert = FALSE
      ),
      convert = FALSE
    ),
    shape = dim(x)
  )
  if (any(dim(x) != dim(coo_x)))
    stop(
      paste(
        "Failed to convert: dimensions of the original Matrix::dgTMatrix ",
        "object (", dim(x), ") and the converted Scipy COO matrix (",
        dim(coo_x), ") do not match", sep="", collapse=", "))
  coo_x
}

#' @importFrom methods new
#' @export
py_to_r.scipy.sparse.coo.coo_matrix <- function(x) {
  x <- import("rpytools.sparse", convert = FALSE)$prepare_matrix(x)
  new(
    "dgTMatrix",
    i = as.integer(as_r_value(x$row)),
    j = as.integer(as_r_value(x$col)),
    x = as.vector(as_r_value(x$data)),
    Dim = as.integer(dim(x))
  )

}



r_convert_dataframe_column <- function(column, columns, i) {

  pd <- import("pandas", convert = FALSE)
  if (is.factor(column)) {
    # Both representations store category codes; pandas uses -1 for missing.
    codes <- as.integer(column) - 1L
    categories <- levels(column)
    if (anyNA(categories)) {
      # pandas categories can't be missing, unlike levels made by addNA()
      present <- which(!is.na(categories))
      codes <- match(codes, present - 1L) - 1L
      categories <- categories[present]
    }
    codes[is.na(codes)] <- -1L
    categorical <- pd$Categorical$from_codes(
      np_array(codes),
      categories = as.list(categories),
      ordered = inherits(column, "ordered")
    )
    # Older pandas keeps the categorical's potentially read-only code buffer
    # when constructing a DataFrame. pandas 1.3 and newer already copy it.
    if (numeric_version(clean_version(as_r_value(pd$`__version__`))) < "1.3")
      categorical <- categorical$copy()
    categorical
  } else if (is.numeric(column) || is.character(column)) {
    np_array(column)
  } else if (inherits(column, "POSIXt")) {
    tz <- posix_tzone(column)
    seconds <- as.numeric(column)
    values <- numpy_datetime64(seconds, zoned = !is.null(tz))
    if (is.null(values)) {
      if (!is.null(tz)) {
        times <- python_datetimes(seconds, python_timezone(tz), scalar = FALSE)
        # An Index keeps values positional. A Series would align by label.
        attr(columns, "object_datetimes") <- c(attr(columns, "object_datetimes"), i)
        return(pd$Index(times, dtype = "object"))
      }
      # list() keeps NumPy scalars. tolist() would create naive Python
      # datetimes whose timestamp() interprets these UTC counts as local.
      us <- numpy_datetime64(seconds, microseconds = TRUE)
      return(import_builtins(convert = FALSE)$list(us))
    }

    if (is.null(tz))
      values
    else
      pd$DatetimeIndex(values, tz = "UTC")$tz_convert(python_timezone(tz))
  } else {
    value <- r_to_py(column)
    # pandas can't infer the row count from scalars alone.
    if (length(column) == 1L && as_r_value(pd$api$types$is_scalar(value)))
      value <- r_to_py(list(value))
    value
  }

}

# workaround for deprecation of packages in scipy 1.8.0
#' @export
dim.scipy.sparse._base.spmatrix <- dim.scipy.sparse.base.spmatrix
#' @export
length.scipy.sparse._base.spmatrix <- length.scipy.sparse.base.spmatrix
#' @export
py_to_r.scipy.sparse._base.spmatrix <- py_to_r.scipy.sparse.base.spmatrix
#' @export
py_to_r.scipy.sparse._csc.csc_matrix <- py_to_r.scipy.sparse.csc.csc_matrix
#' @export
py_to_r.scipy.sparse._csr.csr_matrix <- py_to_r.scipy.sparse.csr.csr_matrix
#' @export
py_to_r.scipy.sparse._coo.coo_matrix <- py_to_r.scipy.sparse.coo.coo_matrix

# updated locations for scipy 1.11.0
#' @export
dim.scipy.sparse._base._spbase <- dim.scipy.sparse.base.spmatrix
#' @export
length.scipy.sparse._base._spbase <- length.scipy.sparse.base.spmatrix
#' @export
py_to_r.scipy.sparse._matrix.spmatrix <- py_to_r.scipy.sparse.base.spmatrix

#' @export
as.data.frame.polars.dataframe.frame.DataFrame <-
function(x, row.names = NULL, optional = FALSE, ...) {
  py_set_convert(x$to_pandas, TRUE)()
}

# R's default methods pass one-based row indices to Python.
# Polars accepts signed integers and handles negative counts itself.
polars_row_count <- function(x, n) {
  if (is.logical(n))
    n <- as.integer(n)
  stopifnot(is_scalar_integerish(n), !is.na(n))
  if (is.infinite(n))
    n <- if (n > 0) py_len(x) else 0L
  if (abs(n) <= .Machine$integer.max) as.integer(n) else py_int(n)
}

#' @export
head.polars.dataframe.frame.DataFrame <- function(x, n = 6L, ...) {
  x$head(polars_row_count(x, n))
}

#' @export
tail.polars.dataframe.frame.DataFrame <- function(x, n = 6L, ...) {
  x$tail(polars_row_count(x, n))
}
