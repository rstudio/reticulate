# Support for options(reticulate.int64_as_bit64 = TRUE).

# Called from C++ before returning an integer64 vector, so that the result
# prints and computes as one. Returns the error for C++ to signal, if any.
bit64_load_error <- function() {
  if (isNamespaceLoaded("bit64") || requireNamespace("bit64", quietly = TRUE))
    return(NULL)
  message <- paste("Converting 64-bit integers with",
                   "`options(reticulate.int64_as_bit64 = TRUE)` requires the `bit64` package.")
  structure(class = c("reticulate_bit64_error", "error", "condition"),
            list(message = message, call = NULL))
}

# Row names for a pandas int64 index. Labels above 2^53 can collide as
# doubles, so format them exactly. Python formats shifted range labels, which
# can exceed 2^63 - 1, and -2^63, which integer64 reads as NA. Keep integer
# row names for labels that fit, as for other integer indexes.
pandas_int64_row_names <- function(index, values, is_range) {
  if (is_py_object(values)) {
    # Nullable Int64 and int64[pyarrow] indexes keep their Python arrays.
    if (!isTRUE(getOption("reticulate.int64_as_bit64")) ||
        !as_r_value(index$dtype$name) %in% c("Int64", "int64[pyarrow]"))
      return(values)
    values <- py_to_r(index$to_frame(index = FALSE))[[1L]]
  }
  if (is_range)
    return(pandas_index_names(index$astype("O") + 1L))
  if (anyNA(values) && !as_r_value(index$hasnans))
    return(pandas_index_names(index))
  labels <- as.character(values)
  small <- suppressWarnings(as.integer(labels))
  if (anyNA(small)) labels else small
}
