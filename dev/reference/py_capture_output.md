# Capture and return Python output

Capture and return Python output

## Usage

``` r
py_capture_output(expr, type = c("stdout", "stderr"))
```

## Arguments

- expr:

  Expression whose Python output to capture.

- type:

  Streams to capture. Omit this argument to capture both `"stdout"` and
  `"stderr"`. Passing `NULL` explicitly selects `"stdout"` only,
  following [`match.arg()`](https://rdrr.io/r/base/match.arg.html).

## Value

Character vector with output
