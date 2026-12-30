# Calling Python from R

## Overview

The **reticulate** package provides an R interface to Python modules,
classes, and functions. For example, this code imports the Python `os`
module and calls some functions within it:

``` r

library(reticulate)
os <- import("os")
os$listdir(".")
```

     [1] ".git"             ".gitignore"       ".Rbuildignore"    ".RData"          
     [5] ".Rhistory"        ".Rproj.user"      ".travis.yml"      "appveyor.yml"    
     [9] "DESCRIPTION"      "docs"             "external"         "index.html"      
    [13] "index.Rmd"        "inst"             "issues"           "LICENSE"         
    [17] "man"              "NAMESPACE"        "NEWS.md"          "pkgdown"         
    [21] "R"                "README.md"        "reticulate.Rproj" "src"             
    [25] "tests"            "vignettes"      

Functions and other data within Python modules and classes can be
accessed via the `$` operator (analogous to the way you would interact
with an R list, environment, or reference class).

The **reticulate** package requires Python 3 or newer. Integration with
NumPy is optional and requires NumPy \>= 1.6.

## Python Version

By default, reticulate uses the version of Python found on your `PATH`
(i.e. `Sys.which("python")`). The
[`use_python()`](https://rstudio.github.io/reticulate/dev/reference/use_python.md)
function enables you to specify an alternate version, for example:

``` r

library(reticulate)
use_python("/usr/local/bin/python")
```

The
[`use_virtualenv()`](https://rstudio.github.io/reticulate/dev/reference/use_python.md)
and
[`use_condaenv()`](https://rstudio.github.io/reticulate/dev/reference/use_python.md)
functions enable you to specify versions of Python in virtual or conda
environments, for example:

``` r

library(reticulate)
use_virtualenv("myenv")
```

See the article on [Python Version
Configuration](https://rstudio.github.io/reticulate/dev/articles/versions.md)
for additional details.

## Python Packages

You can install any required Python packages using standard shell tools
like `pip` and `conda`. Alternately, reticulate includes a set of
functions for managing and installing packages within virtualenvs and
Conda environments. See the article on [Installing Python
Packages](https://rstudio.github.io/reticulate/articles/python_packages.html)
for additional details.

## Type Conversions

When calling into Python, R data types are automatically converted to
their equivalent Python types. When values are returned from Python to R
they are converted back to R types. Types are converted as follows:

| R | Python | Examples |
|----|----|----|
| Single-element atomic vector | Scalar | `1`, `1L`, `TRUE`, `"foo"` |
| Multi-element atomic vector | List | `c(1.0, 2.0, 3.0)`, `c(1L, 2L, 3L)` |
| Unnamed list | List | `list(42L)`, `list(1L, 2L)`, `list(1L, TRUE, "foo")` |
| Explicit tuple | Tuple | `tuple(list(1L, TRUE, "foo"))` |
| Named list | Dict | `list(a = 1L, b = 2.0)`, `dict(x = x_data)` |
| Matrix/Array | NumPy ndarray | `matrix(c(1,2,3,4), nrow = 2, ncol = 2)` |
| Data Frame | Pandas DataFrame | `data.frame(x = c(1,2,3), y = c("a", "b", "c"))` |
| Function | Python function | `function(x) x + 1` |
| Raw | Python bytearray | `as.raw(c(1:10))` |
| NULL, TRUE, FALSE | None, True, False | `NULL`, `TRUE`, `FALSE` |

If a Python object of a custom class is returned then an R reference to
that object is returned. You can call methods and access properties of
the object just as if it was an instance of an R reference class.

## Importing Modules

The
[`import()`](https://rstudio.github.io/reticulate/dev/reference/import.md)
function can be used to import any Python module. For example:

``` r

difflib <- import("difflib")
difflib$ndiff(foo, bar)

filecmp <- import("filecmp")
filecmp$cmp(dir1, dir2)
```

The
[`import_main()`](https://rstudio.github.io/reticulate/dev/reference/import.md)
and
[`import_builtins()`](https://rstudio.github.io/reticulate/dev/reference/import.md)
functions give you access to the main module where code is executed by
default and the collection of built in Python functions. For example:

``` r

main <- import_main()

builtins <- import_builtins()
builtins$print('foo')
```

The main module is generally useful if you have executed Python code
from a file or string and want to get access to its results (see the
section below for more details).

## Sourcing Scripts

The
[`source_python()`](https://rstudio.github.io/reticulate/dev/reference/source_python.md)
function will source a Python script and make the objects it creates
available within an R environment (by default the calling environment).
For example, consider the following Python script:

``` python
def add(x, y):
  return x + y
```

We source it using the
[`source_python()`](https://rstudio.github.io/reticulate/dev/reference/source_python.md)
function and then can call the `add()` function directly from R:

``` r

source_python('add.py')
add(5, 10)
```

    [1] 15

## Executing Code

You can execute Python code within the main module using the
`py_run_file` and `py_run_string` functions. You can then access any
objects created using the `py` object exported by reticulate:

``` r

library(reticulate)

py_run_file("script.py")

py_run_string("x = 10")

# access the python main module via the 'py' object
py$x
```

## Object Conversion

By default when Python objects are returned to R they are converted to
their equivalent R types. However, if you’d rather make conversion from
Python to R explicit and deal in native Python objects by default you
can pass `convert = FALSE` to the `import` function. In this case Python
to R conversion will be disabled for the module returned from `import`.
For example:

``` r

# import numpy and specify no automatic Python to R conversion
np <- import("numpy", convert = FALSE)

# do some array manipulations with NumPy
a <- np$array(c(1:4))
sum <- a$cumsum()

# convert to R explicitly at the end
py_to_r(sum)
```

As illustrated above, if you need access to an R object at end of your
computations you can call the
[`py_to_r()`](https://rstudio.github.io/reticulate/dev/reference/r-py-conversion.md)
function explicitly.

## Getting Help

You can print documentation on any Python object using the
[`py_help()`](https://rstudio.github.io/reticulate/dev/reference/py_help.md)
function. For example:

``` r

os <- import("os")
py_help(os$chdir)
```

## Lists, Tuples, and Dictionaries

The automatic conversion of R types to Python types works well in most
cases, but occasionally you will need to be more explicit on the R side
to provide Python the type it expects.

For example, if a Python API requires a list and you pass a single
element R vector it will be converted to a Python scalar. To overcome
this simply use the R `list` function explicitly:

``` r

foo$bar(indexes = list(42L))
```

If a Python API requires a tuple, pass the elements or an existing R
list to
[`tuple()`](https://rstudio.github.io/reticulate/dev/reference/tuple.md).
Both calls below create the same Python tuple.

``` r

tuple("a", "b", "c")
tuple(list("a", "b", "c"))
```

Named R lists become Python dictionaries. You can also create a Python
dictionary with
[`dict()`](https://rstudio.github.io/reticulate/dev/reference/dict.md).

``` r

dict(foo = "bar", index = 42L)
```

This might be useful if you need to pass a dictionary that uses a more
complex object (as opposed to a string) as its key.

### Attributes and items

For a Python object in R, `x$name` reads the Python attribute `x.name`.
The default methods for `x["name"]` and `x[["name"]]` look for the item
`x["name"]` first when the object supports item lookup. If that fails,
they also look for an attribute with that name.

For example, a pandas DataFrame can have a column named `pop` and a
method with the same name. Use `convert = FALSE` to keep the DataFrame
in Python.

``` r

pd <- import("pandas", convert = FALSE)
df <- pd$DataFrame(list(pop = c(1L, 2L)))
df$pop         # the method
df[["pop"]]    # the column
```

Python dictionaries have their own methods. With `$`, a dictionary looks
for an attribute first and then a key. Both `[` and `[[` look up keys
only.

``` r

d <- r_to_py(list(items = 42L, value = 9L))
d$value        # the value at the key "value"
d$items        # the method
d[["items"]]   # the value at the key "items"
```

### Dates and datetimes

Python lists of `datetime.date` objects convert to R `Date` vectors.
Lists of `datetime.datetime` objects convert to `POSIXct` vectors if all
the datetimes are naive or share a time zone and convert to the same R
`tzone`. The same rules apply to NumPy object arrays, which keep their
dimensions, and to pandas object columns.

Reticulate compares time zones by their `zoneinfo` or `pytz`
identifiers. This lets dates in `America/New_York` span a
daylight-saving change. Without an identifier, the `tzinfo` objects must
have the same type and compare equal in Python. Mixing representations
such as `ZoneInfo("UTC")` and `datetime.timezone.utc` keeps the result
as a list.

`None`, `NaN`, `pandas.NA`, and `pandas.NaT` become `NA` in these
vectors. On its own, `pandas.NaT` converts to a logical `NA`, just like
`pandas.NA`. At least one non-missing value is needed to infer the type.
For example, `[None, None]` still converts to `list(NULL, NULL)`. Mixing
dates and datetimes or datetimes with different time zones also gives a
list.

## Numeric Types and Indexes

R and Python have different default numeric types. If you write `42` in
R it is considered a floating point number whereas `42` in Python is
considered an integer.

This means that when a Python API expects an integer, you need to be
sure to use the `L` suffix within R. For example, if the `foo` function
requires an integer as its `index` argument you would do this:

``` r

foo$bar(index = 42L)
```

Python sequences start at index zero. Once converted to an R list, the
first element is at index one.

``` r

items <- r_to_py(list("a", 2L))
items[[0]]            # first element of the Python list
py_to_r(items)[[1]]   # first element after conversion to R
```

The default bracket methods pass whole numbers such as `0` to Python as
integers. When passing an index as a function argument, use `0L`.

## Arrays

R matrices and arrays are converted automatically to and from
[NumPy](https://numpy.org/) arrays.

When converting from R to NumPy, the NumPy array is mapped directly to
the underlying memory of the R array (no copy is made). In this case,
the NumPy array uses a column-based in memory layout that is compatible
with R (i.e. Fortran style rather than C style). When converting from
NumPy to R, R receives a column-ordered copy of the NumPy array.

You can also manually convert R arrays to NumPy using the
[`np_array()`](https://rstudio.github.io/reticulate/dev/reference/np_array.md)
function. For example, you might do this if you needed to create a NumPy
array with C rather than Fortran style in-memory layout (for higher
performance in row-oriented computations) or if you wanted to control
the data type of the NumPy array more explicitly. Here are some example
uses of
[`np_array()`](https://rstudio.github.io/reticulate/dev/reference/np_array.md):

``` r

a <- np_array(c(1:8), dtype = "float16")
a <- np_array(c(1:8), order = "C")
```

Reasoning about arrays which use distinct in-memory orders can be
tricky. The [Arrays in R and
Python](https://rstudio.github.io/reticulate/dev/articles/arrays.md)
article provides additional details.

Also, always remember that when calling NumPy methods array indices are
0 rather than 1 based and require the `L` suffix to indicate they are
integers.

## Data Frames

R data frames can be automatically converted to and from
[Pandas](https://pandas.pydata.org/) DataFrames. By default, columns are
converted using the same rules governing R array \<-\> NumPy array
conversion, but a couple extensions are provided:

| R      | Python                                        |
|--------|-----------------------------------------------|
| Factor | Categorical Variable                          |
| POSIXt | Pandas datetimes, with the R time zone if set |

When creating `POSIXt` columns in R, use an IANA time zone such as
`America/New_York` or `Etc/GMT-3` (three hours ahead of UTC). For
datetimes from Python, reticulate recognizes fixed-offset labels such as
`UTC+03:00` on the return trip. R can interpret the sign of these labels
in the opposite direction. A display abbreviation such as `EDT` may not
identify a time zone.

Columns normally use nanosecond precision. If any date falls outside the
range of `datetime64[ns]`, the whole column uses microsecond precision.
Zoned columns reserve one day at either end of that range so that both
UTC and local time fit. Outside this narrower range, pandas receives an
`object` column of Python datetimes. The pandas `.dt` accessor is
unavailable for these columns. Unzoned `POSIXct` vectors converted
directly to NumPy also use microseconds for dates outside the nanosecond
range.

Explicit row names in an R data frame become the index of the pandas
DataFrame. When converting a pandas DataFrame to R, reticulate uses R’s
compact automatic row names for the default pandas index. For other
indexes, reticulate uses character, numeric, or `POSIXct` labels as row
names when possible. If any labels are missing or become duplicates when
formatted as row names, reticulate silently keeps the automatic row
names.

The original pandas index is available in the `pandas.index` attribute.
For example, this copies repeated string labels into an `id` column in
the converted data frame `df`.

``` r

index <- attr(df, "pandas.index")
df$id <- as.character(py_to_r(index$values))
```

Pandas datetime columns convert to `POSIXct`, and timedelta columns
convert to `difftime` in seconds. Missing temporal values become `NA`.
These conversions also apply to standalone pandas Series.

For pandas timestamps,
[`py_to_r()`](https://rstudio.github.io/reticulate/dev/reference/r-py-conversion.md)
sets the R `tzone` attribute from a `zoneinfo` or `pytz` identifier,
`datetime.timezone.utc`, or a named Arrow time zone. Naive timestamps
and numeric offsets such as `+03:00` leave `tzone` unset.

Pandas categoricals convert to R factors. For timestamp categories,
[`py_to_r()`](https://rstudio.github.io/reticulate/dev/reference/r-py-conversion.md)
uses the UTC offsets supplied by pandas. Before pandas 2.0.0, converting
a `DatetimeIndex` with a `zoneinfo` or `dateutil` time zone to
`dtype=object` could give both occurrences of a repeated hour the same
offset when daylight saving time ends. This can produce an incorrect
factor label or a duplicate-level error if both occurrences are present.
On these versions, keep the original `DatetimeIndex` as the categories.

Converting Arrow-backed dates, timestamps, and durations in pandas
columns and standalone Series requires pandas 2.0 or later. Arrow
`date32` and `date64` values convert to `Date`, timestamps to `POSIXct`,
and durations to `difftime` in seconds.

Sparse columns in data frames remain Python `SparseArray` objects.

Pandas periods represent intervals with a frequency, such as a month or
a quarter. They convert to list columns containing Python `Period`
objects, with `NA` for missing periods, preserving the interval and its
frequency. To use labels or dates in R, choose the representation in
pandas before conversion:

``` r

# x is a pandas Series with a period dtype
py_to_r(x$astype("str"))                     # labels, such as "2020-01"
py_to_r(x$dt$to_timestamp(how = "start"))     # interval starts
py_to_r(x$dt$to_timestamp(how = "end"))       # interval ends
```

### Using Pandas nullable data types

Pandas has experimental support for nullable data types. Those data
types have built-in support for missing values, represented by `pd.NA`
and using them allows us to better represent R `NA` values.

Users can opt-in to use Pandas nullable data types instead of numpy
arrays by setting the `reticulate.pandas_use_nullable_dtypes` to `TRUE`.
For example:

``` r

df <- data.frame(
  int = c(NA, 1:4),
  num = c(NA, rnorm(4)),
  lgl = c(NA, rep(c(TRUE, FALSE), 2)),
  string = c(NA, letters[1:4])
)
options(reticulate.pandas_use_nullable_data_types = TRUE)
r_to_py(df)
#>     int       num    lgl string
#> 0  <NA>      <NA>   <NA>   <NA>
#> 1     1 -0.697855   True      a
#> 2     2 -0.253042  False      b
#> 3     3  0.385421   True      c
#> 4     4  0.519933  False      d
```

## Sparse Matrices

Sparse matrices created by [Matrix R
package](https://CRAN.R-project.org/package=Matrix) can be converted
[Scipy CSC
matrix](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csc_matrix.html),
and vice versa. This is often useful when you want to pass sparse
matrices to Python functions that accepts Scipy CSC matrix to take
advantage of this format, such as efficient column slicing and fast
matrix vector products.

For example, we first create a sparse matrix using
[`Matrix::sparseMatrix()`](https://rdrr.io/pkg/Matrix/man/sparseMatrix.html):

    library(Matrix)
    N <- 5
    dgc_matrix <- sparseMatrix(
      i = sample(N, N),
      j = sample(N, N),
      x = runif(N),
      dims = c(N, N))

The sparse matrix looks like this:

    > dgc_matrix
    5 x 5 sparse Matrix of class "dgCMatrix"
                                                            
    [1,] 0.2264952 .          .          .         .        
    [2,] .         .          .          .         0.3927282
    [3,] .         .          .          0.9215908 .        
    [4,] .         .          0.01777771 .         .        
    [5,] .         0.05885743 .          .         . 

Let’s convert it to Scipy CSC matrix using
[`r_to_py()`](https://rstudio.github.io/reticulate/dev/reference/r-py-conversion.md):

    > csc_matrix <- r_to_py(x)
    > csc_matrix
      (0, 0)    0.226495201467
      (4, 1)    0.0588574311696
      (3, 2)    0.0177777127828
      (2, 3)    0.921590822982
      (1, 4)    0.392728160601

Note that the right-hand side contains the non-zero entries of the
matrix while the left-hand side represents their locations in the
matrix.

We can also use
[`py_to_r()`](https://rstudio.github.io/reticulate/dev/reference/r-py-conversion.md)
to convert the CSC matrix back to `Matrix::dgCMatrix` representation
that can then be manipulated easily in R which is the same as the
original sparse matrix that we created earlier using
[`Matrix::sparseMatrix()`](https://rdrr.io/pkg/Matrix/man/sparseMatrix.html):

    > py_to_r(csc_matrix)
    5 x 5 sparse Matrix of class "dgCMatrix"
                                                            
    [1,] 0.2264952 .          .          .         .        
    [2,] .         .          .          .         0.3927282
    [3,] .         .          .          0.9215908 .        
    [4,] .         .          0.01777771 .         .        
    [5,] .         0.05885743 .          .         .        

## With Contexts

The R `with` generic function can be used to interact with Python
context manager objects (in Python you use the `with` keyword to do the
same). For example:

``` r

py <- import_builtins()
with(py$open("output.txt", "w") %as% file, {
  file$write("Hello, there!")
})
```

This example opens a file and ensures that it is automatically closed at
the end of the with block. Note the use of the `%as%` operator to alias
the object created by the context manager.

## Iterators

If a Python API returns an iterator or a generator, you can interact
with it using the
[`iterate()`](https://rstudio.github.io/reticulate/dev/reference/iterate.md)
function. The
[`iterate()`](https://rstudio.github.io/reticulate/dev/reference/iterate.md)
function can be used to apply an R function to each item yielded by the
iterator:

``` r

iterate(iter, print)
```

If you don’t pass a function to `iterate` the results will be collected
into an R vector:

``` r

results <- iterate(iter)
```

Note that the `Iterators` will be drained of their values by
[`iterate()`](https://rstudio.github.io/reticulate/dev/reference/iterate.md):

``` r

a <- iterate(iter) # results are not empty
b <- iterate(iter) # results are empty since items have already been drained
```

### Element Level Iteration

You can also iterate on an element-by-element basis using the
[`iter_next()`](https://rstudio.github.io/reticulate/dev/reference/iterate.md)
function. For example:

``` r

while (TRUE) {
  item <- iter_next(iter)
  if (is.null(item))
    break
}
```

By default
[`iter_next()`](https://rstudio.github.io/reticulate/dev/reference/iterate.md)
will return `NULL` when the iteration is complete but you can provide a
custom `completed` value it will be returned instead. For example:

``` r

while (TRUE) {
  item <- iter_next(iter, completed = NA)
  if (is.na(item))
    break
}
```

Note that some iterators/generators in Python are infinite. In that case
the caller will need custom logic to determine when to terminate the
loop.

### Generators

Python [generators](https://wiki.python.org/moin/Generators) are
functions that implement the Python iterator protocol. Similarly, the
reticulate `generator()` function enables you to create a Python
iterator from an R function.

In Python, generators produce values using the `yield` keyword. In R,
values are simply returned from the function. One benefit of the `yield`
keyword is that it enables successive iterations to use the state of
previous iterations. In R, this can be done by returning a function that
mutates its enclosing environment via the \<\<- operator. For example:

``` r

# define a generator function
sequence_generator <-function(start) {
  value <- start
  function() {
    value <<- value + 1
    value
  }
}

# convert the function to a python iterator
iter <- py_iterator(sequence_generator(10))
```

If you want to indicate the end of the iteration, return `NULL` from the
function:

``` r

sequence_generator <-function(start) {
  value <- start
  function() {
    value <<- value + 1
    if (value < 100)
      value
    else
      NULL
  }
}
```

Note that you can change the value that indicates the end of the
iteration using the `completed` parameter
(e.g. `py_iterator(func, completed = NA)`).

## Functions

### Signatures

By default R functions are converted to Python with a generic signature
(`function(...)`), where there’s neither keyword argument nor default
values for arguments.

For example, below we apply
[`r_to_py()`](https://rstudio.github.io/reticulate/dev/reference/r-py-conversion.md)
to an R function and then we use [inspect Python
module](https://docs.python.org/3/library/inspect.html) to get the
converted function’s argument spec. You can see that the signature of
the wrapped function looks different than the original R function’s
signature.

``` r
> inspect <- import("inspect")
> converted_func <- r_to_py(function(a, b = 1.5) {})
> inspect$getargspec(converted_func)
ArgSpec(args=[], varargs='args', keywords='kwargs', defaults=None)
```

This default conversion typically works fine, however some Python
libraries have strict checking on the function signatures of user
provided callbacks. In these cases the generic `function(...)` signature
will fail this checking.

For these cases you can use
[`py_func()`](https://rstudio.github.io/reticulate/dev/reference/py_func.md)
to wrap the R function so that the wrapped function has exactly the same
signature as that of the original R function, e.g. one argument `a`
without default value and another argument `b` with default value 1.5.

``` r
> wrapped_func <- py_func(function(a, b = 1.5) {})
> inspect$getargspec(wrapped_func)
ArgSpec(args=['a', 'b'], varargs=None, keywords=None, defaults=(1.5,))
```

Note that the signature of the R function must not contain esoteric
Python-incompatible constructs. For example, we cannot have R function
with signature like `function(a = 1, b)` since Python function requires
that arguments without default values appear before arguments with
default values.

### Background Threads

In some cases Python libraries will invoke callbacks on a Python
background thread. Since R code must run on the main thread, this won’t
work by default when you pass an R function as a callback.

To work around this, you can use
[`py_main_thread_func()`](https://rstudio.github.io/reticulate/dev/reference/py_main_thread_func.md),
which will provide a special wrapper for your R function that ensures it
will only be called on the main thread.

## Advanced

There are several more advanced functions available that are useful
principally when creating high level R interfaces for Python libraries.

### Python Objects

Typically interacting with Python objects from R involves using the `$`
operator to access whatever properties for functions of the object you
need. When using the `$`, Python objects are automatically converted to
their R equivalents when possible. The following functions enable you to
interact with Python objects at a lower level (e.g. no conversion to R
is done unless you explicitly call the `py_to_r` function):

| Function | Description |
|----|----|
| [`py_has_attr()`](https://rstudio.github.io/reticulate/dev/reference/py_has_attr.md) | Check if an object has a specified attribute. |
| [`py_get_attr()`](https://rstudio.github.io/reticulate/dev/reference/py_get_attr.md) | Get an attribute of a Python object. |
| [`py_set_attr()`](https://rstudio.github.io/reticulate/dev/reference/py_set_attr.md) | Set an attribute of a Python object. |
| [`py_list_attributes()`](https://rstudio.github.io/reticulate/dev/reference/py_list_attributes.md) | List all attributes of a Python object. |
| [`py_len()`](https://rstudio.github.io/reticulate/dev/reference/py_len.md) | Length of Python object. |
| [`py_call()`](https://rstudio.github.io/reticulate/dev/reference/py_call.md) | Call a Python callable object with the specified arguments. |
| [`py_to_r()`](https://rstudio.github.io/reticulate/dev/reference/r-py-conversion.md) | Convert a Python object to its R equivalent |
| [`r_to_py()`](https://rstudio.github.io/reticulate/dev/reference/r-py-conversion.md) | Convert an R object to its Python equivalent |

### Pickle

You can save and load Python objects (via pickle) using the
`py_save_object` and `py_load_object` functions:

| Function | Description |
|----|----|
| [`py_save_object()`](https://rstudio.github.io/reticulate/dev/reference/py_save_object.md) | Save a Python object to a file with pickle. |
| [`py_load_object()`](https://rstudio.github.io/reticulate/dev/reference/py_save_object.md) | Load a previously saved Python object from a file. |

### Configuration

The following functions enable you to query for information about the
Python configuration available on the current system.

| Function | Description |
|----|----|
| [`py_available()`](https://rstudio.github.io/reticulate/dev/reference/py_available.md) | Check whether a Python interface is available on this system. |
| [`py_numpy_available()`](https://rstudio.github.io/reticulate/dev/reference/py_available.md) | Check whether the R interface to NumPy is available (requires NumPy \>= 1.6) |
| [`py_module_available()`](https://rstudio.github.io/reticulate/dev/reference/py_module_available.md) | Check whether a Python module is available on this system. |
| [`py_config()`](https://rstudio.github.io/reticulate/dev/reference/py_config.md) | Get information on the location and version of Python in use. |

### Output Control

These functions enable you to capture or suppress output from Python:

| Function | Description |
|----|----|
| [`py_capture_output()`](https://rstudio.github.io/reticulate/dev/reference/py_capture_output.md) | Capture Python output for the specified expression and return it as an R character vector. |
| [`py_suppress_warnings()`](https://rstudio.github.io/reticulate/dev/reference/py_suppress_warnings.md) | Execute the specified expression, suppressing the display Python warnings. |

### Miscellaneous

The functions provide miscellaneous other lower-level capabilities:

| Function | Description |
|----|----|
| [`py_set_seed()`](https://rstudio.github.io/reticulate/dev/reference/py_set_seed.md) | Set Python and NumPy random seeds. |
| [`py_unicode()`](https://rstudio.github.io/reticulate/dev/reference/py_unicode.md) | Convert a string to a Python unicode object. |
| [`py_str()`](https://rstudio.github.io/reticulate/dev/reference/py_str.md), [`py_repr()`](https://rstudio.github.io/reticulate/dev/reference/py_str.md) | Get the string representation of Python object. |
| [`py_id()`](https://rstudio.github.io/reticulate/dev/reference/py_id.md) | Get a unique identifier for a Python object |
| [`py_is_null_xptr()`](https://rstudio.github.io/reticulate/dev/reference/py_is_null_xptr.md) | Check whether a Python object is a null externalptr. |
| [`py_validate_xptr()`](https://rstudio.github.io/reticulate/dev/reference/py_is_null_xptr.md) | Check whether a Python object is a null externalptr and throw an error if it is. |

## Learning More

The following articles cover additional aspects of using **reticulate**:

- [R Markdown Python
  Engine](https://rstudio.github.io/reticulate/dev/articles/r_markdown.md)

- [Python Version
  Configuration](https://rstudio.github.io/reticulate/dev/articles/versions.md)

- [Installing Python
  Packages](https://rstudio.github.io/reticulate/dev/articles/python_packages.md)

- [Using reticulate in an R
  Package](https://rstudio.github.io/reticulate/dev/articles/package.md)

- [Arrays in R and
  Python](https://rstudio.github.io/reticulate/dev/articles/arrays.md)
