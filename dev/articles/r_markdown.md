# R Markdown Python Engine

## Overview

The **reticulate** package includes a Python engine for [R
Markdown](https://rmarkdown.rstudio.com/) that enables easy
interoperability between Python and R chunks.

Python chunks behave very similar to R chunks (including graphical
output from matplotlib) and the two languages have full access each
other’s objects. Built in conversion for many Python object types is
provided, including [NumPy](https://numpy.org/) arrays and
[Pandas](https://pandas.pydata.org/) data frames.

If you are using knitr version 1.18 or higher, then the reticulate
Python engine will be enabled by default whenever reticulate is
installed and no further setup is required. If you are running an
earlier version of knitr or want to disable the use of the reticulate
engine see the [Engine Setup](#engine-setup) section below.

## Python Version

By default, reticulate uses the version of Python found on your `PATH`
(i.e. `Sys.which("python")`). If you want to use an alternate version
you should add one of the
[`use_python()`](https://rstudio.github.io/reticulate/dev/reference/use_python.md)
family of functions to your R Markdown setup chunk, for example:

![](images/python_version.png)

See the article on [Python Version
Configuration](https://rstudio.github.io/reticulate/dev/articles/versions.md)
for additional details on configuring Python versions (including the use
of conda or virtualenv environments).

## Python Chunks

Python code chunks work exactly like R code chunks: Python code is
executed and any print or graphical (matplotlib) output is included
within the document.

Python chunks all execute within a single Python session so have access
to all objects created in previous chunks. Chunk options like `echo`,
`include`, etc. all work as expected.

Here’s an R Markdown document that demonstrates this:

![](images/python_chunks.png)

[RStudio
v1.2](https://docs.posit.co/ide/user/#rstudio-ide-oss-downloads) or
greater for reticulate IDE support.

## Caching Python chunks

Suppose one chunk reads a large file and another summarizes it. By
default, `cache = TRUE` saves only the first chunk’s output. To reuse
the data frame in a fresh session, enable Python variable caching in an
uncached R setup chunk. This requires knitr 1.39 or later.

**Only enable this for caches you trust.** Saving objects can run their
serialization methods. On a cache hit, reticulate can start Python,
import modules and execute arbitrary code while restoring objects, even
if no later chunk uses them. Cached objects can contain sensitive data
that the report never displays. Use a private cache directory, keep it
out of version control and avoid sharing it with untrusted jobs.

This example uses a managed Python environment. If you use an existing
environment, install dill and pandas there and omit the
[`py_require()`](https://rstudio.github.io/reticulate/dev/reference/py_require.md)
call.

```` markdown
```{r setup, cache=FALSE, include=FALSE}
knitr::opts_knit$set(reticulate.cache = TRUE)
reticulate::py_require(c("dill>=0.3.6", "pandas"))
```

```{python read, cache=TRUE, cache.extra=file.mtime("sales.csv")}
import pandas as pd
sales = pd.read_csv("sales.csv")
```

```{python}
print(sales.groupby("region")["amount"].sum())
```
````

Here `cache.extra` tells knitr to run the first Python chunk again when
the file’s modification time changes. Otherwise knitr restores `pd` and
`sales` from the cache. If you previously cached only the output, set
`cache.rebuild = TRUE` on the Python chunk for one render.

With variable caching enabled, reticulate saves new or rebound globals
and names from top-level assignments and imports. If a later cached
chunk modifies `sales` in place, for example with
`sales["tax"] = sales["amount"] * 0.05`, use `cache.vars = "sales"` on
that chunk. This replaces automatic selection. If the chunk also creates
`total` and you need both, use `cache.vars = c("sales", "total")`.

See
[`?reticulate::cache_eng_python`](https://rstudio.github.io/reticulate/dev/reference/cache_eng_python.md)
for details and limitations.

## Calling Python from R

All objects created within Python chunks are available to R using the
`py` object exported by the reticulate package. For example, the
following code demonstrates reading and filtering a CSV file using
Pandas then plotting the resulting data frame using ggplot2:

![](images/rmarkdown_engine_zoomed.png)

See the [Calling Python from
R](https://rstudio.github.io/reticulate/dev/articles/calling_python.md)
article for additional details on how to interact with Python types from
within R

## Calling R from Python

You can analogously access R objects within Python chunks via the `r`
object. For example:

![](images/r_from_python.png)

## Engine Setup

If you are using a version of knitr prior to 1.18 then add this code to
your setup chunk to enable the reticulate Python engine:

![](images/reticulate_enable.png)

If you do not wish to use the reticulate Python engine then set the
`python.reticulate` chunk option to `FALSE`:

![](images/reticulate_disable.png)
