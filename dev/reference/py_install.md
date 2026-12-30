# Install Python packages

Install Python packages into a virtual environment or Conda environment.

## Usage

``` r
py_install(
  packages,
  envname = NULL,
  method = c("auto", "virtualenv", "conda"),
  conda = "auto",
  python_version = NULL,
  pip = FALSE,
  ...,
  pip_ignore_installed = ignore_installed,
  ignore_installed = FALSE
)
```

## Arguments

- packages:

  A vector of Python packages to install.

- envname:

  The name or path of the target environment. When `NULL` (the default),
  `py_install()` uses the selected Python interpreter's virtualenv or
  Conda environment. If there isn't one, it uses the environment named
  by `RETICULATE_PYTHON_ENV`, or `r-reticulate` if that variable is
  unset.

- method:

  Installation method. With `"auto"`, reticulate checks for an existing
  virtualenv or Conda environment before choosing a method to create a
  new one. If `envname` is `NULL` and the selected interpreter belongs
  to an environment, its type overrides `method`.

- conda:

  The path to a `conda` executable. Use `"auto"` to allow `reticulate`
  to automatically find an appropriate `conda` binary. See **Finding
  Conda** and
  [`conda_binary()`](https://rstudio.github.io/reticulate/dev/reference/conda-tools.md)
  for more details.

- python_version:

  The requested Python version. For virtualenvs, this applies only when
  creating a new environment.

- pip:

  Boolean; use `pip` for package installation? This is only relevant
  when Conda environments are used, as otherwise packages will be
  installed from the Conda repositories.

- ...:

  Additional arguments passed to
  [`conda_install()`](https://rstudio.github.io/reticulate/dev/reference/conda-tools.md)
  or
  [`virtualenv_install()`](https://rstudio.github.io/reticulate/dev/reference/virtualenv-tools.md).

- pip_ignore_installed, ignore_installed:

  Boolean; whether pip should ignore previously installed versions of
  the requested packages. Setting this to `TRUE` causes pip to install
  the latest versions of all dependencies into the requested
  environment. This ensure that no dependencies are satisfied by a
  package that exists either in the site library or was previously
  installed from a different–potentially incompatible–distribution
  channel. (`ignore_installed` is an alias for `pip_ignore_installed`,
  `pip_ignore_installed` takes precedence).

## Details

If reticulate has already initialized a managed environment, use
[`py_require()`](https://rstudio.github.io/reticulate/dev/reference/py_require.md)
to add packages to the current session. With its default arguments,
`py_install()` issues a warning and calls
[`py_require()`](https://rstudio.github.io/reticulate/dev/reference/py_require.md)
for you.

## See also

[`conda_install()`](https://rstudio.github.io/reticulate/dev/reference/conda-tools.md),
for installing packages into conda environments.
[`virtualenv_install()`](https://rstudio.github.io/reticulate/dev/reference/virtualenv-tools.md),
for installing packages into virtual environments.
