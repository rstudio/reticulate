context("dict")

test_that("Python dictionaries can be created", {
  skip_if_no_python()
  expect_is(dict(), "python.builtin.dict")
})

test_that("Python dictionaries can be created with py_dict", {
  skip_if_no_python()
  expect_is(py_dict(list("a", "b", "c"), list(1,2,3)), "python.builtin.dict")
})

test_that("Python dictionaries can use python objects as keys", {
  skip_if_no_python()
  py <- import_builtins(convert = FALSE)
  key <- py$int(42)
  expect_error(dict(key = "foo"), NA)
  expect_is(py_dict(list(key), list("foo")), "python.builtin.dict")
})

test_that("Dictionary insertion reports unhashable keys", {
  skip_if_no_python()
  key <- r_to_py(list(1L, 2L))

  expect_error(py_dict(list(key), list(42L)),
               "unhashable type: 'list'", class = "python.builtin.TypeError")
  expect_identical(py_eval("1 + 1"), 2L)

  d <- dict(valid = 1L)
  expect_error(d[[key]] <- 42L,
               "unhashable type: 'list'", class = "python.builtin.TypeError")
  expect_identical(py_to_r(d), list(valid = 1L))
})

test_that("Python dictionaries have numeric keys", {
  skip_if_no_python()
  expect_error(dict(`42` = "foo"), NA)
})

test_that("Python dictionaries can include numbers in their keys", {
  skip_if_no_python()
  expect_error(dict(foo42 = "foo"), NA)
})

test_that("Dictionary items can be get / set / removed with py_item APIs", {
  skip_if_no_python()

  d <- dict()
  one <- r_to_py(1)

  py_set_item(d, "apple", one)
  expect_equal(py_id(py_get_item(d, "apple")), py_id(one))

  py_del_item(d, "apple")
  expect_error(py_get_item(d, "apple"))
  expect_identical(py_get_item(d, "apple", silent = TRUE), NULL)
})

test_that("$, [ operators behave as expected", {
  skip_if_no_python()

  d <- dict(items = 1, apple = 42)

  expect_true(is.function(d$items))
  expect_true(py_bool(d['items'] == 1))

  expect_true(py_bool(d$apple == 42))
  expect_true(py_bool(d['apple'] == 42))

})

test_that("defaultdict converts its entries without changing the Python object", {
  skip_if_no_python()
  x <- py_eval("__import__('collections').defaultdict(int, answer=42)", convert = FALSE)

  expect_identical(py_to_r(x), list(answer = 42L))
  expect_identical(py_eval("lambda d: d")(x), list(answer = 42L))
  expect_identical(py_eval("lambda d: d['missing']")(x), 0L)
})

test_that("ordered dictionaries with non-string keys can be converted", {
  skip_if_no_python()

  builtins <- import_builtins(convert = FALSE)
  collections <- import("collections", convert = FALSE)

  t <- builtins$tuple(list(42))
  od <- collections$OrderedDict(list())
  od[[t]] <- 42

  result <- py_to_r(od)
  expect_identical(result, list("(42.0,)" = 42))

})

test_that("ordered dictionaries can be converted", {
  skip_if_no_python()

  collections <- import("collections", convert = FALSE)
  od <- collections$OrderedDict(list(tuple("a", 1),
                                     tuple("b", 2),
                                     tuple("c", 3)))

  result <- py_eval("lambda x: x")(od) # implicit conversion to R
  expect_identical(result, list(a = 1, b = 2, c = 3))

  result <- py_eval("lambda x: x", convert = FALSE)(od) # no conversion
  expect_identical(py_id(result), py_id(od))

})

test_that("Dictionary conversion preserves names and a snapshot of entries", {
  skip_if_no_python()

  named <- py_eval("{'\\u00fc\\U0001f40d': 1, 2: 3}")
  expect_identical(named,
                   setNames(list(1L, 3L), c("\u00fc\U0001f40d", "2")))
  expect_identical(Encoding(names(named)), c("UTF-8", "unknown"))
  expect_identical(py_eval("{'a\\x00b': 1}"), list(a = 1L))

  main <- py_run_string("
class Key:
    def __init__(self, mapping):
        self.mapping = mapping
    def __str__(self):
        self.mapping.clear()
        return 'key'
mapping = {}
mapping[Key(mapping)] = [1, 2]
mapping['keep'] = 3
", local = TRUE, convert = FALSE)
  expect_identical(py_to_r(main$mapping), list(key = 1:2, keep = 3L))
  expect_length(main$mapping, 0L)
})

test_that("Dictionary conversion propagates key stringification errors", {
  skip_if_no_python()
  main <- py_run_string("
class BadKey:
    def __str__(self):
        raise ValueError('key conversion failed')
mapping = {BadKey(): 1}
", local = TRUE, convert = FALSE)

  expect_error(py_to_r(main$mapping), "key conversion failed",
               class = "python.builtin.ValueError")
  expect_identical(py_eval("1 + 1"), 2L)
})

test_that("NumPy byte strings use UTF-8 as dictionary keys", {
  skip_if_no_numpy()
  np <- import("numpy", convert = FALSE)
  key <- np$bytes_(charToRaw("\u00e9"))
  d <- py_dict(list(key, "u\u00e9"), list(1L, 2L))
  keys <- names(d)
  expect_setequal(keys, c("\u00e9", "u\u00e9"))
  expect_identical(Encoding(keys), c("UTF-8", "UTF-8"))
  expect_identical(Encoding(names(py_to_r(d))), c("UTF-8", "UTF-8"))

  bad <- py_dict(list(np$bytes_(as.raw(0xe9))), list(1L))
  expect_error(py_to_r(bad), "UTF-8")
  expect_error(names(bad), "UTF-8")
})

test_that("r_to_py() releases dictionary values on a byte-marked name", {
  skip_if_no_python()
  x <- py_eval("object()", convert = FALSE)
  refs <- import("sys")$getrefcount
  key <- "\u00e9"
  Encoding(key) <- "bytes"
  before <- refs(x)
  expect_error(r_to_py(setNames(list(x, x), c("a", key))), "bytes")
  expect_identical(refs(x), before)
})

test_that("r_to_py() respects R's encoding of dictionary keys", {
  skip_if_no_python()
  withr::local_locale(c(LC_CTYPE = "C"))
  # R reads Latin-1 byte 0x80 as a euro sign on builds with CP1252.
  keys <- c("\u00e9", "\u00e9", rawToChar(as.raw(0x80)))
  Encoding(keys) <- c("UTF-8", "latin1", "latin1")
  values <- list(1L, 2L, 3L)
  x <- r_to_py(setNames(values, keys))
  expect_identical(py_to_r(x), setNames(values, enc2utf8(keys)))
})

test_that("Python dictionaries and calls reject undecodable names", {
  skip_if_no_python()
  withr::local_locale(c(LC_CTYPE = "C"))
  key <- rawToChar(as.raw(0xe9))
  skip_if_not(is.na(iconv(key, to = "UTF-8")))
  x <- setNames(list(1L, 2L), c(key, "<e9>"))
  expect_error(r_to_py(x), "UTF-8")
  echo <- py_eval("lambda **kwargs: kwargs")
  splice <- function() echo(!!!x)
  expect_error(splice(), "UTF-8")
})

test_that("py_to_r(dict) converts recursively, #1221", {
  skip_if_no_python()
  skip_if_no_numpy()
  skip_if_no_pandas()

  py <- py_run_string('
import numpy as np
import pandas as pd

np.random.seed(6012022)
tools = ["sas", "stata", "spss", "python", "r", "julia"]

random_df = pd.DataFrame({
"tool": np.random.choice(tools, 500),
"int": np.random.randint(1, 15, 500),
"num": np.random.randn(500),
"bool": np.random.choice([True, False], 500),
"date": np.random.choice(pd.date_range("2020-01-01", "2022-06-01"), 500)
})

# LIST OF DATA FRAMES
df_list = [df for i, df in random_df.groupby(["tool"])]

# DICT OF DATA FRAMES
# beginning in Pandas 2.0, .groupby() returns the key as tuple(str,), previously, as a str.
df_dict = {i[0] if isinstance(i, tuple) else i: df for i, df in random_df.groupby(["tool"])}
', local = TRUE)

  rdf_list <- py$df_list
  lapply(rdf_list, expect_s3_class, "data.frame")

  rdf_dict <- py$df_dict
  lapply(rdf_list, expect_s3_class, "data.frame")

  for (i in seq_along(rdf_dict)) {
    attr(rdf_dict[[i]], "pandas.index") <- NULL
    attr(rdf_list[[i]], "pandas.index") <- NULL
  }

  expect_identical(rdf_list, unname(rdf_dict))
  expect_identical(sort(names(rdf_dict)),
                   sort(c("sas", "stata", "spss", "python", "r", "julia")))

})



test_that("py_to_r(list) converts recursively", {
  skip_if_no_python()

  expect_identical(py_eval("[1, [2, [3, 4]]]"),
                   list(1L, list(2L, c(3L, 4L))))

  str <- "[1, {'b': 3, 'c': ['d', 4]}, [3, 5]]"
  exp <- list(1L, list(b = 3L, c = list("d", 4L)), c(3L, 5L))

  expect_identical(py_eval(str), exp)

  x <- py_eval(str, convert = FALSE)
  expect_true(is_py_object(x))
  expect_s3_class(x, "python.builtin.list")
  expect_s3_class(x, "python.builtin.object")
  expect_identical(py_to_r(x), exp)

  x1 <- x[1]
  expect_true(is_py_object(x1))
  expect_s3_class(x1, "python.builtin.dict")
  expect_s3_class(x1, "python.builtin.object")
  expect_identical(py_to_r(x1), exp[[2]])


})
