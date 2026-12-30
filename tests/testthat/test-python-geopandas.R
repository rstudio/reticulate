context("geopandas")

skip_if_no_geopandas_or_sf <- function() {
  skip_if_no_geopandas()
  testthat::skip_if_not_installed("sf")
}

points <- function(..., crs = 4326) {
  sf::st_sfc(lapply(list(...), sf::st_point), crs = crs)
}

coords <- function(x) unname(lapply(x, as.numeric))

test_that("sf data frames round trip through GeoDataFrame", {
  skip_if_no_geopandas_or_sf()
  before <- sf::st_read(system.file("shape/nc.shp", package = "sf"), quiet = TRUE)
  row.names(before) <- paste0("county", seq_len(nrow(before)))

  gdf <- r_to_py(before)
  expect_s3_class(gdf, "geopandas.geodataframe.GeoDataFrame")
  expect_equal(py_to_r(gdf$crs$to_epsg()), 4267)

  after <- py_to_r(gdf)
  expect_s3_class(after, c("sf", "data.frame"), exact = TRUE)
  expect_true(sf::st_crs(after) == sf::st_crs(before))
  expect_identical(row.names(after), row.names(before))
  attributes <- setdiff(names(before), "geometry")
  expect_equal(as.list(after)[attributes], as.list(before)[attributes])
  expect_identical(lapply(after$geometry, unclass), lapply(before$geometry, unclass))
  # The result works as an sf object.
  expect_equal(nrow(after[1:2, "NAME"]), 2L)
  expect_s3_class(sf::st_transform(after, 4326), "sf")
})

test_that("each geometry column keeps its CRS, name and position", {
  skip_if_no_geopandas_or_sf()
  before <- sf::st_sf(
    id = 1:2, geom_a = points(c(1, 2), c(3, 4)), x = c("a", "b"),
    geom_b = points(c(5, 6), c(7, 8), crs = 3857), sf_column_name = "geom_a"
  )[c("id", "geom_a", "x", "geom_b")]
  attr(before, "names") <- c("v", "geom_a", "v", "geom_b")

  gdf <- r_to_py(before)
  expect_equal(py_to_r(gdf$geometry$name), "geom_a")
  expect_equal(py_to_r(gdf[["geom_b"]]$crs$to_epsg()), 3857)

  after <- py_to_r(gdf)
  expect_equal(names(after), names(before))
  expect_equal(attr(after, "sf_column"), "geom_a")
  expect_equal(unname(unclass(after)[c(1L, 3L)]), list(1:2, c("a", "b")))
  expect_equal(sf::st_crs(after$geom_a)$epsg, 4326)
  expect_equal(sf::st_crs(after$geom_b)$epsg, 3857)
  expect_equal(coords(after$geom_b), list(c(5, 6), c(7, 8)))
  expect_equal(names(sf::st_agr(after)), c("v", "v"))
})

test_that("geometries stay in row order next to an indexed Series", {
  skip_if_no_geopandas_or_sf()
  pd <- import("pandas", convert = FALSE)
  before <- sf::st_sf(id = 1:2, a = points(c(1, 2), c(3, 4)),
                      b = points(c(5, 6), c(7, 8), crs = 3857))
  for (index in list(c(1L, 0L), c("a", "b"))) {
    before$value <- pd$Series(c(10, 20), index = index)
    # sf sets row names, which would replace the index of the Series.
    row.names(before) <- NULL
    gdf <- r_to_py(before)
    expect_equal(as.vector(py_to_r(gdf$index$tolist())), index)
    after <- py_to_r(gdf)
    expect_identical(after$value, c(10, 20))
    expect_equal(coords(after$a), coords(before$a))
    expect_equal(coords(after$b), coords(before$b))
    expect_equal(sf::st_crs(after$a)$epsg, 4326)
    expect_equal(sf::st_crs(after$b)$epsg, 3857)
  }
})

test_that("small and geometry-only frames keep their shape and index", {
  skip_if_no_geopandas_or_sf()
  before <- sf::st_sf(a = c(1.5, 2.5), geometry = points(c(1, 2), c(3, 4)))
  for (n in 0:1) {
    after <- py_to_r(r_to_py(before[seq_len(n), ]))
    expect_s3_class(after, "sf")
    expect_equal(dim(after), c(n, 2L))
    expect_true(sf::st_crs(after) == sf::st_crs(4326))
    expect_equal(coords(after$geometry), coords(before$geometry[seq_len(n)]))
  }

  only <- before["geometry"]
  row.names(only) <- c("u", "v")
  after <- py_to_r(r_to_py(only))
  expect_s3_class(after, "sf")
  expect_equal(dim(after), c(2L, 1L))
  expect_identical(row.names(after), c("u", "v"))

  gdf <- r_to_py(before)
  gdf$index <- list(10L, 20L)
  after <- py_to_r(gdf)
  expect_equal(attr(after, "row.names"), c(10L, 20L))
  expect_equal(py_to_r(attr(after, "pandas.index")$tolist()), c(10L, 20L))
})

test_that("Z coordinates survive in columns of mixed dimension", {
  skip_if_no_geopandas_or_sf()
  # Coordinates stay exact even if the column has a precision set.
  xy <- c(1 / 3, 2)
  xyz <- c(1 / 3, 4, 5)
  for (case in list(list(xy), list(xyz, xyz), list(xy, xyz, xy), list(xyz, xy))) {
    before <- sf::st_set_precision(do.call(points, case), 100)
    series <- r_to_py(before)
    expect_equal(as.vector(py_to_r(series$has_z$tolist())), lengths(case) == 3L)
    expect_identical(coords(py_to_r(series)), case)
  }
})

test_that("M coordinates survive, or are an error if Shapely would drop them", {
  skip_if_no_geopandas_or_sf()
  before <- points(1:2, 1:3, 1:4)
  before[[2L]] <- sf::st_point(1:3, dim = "XYM")
  message <- "requires Shapely >= 2.1 and GEOS >= 3.12"

  result <- tryCatch(r_to_py(before), error = identity)
  if (inherits(result, "error"))
    expect_match(conditionMessage(result), message, fixed = TRUE)
  else
    expect_equal(unname(lapply(py_to_r(result), unclass)), lapply(before, unclass))

  shapely <- import("shapely", convert = FALSE)
  if (py_has_attr(shapely, "geos_version")) {
    version <- shapely$`__version__`
    geos_version <- shapely$geos_version
    on.exit({
      py_set_attr(shapely, "__version__", version)
      py_set_attr(shapely, "geos_version", geos_version)
    })
    for (old in list(list("2.0.7", tuple(3L, 12L, 0L)), list("2.1.0", tuple(3L, 11L, 4L)))) {
      py_set_attr(shapely, "__version__", old[[1L]])
      py_set_attr(shapely, "geos_version", old[[2L]])
      expect_error(r_to_py(before), message, fixed = TRUE)
      expect_error(r_to_py(sf::st_sf(geometry = before)), message, fixed = TRUE)
      expect_equal(py_to_r(r_to_py(before[1L])$x$tolist()), 1)
    }
  }
})

test_that("mixed-dimension multipart geometries raise a clear error", {
  skip_if_no_geopandas_or_sf()
  gpd <- import("geopandas", convert = FALSE)
  geom <- import("shapely.geometry", convert = FALSE)
  mls <- geom$MultiLineString(list(
    list(tuple(1, 2), tuple(3, 4)),
    list(tuple(5, 6, 7), tuple(8, 9, 10))
  ))
  expect_error(
    py_to_r(gpd$GeoSeries(list(mls))),
    "mixed coordinate dimensions",
    fixed = TRUE
  )
  gc <- geom$GeometryCollection(list(
    geom$Point(1, 2),
    geom$LineString(list(tuple(5, 6, 7), tuple(8, 9, 10)))
  ))
  expect_error(
    py_to_r(gpd$GeoSeries(list(gc))),
    "mixed coordinate dimensions",
    fixed = TRUE
  )
  shapely <- import("shapely", convert = FALSE)
  if (numeric_version(clean_version(py_to_r(shapely$`__version__`))) >= "2.1" &&
      numeric_version(paste(unlist(py_to_r(shapely$geos_version)), collapse = ".")) >= "3.12") {
    mls_zm <- geom$MultiLineString(list(
      shapely$from_wkt("LINESTRING Z (1 2 3, 4 5 6)"),
      shapely$from_wkt("LINESTRING M (7 8 9, 10 11 12)")
    ))
    expect_error(
      py_to_r(gpd$GeoSeries(list(mls_zm))),
      "mixed coordinate dimensions",
      fixed = TRUE
    )
    mpoly_zm <- geom$MultiPolygon(list(
      shapely$from_wkt("POLYGON Z ((0 0 1, 1 0 1, 1 1 1, 0 0 1))"),
      shapely$from_wkt("POLYGON M ((0 0 2, 1 0 2, 1 1 2, 0 0 2))")
    ))
    expect_error(
      py_to_r(gpd$GeoSeries(list(mpoly_zm))),
      "mixed coordinate dimensions",
      fixed = TRUE
    )
  }
})

test_that("mixed geometry types and empty points survive", {
  skip_if_no_geopandas_or_sf()
  before <- sf::st_sfc(
    sf::st_point(c(1, 2)),
    sf::st_linestring(rbind(c(0, 0), c(1 / 3, 1))),
    sf::st_multipoint(rbind(c(0, 1), c(2, 3)))
  )
  after <- py_to_r(r_to_py(before)$array)
  expect_s3_class(after, "sfc_GEOMETRY")
  expect_identical(lapply(after, unclass), lapply(before, unclass))

  # Python warnings go to stderr, where testthat doesn't see them.
  warnings <- import("warnings", convert = FALSE)
  with(warnings$catch_warnings(), {
    warnings$simplefilter("error")
    series <- r_to_py(points(c(1, 2), c(NA_real_, NA_real_)))
  })
  expect_equal(py_to_r(series$isna()$sum()), 0)
  after <- py_to_r(series)
  expect_s3_class(after, "sfc_POINT")
  expect_equal(unname(sf::st_is_empty(after)), c(FALSE, TRUE))
})

test_that("missing geometries and CRSs convert to sf's equivalents", {
  skip_if_no_geopandas_or_sf()
  gpd <- import("geopandas", convert = FALSE)
  Point <- import("shapely.geometry", convert = FALSE)$Point

  after <- py_to_r(gpd$GeoDataFrame(
    dict(a = 1:3), geometry = list(NULL, Point(1, 2), NULL), crs = "EPSG:3857"))
  expect_equal(after$a, 1:3)
  expect_s3_class(after$geometry, "sfc_POINT")
  expect_equal(sf::st_is_empty(after$geometry), c(TRUE, FALSE, TRUE))
  expect_equal(as.numeric(after$geometry[[2L]]), c(1, 2))
  expect_true(sf::st_crs(after) == sf::st_crs(3857))

  for (n in 1:2) {
    after <- py_to_r(gpd$GeoSeries(rep(list(NULL), n), crs = "EPSG:3857"))
    expect_s3_class(after, "sfc_GEOMETRYCOLLECTION")
    expect_equal(unname(sf::st_is_empty(after)), rep(TRUE, n))
    expect_true(sf::st_crs(after) == sf::st_crs(3857))
  }

  series <- r_to_py(points(c(1, 2), crs = sf::NA_crs_))
  expect_true(py_is_none(series$crs))
  expect_true(is.na(sf::st_crs(py_to_r(series))))
})

test_that("geometry series and data frame columns convert to sfc", {
  skip_if_no_geopandas_or_sf()
  # Names must not turn the list of geometries into a dict.
  series <- r_to_py(structure(points(c(1, 2), c(3, 4)), names = c("x", "y")))
  expect_s3_class(series, "geopandas.geoseries.GeoSeries")
  series$index <- list("u", "v")
  expect_named(py_to_r(series), c("u", "v"))

  pd <- import("pandas", convert = FALSE)
  df <- py_to_r(pd$DataFrame(dict(a = 1:2, geom = series$array)))
  expect_s3_class(df, "data.frame", exact = TRUE)
  expect_s3_class(df$geom, "sfc_POINT")
  expect_equal(coords(df$geom), list(c(1, 2), c(3, 4)))
  expect_true(sf::st_crs(df$geom) == sf::st_crs(4326))
})

test_that("a GeoDataFrame without one clear geometry stays a data frame", {
  skip_if_no_geopandas_or_sf()
  gpd <- import("geopandas", convert = FALSE)
  pd <- import("pandas", convert = FALSE)
  geoms <- r_to_py(points(c(1, 2)))

  inactive <- gpd$GeoDataFrame(dict(a = 1L, geom = geoms))
  active <- gpd$GeoDataFrame(dict(a = 1L, geom = geoms, other = geoms), geometry = "geom")
  renamed <- active$rename(columns = dict(geom = "renamed"))
  duplicated <- active$rename(columns = dict(other = "geom"))
  py_clear_last_error()
  for (gdf in list(inactive, renamed, duplicated)) {
    df <- py_to_r(gdf)
    expect_null(py_last_error())
    expect_s3_class(df, "data.frame", exact = TRUE)
    expect_s3_class(df[[2L]], "sfc_POINT")
  }

  # Labels that aren't strings are matched by their formatted name.
  numbered <- gpd$GeoDataFrame(pd$DataFrame(py_dict(list(0L), list(geoms))), geometry = 0L)
  expect_equal(attr(py_to_r(numbered), "sf_column"), "0")
})

test_that("an sf object with invalid metadata converts to a plain DataFrame", {
  skip_if_no_geopandas_or_sf()
  valid <- sf::st_sf(a = 1, geom = points(c(1, 2)))
  absent <- elsewhere <- not_geometry <- duplicated <- missing_name <- valid
  attr(absent, "sf_column") <- NULL
  attr(elsewhere, "sf_column") <- "elsewhere"
  attr(not_geometry, "sf_column") <- "a"
  attr(duplicated, "names") <- c("geom", "geom")
  # pandas gets both of these names as "NA".
  attr(missing_name, "names") <- c(NA_character_, "NA")
  attr(missing_name, "sf_column") <- "NA"
  for (x in list(absent, elsewhere, not_geometry, duplicated, missing_name)) {
    df <- r_to_py(x)
    expect_false(inherits(df, "geopandas.geodataframe.GeoDataFrame"))
    expect_equal(py_to_r(df$shape), list(1L, 2L))
  }
  expect_equal(names(py_to_r(df)), c("NA", "NA"))
})

test_that("sf objects convert as before without GeoPandas", {
  skip_if_no_pandas()
  testthat::skip_if_not_installed("sf")
  available <- py_module_available
  testthat::local_mocked_bindings(
    py_module_available = function(x) x != "geopandas" && available(x),
    .package = "reticulate"
  )
  geometry <- points(c(1, 2), c(3, 4))
  expect_s3_class(r_to_py(geometry), "python.builtin.list")
  df <- r_to_py(sf::st_sf(a = 1:2, geometry = geometry))
  expect_false(inherits(df, "geopandas.geodataframe.GeoDataFrame"))
  expect_equal(py_to_r(df$geometry$tolist()), list(c(1, 2), c(3, 4)))
})

test_that("geometry columns convert to lists without sf (#877)", {
  skip_if_no_geopandas()
  original <- base::requireNamespace
  testthat::local_mocked_bindings(
    requireNamespace = function(package, ...) package != "sf" && original(package, ...),
    .package = "base"
  )
  gpd <- import("geopandas", convert = FALSE)
  Point <- import("shapely.geometry", convert = FALSE)$Point
  gdf <- gpd$GeoDataFrame(dict(a = 1:3), geometry = list(Point(1, 2), NULL, Point(3, 4)))

  df <- py_to_r(gdf)
  expect_s3_class(df, "data.frame", exact = TRUE)
  expect_type(df$geometry, "list")
  expect_equal(py_to_r(df$geometry[[3L]]$x), 3)
  expect_null(df$geometry[[2L]])
  testthat::expect_no_warning(formatted <- format(df))
  expect_equal(dim(formatted), c(3L, 2L))
  expect_length(df[1, ]$geometry, 1L)
})

test_that("the convert flag is respected", {
  skip_if_no_geopandas_or_sf()
  geometry <- points(c(1, 2))
  for (x in list(geometry, sf::st_sf(a = 1, geometry = geometry))) {
    expect_s3_class(r_to_py(x, convert = FALSE)$crs$name, "python.builtin.str")
    expect_identical(r_to_py(x, convert = TRUE)$crs$name, "WGS 84")
  }
})
