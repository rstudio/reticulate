# Conversion between sf and GeoPandas objects. Geometries pass through WKB and
# coordinate reference systems through WKT, which both sides read and write.

#' @export
r_to_py.sfc <- function(x, convert = FALSE) {
  if (!py_module_available("geopandas") || !requireNamespace("sf", quietly = TRUE))
    return(r_to_py_impl(x, convert = convert))

  crs <- sf::st_crs(x)
  crs <- if (is.na(crs)) NULL else crs$wkt

  # sf writes every geometry in a column with the dimension of the first one,
  # so write each dimension separately to keep all coordinates.
  # precision = 0 keeps coordinates exact when the column has a precision set.
  dims <- vapply(x, function(geometry) class(geometry)[[1L]], "")
  if (any(dims %in% c("XYM", "XYZM")))
    check_m_coordinates()
  wkb <- character(length(x))
  for (dim in unique(dims)) {
    i <- which(dims == dim)
    wkb[i] <- sf::st_as_binary(x[i], EWKB = FALSE, precision = 0, hex = TRUE)
  }

  # R's NA in the coordinates of POINT EMPTY is a signaling NaN, which makes
  # NumPy warn about an invalid value.
  np <- import("numpy", convert = FALSE)
  gpd <- import("geopandas", convert = FALSE)
  series <- with(
    np$errstate(invalid = "ignore"),
    gpd$GeoSeries$from_wkb(as.list(wkb), crs = crs)
  )
  py_set_convert(series, convert)
}

#' @export
r_to_py.sf <- function(x, convert = FALSE) {
  if (!py_module_available("geopandas") || !requireNamespace("sf", quietly = TRUE))
    return(NextMethod())

  geometry <- attr(x, "sf_column", exact = TRUE)
  if (!is_geometry_column(x, geometry))
    return(NextMethod())

  # Each geometry column becomes an array with its own CRS. Passing `crs` here
  # as well would only be right for the active one.
  gpd <- import("geopandas", convert = FALSE)
  frame <- gpd$GeoDataFrame(r_to_py.data.frame(x), geometry = geometry)
  py_set_convert(frame, convert)
}

#' @export
py_to_r.geopandas.array.GeometryArray <- function(x) {
  local_conversion_scope(x, FALSE)
  bt <- import_builtins(convert = FALSE)
  if (!requireNamespace("sf", quietly = TRUE))
    return(py_to_r(bt$list(x)))

  crs <- x$crs
  crs <- if (py_is_none(crs)) sf::NA_crs_ else sf::st_crs(as_r_value(crs$to_wkt()))

  to_wkb <- import("geopandas.array", convert = FALSE)$to_wkb
  wkb <- as.list(py_to_r(bt$list(to_wkb(x, hex = TRUE))))
  read_wkb <- function(wkb)
    check_multipart_dimensions(
      sf::st_as_sfc(structure(wkb, class = "WKB"), EWKB = TRUE, crs = crs)
    )

  # Missing geometries are None or NaN here. sf has no missing geometry, so
  # they become empty ones.
  missing <- !vapply(wkb, is.character, NA)
  if (all(missing))
    return(sf::st_sfc(rep(list(sf::st_geometrycollection()), length(wkb)), crs = crs))
  if (!any(missing))
    return(read_wkb(wkb))

  # st_sfc() replaces NULL with an empty geometry of the column's type.
  geometries <- vector("list", length(wkb))
  geometries[!missing] <- read_wkb(wkb[!missing])
  sf::st_sfc(geometries, crs = crs)
}

#' @export
py_to_r.geopandas.geodataframe.GeoDataFrame <- function(x) {
  local_conversion_scope(x, FALSE)
  df <- NextMethod()
  if (!requireNamespace("sf", quietly = TRUE))
    return(df)

  # Inactive frames have no geometry attribute. A duplicate label can
  # select a whole frame instead of a single column.
  column <- py_get_attr(x, "geometry", silent = TRUE)
  if (!inherits(column, "geopandas.geoseries.GeoSeries"))
    return(df)

  # Column labels need not be strings, so format them like names(df).
  bt <- import_builtins(convert = FALSE)
  geometry <- as_r_value(bt$str(column$name))
  if (!is_geometry_column(df, geometry))
    return(df)

  # Unlike st_sf(), this keeps duplicate column names and all attributes.
  attr(df, "sf_column") <- geometry
  class(df) <- c("sf", class(df))
  sf::st_agr(df) <- sf::NA_agr_
  df
}

# Reject geometries whose parts mix coordinate dimensions, which sf cannot
# represent consistently.
check_multipart_dimensions <- function(sfc) {
  cls <- class(sfc)[[1L]]
  if (!cls %in% c("sfc_POLYGON", "sfc_MULTILINESTRING", "sfc_MULTIPOLYGON",
                  "sfc_GEOMETRYCOLLECTION", "sfc_GEOMETRY"))
    return(sfc)

  check_sfg <- function(g) {
    dim <- class(g)[[1L]]
    type <- class(g)[[2L]]
    expected <- nchar(dim)
    if (type == "POLYGON" || type == "MULTILINESTRING") {
      widths <- vapply(g, ncol, integer(1L))
      if (any(widths != expected))
        stop("Cannot convert geometries with mixed coordinate dimensions to sf.",
             call. = FALSE)
    } else if (type == "MULTIPOLYGON") {
      widths <- unlist(lapply(g, function(poly) vapply(poly, ncol, integer(1L))))
      if (any(widths != expected))
        stop("Cannot convert geometries with mixed coordinate dimensions to sf.",
             call. = FALSE)
    } else if (type == "GEOMETRYCOLLECTION") {
      dims <- vapply(g, function(part) class(part)[[1L]], "")
      if (any(dims != dim))
        stop("Cannot convert geometries with mixed coordinate dimensions to sf.",
             call. = FALSE)
      lapply(g, check_sfg)
    }
  }

  lapply(sfc, check_sfg)
  sfc
}

# Older versions of Shapely and GEOS silently drop M coordinates.
check_m_coordinates <- function() {
  shapely <- import("shapely", convert = TRUE)
  if (numeric_version(clean_version(shapely$`__version__`)) < "2.1" ||
      numeric_version(paste(unlist(shapely$geos_version), collapse = ".")) < "3.12")
    stop("Converting geometries with M coordinates requires Shapely >= 2.1 and GEOS >= 3.12.",
         call. = FALSE)
}

# Does `name` identify exactly one column of `df`, and does it hold geometries?
# pandas gets a missing column name as "NA", and paste() does the same.
is_geometry_column <- function(df, name) {
  is.character(name) && length(name) == 1L && !is.na(name) &&
    sum(paste(names(df)) == name) == 1L && inherits(df[[name]], "sfc")
}
