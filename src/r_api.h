#ifndef RETICULATE_R_API_H
#define RETICULATE_R_API_H

inline SEXP reticulate_find_namespace(const char* name) {
  SEXP ns = R_NilValue;
  SEXP name_sexp = PROTECT(Rf_mkString(name));
  ns = R_FindNamespace(name_sexp);
  UNPROTECT(1);
  return ns;
}

inline R_xlen_t reticulate_get_attrib_count(SEXP x) {
#if defined(R_VERSION) && R_VERSION >= R_Version(4, 6, 0)
  return R_getAttribCount(x);
#else
  return Rf_length(ATTRIB(x));
#endif
}

// R_getVarEx() is the supported replacement for Rf_findVar* on R >= 4.5.
// It is not identical: it forces promises and errors on R_MissingArg.
// Use these wrappers only where those differences are acceptable.
inline SEXP reticulate_get_var_or_null(SEXP env, SEXP sym) {
#if defined(R_VERSION) && R_VERSION >= R_Version(4, 5, 0)
  return R_getVarEx(sym, env, FALSE, NULL);
#else
  SEXP value = Rf_findVarInFrame(env, sym);
  return value == R_UnboundValue ? NULL : value;
#endif
}

inline SEXP reticulate_get_var(SEXP sym, SEXP env) {
#if defined(R_VERSION) && R_VERSION >= R_Version(4, 5, 0)
  SEXP value = R_getVarEx(sym, env, FALSE, NULL);
#else
  SEXP value = Rf_findVarInFrame(env, sym);
  if (value == R_UnboundValue)
    value = NULL;
  else if (TYPEOF(value) == PROMSXP)
    value = Rcpp::internal::Rcpp_eval_impl(value, env);
#endif
  if (value == NULL)
    Rcpp::stop("object '%s' not found", CHAR(PRINTNAME(sym)));
  return value;
}

#endif
