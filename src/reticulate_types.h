
#ifndef RETICULATE_TYPES_H
#define RETICULATE_TYPES_H

#include "libpython.h"
using namespace reticulate::libpython;

#define RCPP_NO_MODULES
#define RCPP_NO_SUGAR
#include <Rcpp.h>
#include "r_api.h"

inline void python_object_finalize(SEXP object);
SEXP py_callable_as_function(SEXP refenv, PyObject* object);
SEXP py_class_names(PyObject*, bool exception);
SEXP py_to_r_wrapper(SEXP ref);
bool is_py_object(SEXP x);
bool is_r_primitive(PyObject* x);
bool try_py_resolve_module_proxy(SEXP);
SEXP new_refenv(SEXP parent = R_EmptyEnv);
SEXP py_exception_as_condition(PyObject*, SEXP refenv);

extern SEXP sym_py_object;
extern SEXP sym_convert;
extern SEXP sym_simple;
extern SEXP sym_pyobj;
extern bool is_py_finalized;



class PyObjectRef: public Rcpp::RObject {

public:

  explicit PyObjectRef(SEXP object, bool check = true) : Rcpp::RObject(object) {
    if(!check) return;
    if(is_py_object(object)) return;
    Rcpp::stop("Expected a python object, received a %s",
               Rf_type2char(TYPEOF(object)));
  }

  explicit PyObjectRef(PyObject* object, bool convert, bool simple = true) {
    // A Python caller can catch a conversion error before control returns
    // to R. Balance the protection stack even if a wrapper throws.
    Rcpp::Shelter<SEXP> shelter;

    // The external pointer takes ownership of the Python reference.
    SEXP xptr = shelter(R_MakeExternalPtr((void*) object, R_NilValue, R_NilValue));
    R_RegisterCFinalizer(xptr, python_object_finalize);

    SEXP refenv = shelter(new_refenv());
    Rf_defineVar(sym_pyobj, xptr, refenv);
    Rf_defineVar(sym_convert, Rf_ScalarLogical(convert), refenv);
    bool callable = PyCallable_Check(object);
    bool exception = !callable && PyExceptionInstance_Check(object);
    // An R primitive is callable but can still be simplified by py_to_r().
    if ((callable && !is_r_primitive(object)) || exception || !simple)
      Rf_defineVar(sym_simple, Rf_ScalarLogical(false), refenv);
    Rf_setAttrib(refenv, R_ClassSymbol, py_class_names(object, exception));

    if (callable) {
      SEXP r_fn = shelter(py_callable_as_function(refenv, object));
      this->set__(shelter(py_to_r_wrapper(r_fn)));
    } else if (exception) {
      this->set__(shelter(py_exception_as_condition(object, refenv)));
    } else {
      this->set__(refenv);
    }

  }

  void set(PyObject* object) {
    // used to populate delay_load module proxies
    SEXP refenv = get_refenv();
    SEXP xptr = PROTECT(R_MakeExternalPtr((void*) object, R_NilValue, R_NilValue));
    R_RegisterCFinalizer(xptr, python_object_finalize);
    Rf_defineVar(sym_pyobj, xptr, refenv);
    UNPROTECT(1);
  }

  // get() will initialize python + resolve module proxies as needed
  // or throw an exception if it can't return a valid PyObject*
  PyObject* get() const {

    SEXP refenv = get_refenv();
    SEXP xptr = reticulate_get_var_or_null(refenv, sym_pyobj);
    if (xptr == NULL) {
      if (try_py_resolve_module_proxy(refenv)) {
        return get();
      }
      Rcpp::stop("malformed pyobj");
    }

    if(TYPEOF(xptr) == EXTPTRSXP) {
      PyObject* pyobj = (PyObject*) R_ExternalPtrAddr(xptr);
      if(pyobj == NULL)
        Rcpp::stop("Unable to access object (object is from previous session and is now invalid)");
      return pyobj;
    }

    Rcpp::stop("malformed pyobj");
    return NULL; // unreachable, for compiler
  }

  SEXP get_refenv() const {

    SEXP sexp = this->get__();
    unwrap:
    switch(TYPEOF(sexp)) {
    case ENVSXP:
      break;
    case CLOSXP:
    case VECSXP:
      sexp = Rf_getAttrib(sexp, sym_py_object);
      goto unwrap;
    default:
        Rcpp::stop("malformed py_object, has type %s", Rf_type2char(TYPEOF(sexp)));
    }

    return sexp;
  }

  operator PyObject*() const {
    return get();
  }

  // This will *not* initialize Python or resolve module proxies
  bool is_null_xptr() const {
    SEXP refenv = get_refenv();
    SEXP xptr = reticulate_get_var_or_null(refenv, sym_pyobj);
    if (xptr == NULL)
      return false; // return false for lazy module proxy

    if(TYPEOF(xptr) == EXTPTRSXP)
      return ((PyObject*) R_ExternalPtrAddr(xptr) == NULL);
    if(xptr == R_NilValue)
      return true; // ??? manually finalized obj? ??? should never happen ???
    return false; // should never happen
  }

  bool convert() const {
    SEXP refenv = get_refenv();
    SEXP sexp = reticulate_get_var_or_null(refenv, sym_convert);
    if (sexp == NULL)
      return true;

    if(TYPEOF(sexp) == LGLSXP)
      return (bool) Rf_asLogical(sexp);

    return true;
  }

  bool simple() const {
    SEXP refenv = get_refenv();
    SEXP sexp = reticulate_get_var_or_null(refenv, sym_simple);
    if (sexp == NULL)
      return true;

    if(TYPEOF(sexp) == LGLSXP)
      return (bool) Rf_asLogical(sexp);

    return true;
  }

};

extern bool s_is_python_initialized;

class GILScope {
 private:
  PyGILState_STATE gstate;

 public:
  GILScope() {
      gstate = PyGILState_Ensure();
    }

  ~GILScope() {
     PyGILState_Release(gstate);
  }
};

inline void python_object_finalize(SEXP object) {
  if (is_py_finalized) return;
  GILScope gilscope;
  PyObject* pyObject = (PyObject*)R_ExternalPtrAddr(object);
  if (pyObject != NULL)
    Py_DecRef(pyObject);
}

// define a PythonException struct that we can use to throw an
// exception from C++ code. The class contains an SEXP with an R condition
// object that can be used to generate an R error condition.
struct PythonException {
  SEXP condition;
  PythonException(SEXP condition_) : condition(condition_) {}
};



// This custom END_RCPP is effectively identical to upstream
// except for the addition of one additional catch block, which
// we use to generate custom R conditions from Python exceptions.
// Limitations of the macro preprocessor make it difficult to
// do this in a more elegant way.

#undef END_RCPP
#define END_RCPP                                                            \
  }                                                                         \
  catch (PythonException & __ex__) {                                        \
    rcpp_output_type = 2;                                                   \
    rcpp_output_condition = __ex__.condition;                               \
  }                                                                         \
  catch (Rcpp::internal::InterruptedException & __ex__) {                   \
    rcpp_output_type = 1;                                                   \
  }                                                                         \
  catch (Rcpp::LongjumpException & __ex__) {                                \
    rcpp_output_type = 3;                                                   \
    rcpp_output_condition = __ex__.token;                                   \
  }                                                                         \
  catch (Rcpp::exception & __ex__) {                                        \
    rcpp_output_type = 2;                                                   \
    rcpp_output_condition = PROTECT(rcpp_exception_to_r_condition(__ex__)); \
    ++nprot;                                                                \
  }                                                                         \
  catch (std::exception & __ex__) {                                         \
    rcpp_output_type = 2;                                                   \
    rcpp_output_condition = PROTECT(exception_to_r_condition(__ex__));      \
    ++nprot;                                                                \
  }                                                                         \
  catch (...) {                                                             \
    rcpp_output_type = 2;                                                   \
    rcpp_output_condition =                                                 \
        PROTECT(string_to_try_error("c++ exception (unknown reason)"));     \
    ++nprot;                                                                \
  }                                                                         \
  if (rcpp_output_type == 1) {                                              \
    Rf_onintr();                                                            \
  }                                                                         \
  if (rcpp_output_type == 2) {                                              \
    SEXP expr = PROTECT(Rf_lang2(stop_sym, rcpp_output_condition));         \
    ++nprot;                                                                \
    Rf_eval(expr, R_BaseEnv);                                               \
  }                                                                         \
  if (rcpp_output_type == 3) {                                              \
    Rcpp::internal::resumeJump(rcpp_output_condition);                      \
  }                                                                         \
  UNPROTECT(nprot);                                                         \
  return R_NilValue;

#endif // RETICULATE_TYPES_H
