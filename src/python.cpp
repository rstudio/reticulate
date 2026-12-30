
#include "libpython.h"

#define RCPP_NO_MODULES
#define RCPP_NO_SUGAR

#include <Rcpp.h>
#include <Rcpp/unwindProtect.h>
using namespace Rcpp;

#include "r_api.h"
#include "signals.h"
#include "reticulate_types.h"
#include "common.h"

#include "event_loop.h"
#include "tinythread.h"
#include "pending_py_calls_notifier.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <time.h>

#ifndef _WIN32
#include <dlfcn.h>
#include <pthread.h>
#else
#define WIN32_LEAN_AND_MEAN 1
#include <windows.h>
#endif

using namespace reticulate::libpython;

SEXP ns_reticulate;

inline SEXP reticulate_get_ns_var(const char* name) {
  return reticulate_get_var(Rf_install(name), ns_reticulate);
}

int _Py_Check(PyObject* o) {
  // default impl we assign to some Python api functions until we've initialized Python;
  return 0;
}


PyGILState_STATE _initialize_python_and_PyGILState_Ensure() {
  Function initialize_python(reticulate_get_ns_var("ensure_python_initialized"));
  initialize_python();
  return PyGILState_Ensure();
}

SEXP sym_pyobj;
SEXP sym_py_object;
SEXP sym_simple;
SEXP sym_convert;

SEXP r_func_py_filter_classes;
SEXP r_func_get_r_trace;
SEXP py_call_body;
SEXP r_func_list2;
SEXP r_func_r_to_py;
SEXP r_func_py_to_r;
SEXP r_func_convert_callback_arg;
SEXP r_func_py_to_r_wrapper;
SEXP r_func_pandas_category_labels;
SEXP r_func_r_convert_dataframe_column;
SEXP r_func_has_r_to_py_integer64_method;
SEXP r_func_bit64_load_error;
SEXP r_func_py_resolve_module_proxy;

#ifdef _WIN32
DWORD s_main_thread;
#else
pthread_t s_main_thread;
#endif

void initialize_main_thread() {
#ifdef _WIN32
  s_main_thread = GetCurrentThreadId();
#else
  s_main_thread = pthread_self();
#endif
}

static SEXP py_call_as_r(SEXP, SEXP, SEXP, SEXP);

// [[Rcpp::init]]
void reticulate_init(DllInfo *dll) {
  // Rcpp registers the .Call routines. Register the .External2 entry here.
  const R_ExternalMethodDef methods[] = {
    {".reticulate_py_call_as_r", (DL_FUNC) &py_call_as_r, 1},
    {NULL, NULL, 0}
  };
  R_registerRoutines(dll, NULL, NULL, NULL, methods);
  R_useDynamicSymbols(dll, static_cast<Rboolean>(false));

  // before python is initialized, make these symbols safe to call (always return false)
  PyIter_Check = &_Py_Check;
  PyCallable_Check = &_Py_Check;
  PyGILState_Ensure = &_initialize_python_and_PyGILState_Ensure;
  // Py_MakePendingCallsRun = &_Py_Check;

  sym_py_object = Rf_install("py_object");
  sym_simple = Rf_install("simple");
  sym_convert = Rf_install("convert");
  sym_pyobj = Rf_install("pyobj");

  ns_reticulate = reticulate_find_namespace("reticulate");

  r_func_py_filter_classes = reticulate_get_ns_var("py_filter_classes");
  py_call_body = reticulate_get_ns_var("py_call_body");
  r_func_list2 = Rf_findFun(Rf_install("list2"), ns_reticulate);
  r_func_r_to_py = reticulate_get_ns_var("r_to_py");
  r_func_py_to_r = reticulate_get_ns_var("py_to_r");
  r_func_convert_callback_arg = reticulate_get_ns_var("convert_callback_arg");
  r_func_py_to_r_wrapper = reticulate_get_ns_var("py_to_r_wrapper");
  r_func_pandas_category_labels = reticulate_get_ns_var("pandas_category_labels");
  r_func_get_r_trace = reticulate_get_ns_var("get_r_trace");
  r_func_r_convert_dataframe_column = reticulate_get_ns_var("r_convert_dataframe_column");
  r_func_has_r_to_py_integer64_method = reticulate_get_ns_var("has_r_to_py_integer64_method");
  r_func_bit64_load_error = reticulate_get_ns_var("bit64_load_error");
  r_func_py_resolve_module_proxy = reticulate_get_ns_var("py_resolve_module_proxy");

  initialize_main_thread();
}

inline
bool is_main_thread() {
  // Avoid TinyThread's mutex and map lookups for native thread IDs.
#ifdef _WIN32
  return s_main_thread == GetCurrentThreadId();
#else
  return pthread_equal(s_main_thread, pthread_self());
#endif
}

// track whether this is an interactive session
bool s_isInteractive = false;
bool is_interactive() {
  return s_isInteractive;
}

// appended to Python error messages; computed by R when the namespace is loaded
// rather than while formatting the first error, which it could re-enter (#1935)
std::string s_error_hint;

// track whether we have required numpy
std::string s_numpy_load_error;
bool haveNumPy() {
  return s_numpy_load_error.empty();
}

bool requireNumPy() {
  if (!haveNumPy())
    stop("Required version of NumPy not available: " + s_numpy_load_error);
  return true;
}

bool isPyArray(PyObject* object) {
  if (!haveNumPy()) return false;

  return PyArray_Check(object);
}

bool isPyArrayScalar(PyObject* object) {
  if (!haveNumPy()) return false;

  return PyArray_CheckScalar(object);
}

// static buffers for Py_SetProgramName / Py_SetPythonHome
std::wstring s_python;
std::wstring s_pythonhome;



// helper to convert std::string to std::wstring
std::wstring to_wstring(const std::string& str) {
  std::wstring ws = std::wstring(str.size(), L' ');
  ws.resize(std::mbstowcs(&ws[0], str.c_str(), str.size()));
  return ws;
}

// helper to convert std::wstring to std::string
std::string to_string(const std::wstring& ws) {
  int maxnchar = ws.size() * 4;
  char *buffer = (char*) malloc(sizeof(char) * maxnchar);
  int nchar = wcstombs(buffer, ws.c_str(), maxnchar);
  std::string s(buffer, nchar);
  free(buffer);
  return s;
}


// forward declare error handling utility
SEXP py_fetch_error(bool maybe_reuse_cached_r_trace = false);


const char *r_object_string = "r_object";

// wrap an R object in a longer-lived python object "capsule"
SEXP py_capsule_read(PyObject* capsule) {

  SEXP object = (SEXP) PyCapsule_GetPointer(capsule, r_object_string);
  if (object == NULL)
    throw PythonException(py_fetch_error());

  // Rcpp_precious_preserve() returns a cell of a doubly linked list
  // with the original object preserved in the cell TAG().
  return TAG(object);

}


int free_sexp(void* sexp) {
  // wrap Rcpp_precious_remove() to satisfy
  // Py_AddPendingCall() signature and return value requirements
  Rcpp_precious_remove((SEXP) sexp);
  return 0;
}

void Rcpp_precious_remove_main_thread(SEXP object) {
  if (is_main_thread()) {
    return Rcpp_precious_remove(object);
  }

  // #Py_AddPendingCall can fail sometimes, so we retry a few times
  const size_t wait_ms = 100;
  size_t waited_ms = 0;
  while (Py_AddPendingCall(free_sexp, object) != 0) {

    tthread::this_thread::sleep_for(tthread::chrono::milliseconds(wait_ms));

    // increment total wait time and print a warning every 60 seconds
    waited_ms += wait_ms;
    if ((waited_ms % 60000) == 0)
        PySys_WriteStderr("Waiting to schedule object finalizer on main R interpreter thread...\n");
    else if (waited_ms > 60000 * 2) {
        // if we've waited more than 2 minutes, something is wrong
        PySys_WriteStderr("Error: unable to register R object finalizer on main thread\n");
        return;
    }
  }
}

void py_capsule_free(PyObject* capsule) {

  SEXP object = (SEXP)PyCapsule_GetPointer(capsule, r_object_string);
  if (object == NULL)
    throw PythonException(py_fetch_error());

  // the R api access must be from the main thread
  Rcpp_precious_remove_main_thread(object);
}

PyObject* py_capsule_new(SEXP object) {

  if(TYPEOF(object) == EXTPTRSXP &&
     R_ExternalPtrAddr(object) == NULL)
      stop("Invalid pointer");

  // if object == R_NilValue, this is a no-op, R_NilValue is reflected back.
  object = Rcpp_precious_preserve(object);

  return PyCapsule_New((void *)object, r_object_string, py_capsule_free);

}

static PyObject* get_optional_attr(PyObject* object, const char* name) {
  PyObject* attr;
  if (PyObject_GetOptionalAttrString(object, name, &attr) < 0)
    PyErr_Clear();
  return attr;
}

static PyObject* get_attr(PyObject* object, const char* name) {
  PyObject* attr = PyObject_GetAttrString(object, name);
  if (attr == NULL)
    throw PythonException(py_fetch_error());
  return attr;
}

bool is_r_object_capsule(PyObject* capsule) {
  return PyCapsule_IsValid(capsule, r_object_string);
}

static PyObject* r_primitive_type = nullptr;

bool is_r_primitive(PyObject* x) {
  // Match the exact type so Python decorators and subclasses keep their behavior.
  return Py_TYPE(x) == reinterpret_cast<PyTypeObject*>(r_primitive_type);
}

// helper class for ensuring decref of PyObject in the current scope
template <typename T>
class PyPtr {

public:

  // attach on creation, decref on destruction
  PyPtr()
    : object_(NULL)
  {
  }

  explicit PyPtr(T* object)
    : object_(object)
  {
  }

  virtual ~PyPtr()
  {
    if (object_ != NULL) {
      Py_DecRef((PyObject*) object_);
    }
  }

  operator T*() const
  {
    return object_;
  }

  T* get() const
  {
    return object_;
  }

  void assign(T* object)
  {
    object_ = object;
  }

  T* detach()
  {
    T* object = object_;
    object_ = NULL;
    return object;
  }

  bool is_null() const
  {
    return object_ == NULL;
  }

private:

  // prevent copying
  PyPtr(const PyPtr&);
  PyPtr& operator=(const PyPtr&);

  // underlying object
  T* object_;
};

typedef PyPtr<PyObject> PyObjectPtr;
typedef PyPtr<PyArray_Descr> PyArray_DescrPtr;

// Borrow the input bytes or keep the UTF-8 encoding alive while reading it.
struct PyStringBuffer {
  PyObjectPtr utf8;
  char* data;
  Py_ssize_t size;

  explicit PyStringBuffer(PyObject* str) {
    if (PyUnicode_Check(str)) {
      utf8.assign(PyUnicode_AsEncodedString(str, NULL, "ignore"));
      if (utf8.is_null())
        throw PythonException(py_fetch_error());
      str = utf8.get();
    }

    if (PyBytes_AsStringAndSize(str, &data, &size) == -1)
      throw PythonException(py_fetch_error());
  }

  void check_utf8() const {
    // ASCII needs no decoding. Let Python validate the rest strictly.
    const char* p = data;
    const char* end = data + size;
    while (p < end && static_cast<unsigned char>(*p) < 0x80)
      ++p;
    if (p == end)
      return;

    PyObjectPtr decoded(PyUnicode_DecodeUTF8(p, end - p, NULL));
    if (!decoded.is_null())
      return;
    if (!PyErr_ExceptionMatches(PyExc_UnicodeDecodeError))
      throw PythonException(py_fetch_error());
    PyErr_Clear();
    stop("Invalid UTF-8 in a NumPy byte string. Use `convert = FALSE` to keep "
         "the Python object. For each byte string `x`, use "
         "`as.character(x, encoding = \"latin1\")` for Latin-1 text or "
         "`as.raw(x)` for the original bytes.");
  }

  SEXP to_r(bool truncate_at_nul) const {
    if (size > INT_MAX)
      stop("R character strings are limited to 2^31-1 bytes");
    int len = static_cast<int>(size);
    // An embedded NUL error from R would bypass C++ destructors.
    const char* nul = static_cast<const char*>(std::memchr(data, '\0', len));
    if (nul) {
      if (!truncate_at_nul)
        throw Rcpp::embedded_nul_in_string();
      len = static_cast<int>(nul - data);
    }
    if (utf8.is_null())
      check_utf8();
    return Rf_mkCharLenCE(data, len, CE_UTF8);
  }
};

std::string as_std_string(PyObject* str) {
  PyStringBuffer buffer(str);
  return std::string(buffer.data, buffer.size);
}

SEXP as_r_char(PyObject* str) {
  return PyStringBuffer(str).to_r(/*truncate_at_nul=*/false);
}

// R names have historically stopped at the first NUL.
SEXP as_r_name(PyObject* str) {
  return PyStringBuffer(str).to_r(/*truncate_at_nul=*/true);
}

PyObject* as_python_str(SEXP strSEXP, bool handle_na=false) {
  if (handle_na && strSEXP == NA_STRING) {
    Py_IncRef(Py_None);
    return Py_None;
  }

  PyObject* value = PyUnicode_FromString(Rf_translateCharUTF8(strSEXP));
  if (value == NULL)
    throw PythonException(py_fetch_error());
  return value;
}

PyObject* as_python_str(const std::string& str) {
  return PyUnicode_FromString(str.c_str());
}

const char* as_python_dict_key(SEXP key) {
  cetype_t encoding = Rf_getCharCE(key);
  if (encoding == CE_BYTES)
    stop("Cannot convert an R list name with \"bytes\" encoding to a Python dictionary key.");

  const char* name = Rf_translateCharUTF8(key);
  if (name == CHAR(key))
    return name;

  // R escapes undecodable bytes as e.g. "<e9>", also a possible literal
  // key. Compare with a translation that drops those bytes. Count characters
  // because R's two APIs can map Latin-1 punctuation to different code points.
  auto nchars = [](const char* s) {
    size_t n = 0;
    for (; *s; ++s)
      n += (*s & 0xc0) != 0x80; // count UTF-8 leading bytes
    return n;
  };
  if (nchars(name) != nchars(Rf_reEnc(CHAR(key), encoding, CE_UTF8, 0)))
    stop("Cannot convert an R list name to UTF-8 without changing it.");
  return name;
}

// The NumPy type used for conversion to R, or -1 for unsupported types.
int narrow_array_typenum(int typenum) {

  switch(typenum) {
  // logical
  case NPY_BOOL:
    typenum = NPY_BOOL;
    break;
    // integer
  case NPY_BYTE:
  case NPY_UBYTE:
  case NPY_SHORT:
  case NPY_USHORT:
  case NPY_INT:
    typenum = NPY_INT;
    break;
  case NPY_LONG:
    typenum = sizeof(long) == sizeof(int) ? NPY_INT : NPY_DOUBLE;
    break;
    // double
  case NPY_UINT:
  case NPY_ULONG:
  case NPY_ULONGLONG:
  case NPY_LONGLONG:
  case NPY_HALF:
  case NPY_FLOAT:
  case NPY_DOUBLE:
    typenum = NPY_DOUBLE;
    break;

    // complex
  case NPY_CFLOAT:
  case NPY_CDOUBLE:
    typenum = NPY_CDOUBLE;
    break;

  // Keep these types for their dedicated converters.
  case NPY_DATETIME:
  case NPY_STRING:
  case NPY_UNICODE:
  case NPY_OBJECT:
  case NPY_VSTRING:
  case NPY_VOID:
    break;

    // unsupported
  default:
    typenum = -1;
    break;
  }

  return typenum;
}

npy_intp PyArray_ITEMSIZE(PyArrayObject* array) {
  PyArray_Descr *descr = PyArray_DESCR(array);
  switch (PyArray_RUNTIME_VERSION) {
  case NPY_VERSION_2:
    return ((_PyArray_DescrNumPy2*)descr)->elsize;
  case NPY_VERSION_1:
    return ((_PyArray_DescrNumPy1*)descr)->elsize;
  default:
    return -1;
  }
}

int narrow_array_typenum(PyArray_Descr* descr) {
  return narrow_array_typenum(descr->type_num);
}

// bit64::integer64 stores the bits of a C int64 in each double, with
// INT64_MIN as NA. NumPy's int64 is NPY_LONGLONG where long has 32 bits.
constexpr int kNpyInt64 = sizeof(long) == 8 ? NPY_LONG : NPY_LONGLONG;

static inline bool is_integer64(SEXP x) {
  return TYPEOF(x) == REALSXP && Rf_isObject(x) && Rf_inherits(x, "integer64");
}

// Subclasses keep their S3 methods. I() alone doesn't need them.
static inline bool is_plain_integer64(SEXP x) {
  if (!is_integer64(x))
    return false;
  R_xlen_t n = Rf_xlength(Rf_getAttrib(x, R_ClassSymbol));
  return n == 1 || (n == 2 && Rf_inherits(x, "AsIs"));
}

// Copy the bits. Reading the double as a number would lose them.
static inline int64_t read_int64(double x) {
  int64_t value;
  std::memcpy(&value, &x, sizeof(value));
  return value;
}

static PyObject* py_int64(int64_t value) {
  PyObject* out = PyLong_FromLongLong(value);
  if (out == NULL)
    throw PythonException(py_fetch_error());
  return out;
}

static inline void write_int64(double* x, int64_t value) {
  std::memcpy(x, &value, sizeof(value));
}

static inline bool is_numpy_int64(int typenum) {
  return typenum == NPY_LONGLONG || (sizeof(long) == 8 && typenum == NPY_LONG);
}

// options(reticulate.int64_as_bit64 = TRUE) converts Python's signed 64-bit
// integers to integer64. Read the option on every call.
static bool int64_as_bit64_enabled() {
  static SEXP sym = Rf_install("reticulate.int64_as_bit64");
  SEXP value = Rf_GetOption1(sym);
  return Rf_isLogical(value) && Rf_xlength(value) == 1 &&
    LOGICAL_ELT(value, 0) == TRUE;
}

// Defined below, with the callback conversion state it needs.
static void ensure_bit64_loaded();

static void set_integer64_class(SEXP x) {
  Shield<SEXP> cls(Rf_mkString("integer64"));
  Rf_setAttrib(x, R_ClassSymbol, cls);
}

static SEXP make_integer64_scalar(int64_t value) {
  ensure_bit64_loaded();
  NumericVector out = no_init(1);
  write_int64(REAL(out), value);
  set_integer64_class(out);
  return out;
}

bool is_numpy_str(PyObject* x) {
  if (!isPyArrayScalar(x))
    return false; // ndarray or other, not string

  PyArray_DescrPtr descrPtr(PyArray_DescrFromScalar(x));
  int typenum = narrow_array_typenum(descrPtr);
  return (typenum == NPY_STRING || typenum == NPY_UNICODE);
}

bool is_python_str(PyObject* x) {
  return PyUnicode_Check(x) || is_numpy_str(x);
}

void set_stringified_name(SEXP names, R_xlen_t i, PyObject* key) {
  PyObjectPtr str(PyObject_Str(key));
  if (str.is_null())
    throw PythonException(py_fetch_error());
  SET_STRING_ELT(names, i, as_r_name(str));
}

void set_key_name(SEXP names, R_xlen_t i, PyObject* key) {
  if (is_python_str(key))
    SET_STRING_ELT(names, i, as_r_name(key));
  else
    set_stringified_name(names, i, key);
}

// check whether a PyObject is None
bool py_is_none(PyObject* object) {
  return object == Py_None;
}

// convenience wrapper for PyImport_Import
PyObject* py_import(const std::string& module) {
  PyObjectPtr module_str(as_python_str(module));
  return PyImport_Import(module_str);
}


class PyErrorScopeGuard {
private:
  PyObject *er_type, *er_value, *er_traceback;
  bool pending_restore;

public:
  PyErrorScopeGuard() {
    PyErr_Fetch(&er_type, &er_value, &er_traceback);
    pending_restore = true;
  }

  void release(bool restore = false) {
    if (restore)
      PyErr_Restore(er_type, er_value, er_traceback);
    pending_restore = false;
  }

  ~PyErrorScopeGuard() {
    if (pending_restore)
      PyErr_Restore(er_type, er_value, er_traceback);
  }
};
// copied directly from purrr; used to call rlang::trace_back() in
// py_fetch_error() in such a way that it doesn't introduce a new
// frame in returned traceback
SEXP current_env(void) {
  static SEXP call = []() {

    // `sys.frame(sys.nframe())` doesn't work because `sys.nframe()`
    // returns the number of the frame in which evaluation occurs. It
    // doesn't return the number of frames on the stack. So we'd need
    // to evaluate it in the last frame on the stack which is what we
    // are looking for to begin with. We use instead this workaround:
    // Call `sys.frame()` from a closure to push a new frame on the
    // stack, and use negative indexing to get the previous frame.
    SEXP fn = PROTECT(R_ParseEvalString("function() sys.frame(-1)", R_BaseEnv));
    SEXP call = Rf_lang1(fn);
    R_PreserveObject(call);

    UNPROTECT(1);
    return call;
  }();

  // Rf_PrintValue(get_r_trace(false, false));

  return Rf_eval(call, R_BaseEnv);
}

static inline
SEXP eval_call(SEXP r_func, SEXP arg) {
  RObject cl(Rf_lang2(r_func, arg));
  return Rcpp_fast_eval(cl, ns_reticulate);
}

static inline
SEXP eval_call(SEXP r_func, SEXP arg1, SEXP arg2) {
  RObject cl(Rf_lang3(r_func, arg1, arg2));
  return Rcpp_fast_eval(cl, ns_reticulate);
}

// static inline
// SEXP eval_call(SEXP r_func, SEXP arg1, bool arg2) {
//   return eval_call(r_func, arg1, Rf_ScalarLogical(arg2));
// }

// static inline
// SEXP eval_call_in_userenv(SEXP r_func, SEXP arg) {
//   RObject cl(Rf_lang2(r_func, arg));
//   return Rcpp_fast_eval(cl, current_env());
//   // this sometimes returns the reticulate ns env
//   // we need a new func, current_user_env(), that walks the frames, skipping reticulate ns frames.
// }

// static inline
// SEXP eval_call_in_userenv(SEXP r_func, SEXP arg1, SEXP arg2) {
//   SEXP cl = Rf_lang3(r_func, arg1, arg2);
//   RObject cl_(cl); // protect
//   return Rcpp_fast_eval(cl, current_env());
// }


bool s_is_python_initialized = false;
bool s_was_python_initialized_by_reticulate = false;

// [[Rcpp::export]]
bool was_python_initialized_by_reticulate() {
  return s_was_python_initialized_by_reticulate;
}

namespace {
const std::string PYTHON_BUILTIN = "python.builtin";
const std::string UNRESOLVABLE_NAME = "<missing-python-type-name>";

class ScopedAssign {
    bool& flag;
    bool oldValue;
public:
    explicit ScopedAssign(bool* f, bool newValue) : flag(*f), oldValue(*f) {
        flag = newValue;
    }
    ~ScopedAssign() {
        flag = oldValue;
    }
};

std::string get_module_name(PyObject* classPtr) {
    // Can't throw exceptions here, since we call this while unwinding due to an exception.
    PyObject* moduleObj;
    switch (PyObject_GetOptionalAttrString(classPtr, "__module__", &moduleObj)) {
    case 1: break;
    case 0: return "";
    case -1:
      // REprintf("fetching __module__ raised exception\n");
      // if (PyErr_Occurred()) PyErr_Print();
      PyErr_Clear();
      return "";
    }

    PyObjectPtr modulePtr(moduleObj);
    if (PyUnicode_Check(moduleObj)) {
      const char* moduleStr = PyUnicode_AsUTF8(moduleObj);
      if (moduleStr == NULL) {
        // if (PyErr_Occurred()) PyErr_Print();
        // REprintf("as_r_class(): failed to convert __module__ unicode object to string\n");
        PyErr_Clear();
        return "";
      }
      if (strcmp(moduleStr, "builtins") == 0) {
        return PYTHON_BUILTIN;
      } else {
        std::string module(moduleStr);
        return module;
      }
    }

    if (PyBytes_Check(moduleObj)) {
      // I'm pretty sure this only happened in Python 2, but we keep the check in case not.
      Py_ssize_t size;
      char* moduleStr;
      if (PyBytes_AsStringAndSize(moduleObj, &moduleStr, &size) == 0) {
        if (strcmp(moduleStr, "__builtin__") == 0) {
          return PYTHON_BUILTIN;
        }
        std::string module(moduleStr, size);
        return module;
      }
      if (PyErr_Occurred()) PyErr_Print();
      REprintf("as_r_class: failed to convert __module__ bytes object to string\n");
      return "";
    }

    // Fallback, if type(class) != type (i.e., it's a metaclass),
    // try to to fetch type(class).__module__. But make sure we're not recursing more than once
    static bool recursing = false;
    if (!recursing && !PyType_CheckExact(classPtr)) {
      auto _recursion_guard = ScopedAssign(&recursing, true);
      return get_module_name((PyObject*) Py_TYPE(classPtr));
    }

    // if (PyErr_Occurred()) PyErr_Print();
    // REprintf("__module__ not a string\n");
    // fallback for when __module__ is not a python string, or resolvable
    // from type(cls).__module__.
    // Note, we don't want to throw an exception here, as this is a hot code path
    // excercised heavily when already handling exceptions.
    return "";
}

std::string get_class_name(PyObject* classPtr) {
    // Can't throw exceptions here, since we call this while unwinding due to an exception.
    PyObject* nameObj;
    switch (PyObject_GetOptionalAttrString(classPtr, "__name__", &nameObj)) {
    case 1: break;
    case 0: return UNRESOLVABLE_NAME;
    case -1:
        // REprintf("fetching __name__ raised exception\n");
        // if (PyErr_Occurred()) PyErr_Print();
        PyErr_Clear();
        return UNRESOLVABLE_NAME;
    }

    PyObjectPtr namePtr(nameObj);
    if (PyUnicode_Check(nameObj)) {
        const char* nameStr = PyUnicode_AsUTF8(nameObj);
        if (nameStr == NULL) {
            // if (PyErr_Occurred()) PyErr_Print();
            // REprintf("as_r_class(): failed to convert __name__ unicode object to string\n");
            PyErr_Clear();
            return UNRESOLVABLE_NAME;
        }
        std::string name(nameStr);
        return name;
    }

    // if (PyErr_Occurred()) PyErr_Print();
    // REprintf("__name__ not a string\n");
    PyErr_Clear();
    return UNRESOLVABLE_NAME;
}

}  // anonymous namespace

std::string as_r_class(PyObject* classObj) {
    std::string module(get_module_name(classObj));
    std::string name(get_class_name(classObj));

    return module.empty() ? name : module + '.' + name;
}

SEXP py_class_names(PyObject* object, bool exception) {

  // Py_TYPE() usually returns a borrowed reference to object.__class__
  // but can differ if __class__ was modified after the object was created.
  // (e.g., wrapt.ObjectProxy(dict()), as encountered in
  // tensorflow.python.trackable.data_structures._DictWrapper)
  // In CPython, the definition of Py_TYPE() changed in Python 3.10
  // from a macro with no return type to a inline static function returning PyTypeObject*.
  // for back compat, we continue to define Py_TYPE as a macro in reticulate/src/libpython.h

  // Note in Python 3.13, building the class character vector for
  // `wrapt.ObjectProxy()` instances broke/changed yet again. Attribute access and
  // metaclass construction in Python 3.13 has changed, because support for
  // classmethod descriptors was removed. In Python 3.13, when iterating
  // over [cls.__module__ in inspect.getmro(type(obj))], the __module__
  // objects are `property` objects that can't be evaluated (not bound to an
  // instance, and, evaluating them anyway with property.fget(obj) raises
  // an exception.
  //
  // It seems that in 3.13, when defining a class that subclasses a class that
  // uses a metaclass, like `class Foo(wrapt.ObjectProxy): pass`,
  // there is then no way to get back the actual Foo.__module__, only the
  // module name of the proxied object instance, with the appropriate gymnastics.
  //
  // TensorFlow 2.18 does not yet support Python 3.13, and hopefully this will
  // sort itself out upstream before we have to accomodate for it here.
  //
  // We might end up needing to compare if `type(obj) == obj.__class__`, and if not,
  // we will need to concat the class names derived from both. So that, given
  //   class Dict(wrapt.ObjectProxy): pass; d = Dict({})
  // Ideally, we generate an R class vector for d:
  //   __main__.Dict, wrapt.wrappers.ObjectProxy, python.builtin.dict, python.builtin.object
  // It's not clear this is possible yet without direct comparison of `id` to a reified `wrapt.ObjectProxy`,
  // (and special-casing support for wrapt.ObjectProxy, not metaclasses in general)
  // and doing that efficiently and robustly on this hot code path is not worth the effort yet.
  // Will wait for TF 2.19 and see if this sorts itself out upstream.

  PyObject* type = (PyObject*) Py_TYPE(object);
  if (type == NULL) {

    // this code path gets heavily excercised by py_fetch_error()
    // Something going wrong here, then py_fetch_error() will be of no help.
    // Fortunatly, an Exception here should be an exceedingly rare occurance.
    if (PyErr_Occurred()) PyErr_Print();
    Rcpp::stop("Unable to resolve PyObject type.");
  }

  // call inspect.getmro to get the class and it's bases in
  // method resolution order
  static PyObject* getmro = []() -> PyObject* {
    PyObjectPtr inspect(py_import("inspect"));
    if (inspect.is_null())
      throw PythonException(py_fetch_error());

    PyObject* getmro = PyObject_GetAttrString(inspect, "getmro");
    if (getmro == NULL)
      throw PythonException(py_fetch_error());

    return getmro;
  }();

  PyObjectPtr classes(PyObject_CallFunctionObjArgs(getmro, type, NULL));
  if (classes.is_null()) {
    if (PyErr_Occurred()) PyErr_Print();
    Rcpp::stop("Exception raised by 'inspect.getmro(<pyobj>)'; unable to build R 'class' attribute");
  }

  // start adding class names
  std::vector<std::string> classNames;

  Py_ssize_t len = PyTuple_Size(classes);
  classNames.reserve(len+2);
  // +2 to possibly add python.builtin.object and python.builtin.iterator,
  // or "error" and "condition"

  // add the bases to the R class attribute
  for (Py_ssize_t i = 0; i < len; i++) {
    PyObject* base = PyTuple_GetItem(classes, i); // borrowed
    classNames.push_back(as_r_class(base));
  }

  // add python.builtin.object if we don't already have it
  if (classNames.empty() || classNames.back() != "python.builtin.object") {
    // typically already there for exceptions (most objects, actually)
    classNames.push_back("python.builtin.object");
  }

  // if it's an iterator, include python.builtin.iterator, before python.builtin.object
  if(PyIter_Check(object))
    classNames.insert(classNames.end() - 1, "python.builtin.iterator");

  // if it's a BaseException instance, append "error"/"interrupt" and "condition"
  if (exception) {
    if (PyErr_GivenExceptionMatches(type, PyExc_KeyboardInterrupt))
      classNames.push_back("interrupt");
    else
      classNames.push_back("error");
    classNames.push_back("condition");
  }

  RObject classNames_robj = Rcpp::wrap(classNames); // convert + protect
  RObject out = eval_call(r_func_py_filter_classes, (SEXP) classNames_robj);
  return out;
}


SEXP py_class_names(PyObject* object) {
  return py_class_names(object, (bool) PyExceptionInstance_Check(object));
}


SEXP new_refenv(SEXP parent) {
#if defined(R_VERSION) && R_VERSION >= R_Version(4, 1, 0)
  return R_NewEnv(parent, /*hash =*/ false, /*size =*/ 0);
#else
  static SEXP new_env = Rf_install("new.env");
  RObject call(Rf_lang3(new_env, Rf_ScalarLogical(FALSE), parent));
  return Rcpp_fast_eval(call, R_BaseEnv);
#endif
}


// wrap a PyObject
// this steals a reference
PyObjectRef py_ref(PyObject* object, bool convert)
{

  // wrap
  PyObjectRef ref(object, convert);
  return ref;

}

static inline
bool inherits2(SEXP object, const char* name) {
  // like inherits in R, but iterates over the class STRSXP vector
  // in reverse, since python.builtin.object is typically at the tail.
  SEXP klass = Rf_getAttrib(object, R_ClassSymbol);
  if (TYPEOF(klass) == STRSXP) {
    for (int i = Rf_length(klass)-1; i >= 0; i--) {
      if (strcmp(CHAR(STRING_ELT(klass, i)), name) == 0)
        return true;
    }
  }
  return false;
}

bool inherits2(SEXP object, const char* name1, const char* name2) {
  // like inherits in R, but iterates over the class STRSXP vector
  // in reverse, since python.builtin.object is typically at the tail.
  SEXP klass = Rf_getAttrib(object, R_ClassSymbol);
  if (TYPEOF(klass) == STRSXP) {

    int i = Rf_length(klass)-1;

    for (; i >= 0; i--) {
      if (strcmp(CHAR(STRING_ELT(klass, i)), name2) == 0) {
        // found name2, now look for name1
        for (i--; i >= 0; i--)
          if (strcmp(CHAR(STRING_ELT(klass, i)), name1) == 0)
            return true; // found name1 also
        break; // did not find name1
      }
    }
  }
  return false;
}

//' Check if a Python object is a null externalptr
//'
//' @param x Python object
//'
//' @return Logical indicating whether the object is a null externalptr
//'
//' @details When Python objects are serialized within a persisted R
//'  environment (e.g. .RData file) they are deserialized into null
//'  externalptr objects (since the Python session they were originally
//'  connected to no longer exists). This function allows you to safely
//'  check whether whether a Python object is a null externalptr.
//'
//'  The `py_validate` function is a convenience function which calls
//'  `py_is_null_xptr` and throws an error in the case that the xptr
//'  is `NULL`.
//'
//' @export
// [[Rcpp::export]]
bool py_is_null_xptr(PyObjectRef x) {
  return x.is_null_xptr();
}

//' @rdname py_is_null_xptr
//' @export
// [[Rcpp::export]]
void py_validate_xptr(PyObjectRef x)
{
    if (!x.is_null_xptr())
        return;

    if (inherits2(x, "python.builtin.module"))
    {
        if (try_py_resolve_module_proxy(x.get_refenv()))
            if (!x.is_null_xptr())
                return;
    }

    stop("Object is a null externalptr (it may have been disconnected from "
         "the session where it was created)");
}

bool option_is_true(const std::string& name) {
  SEXP valueSEXP = Rf_GetOption1(Rf_install(name.c_str()));
  return Rf_isLogical(valueSEXP) && (as<bool>(valueSEXP) == true);
}

bool traceback_enabled() {
  Function func(reticulate_get_ns_var("traceback_enabled"));
  return as<bool>(func());
}



SEXP get_current_call(void) {
  static SEXP call = []() {

    SEXP fn = PROTECT(R_ParseEvalString("function() sys.call(-1)", R_BaseEnv));

    SEXP call = Rf_lang1(fn);
    R_PreserveObject(call);

    UNPROTECT(1);
    return call;
  }();

  return Rf_eval(call, R_BaseEnv);
}

SEXP get_r_trace(bool maybe_use_cached = false) {
  // should this be eval_call_in_userenv()?
  return eval_call(r_func_get_r_trace,
                   Rf_ScalarLogical(maybe_use_cached),
                   /*trim_tail = */ Rf_ScalarInteger(true));
}

SEXP py_fetch_error(bool maybe_reuse_cached_r_trace) {

  if(!is_main_thread()) {
    GILScope _gil;
    PyErr_Print();
    PySys_WriteStderr("\nUnable to fetch R backtrace from Python thread\n"); // TODO:
    return R_NilValue;
  }

  PyObject *excType, *excValue, *excTraceback;
  PyErr_Fetch(&excType, &excValue, &excTraceback);  // we now own the PyObjects

  if (!excType) {
    Rcpp::stop("Unknown Python error.");
  }

  if (PyErr_GivenExceptionMatches(excType, PyExc_KeyboardInterrupt)) {
    // Technically, we can safely delete this if branch and let the
    // KeyboardInterrupt fall through the standard exception raising codepath.
    // Meaning, we can treat it as a regular Exception, augment it with a
    // traceback, and then signal it as an interrupt condition that also
    // inherits from "python.builtin.KeyBoardInterrupt" (signaled via
    // base::stop(<cond>) in the Rcpp wrapper).
    //
    // We intercept early here just to avoid the overhead.
    if (excTraceback) Py_DecRef(excTraceback);
    if (excValue) Py_DecRef(excValue);
    Py_DecRef(excType);

    throw Rcpp::internal::InterruptedException();
  }

  PyErr_NormalizeException(&excType, &excValue, &excTraceback);

  if (excTraceback != NULL && excValue != NULL) {
    PyException_SetTraceback(excValue, excTraceback);
    Py_DecRef(excTraceback);
  }

  PyObjectPtr pExcType(excType);  // decref on exit

  switch (PyObject_HasAttrStringWithError(excValue, "call")) {
  case 0:   { // attr missing
    // check if this exception originated in python using the `raise from`
    // statement with an exception that we've already augmented with the full
    // r_trace. (or similarly, raised a new exception inside an `except:` block
    // while it is catching an Exception that contains an r_trace). If we find
    // r_trace/r_call in a __context__ Exception, pull them forward to this
    // topmost exception.
    PyObject *context = NULL, *r_call = NULL, *r_trace = NULL;
    PyObject *excValue_tmp = excValue;

    while ((context = PyObject_GetAttrString(excValue_tmp, "__context__"))) {
      if ((r_call = PyObject_GetAttrString(context, "call"))) {
          PyObject_SetAttrString(excValue, "call", r_call);
          Py_DecRef(r_call);
      }
      if ((r_trace = PyObject_GetAttrString(context, "trace"))) {
          PyObject_SetAttrString(excValue, "trace", r_trace);
          Py_DecRef(r_trace);
      }
      excValue_tmp = context;
      Py_DecRef(context);
      if(r_call || r_trace) {
        break;
      }
    }
  }
   case -1: // Exception raised when checking for attr
     PyErr_Clear();
   case 1: // has attr
     break;
  }



  // make sure the exception object has some some attrs: call, trace
  switch (PyObject_HasAttrStringWithError(excValue, "trace")) {
  case 0: { // attr missing
    SEXP r_trace = PROTECT(get_r_trace(maybe_reuse_cached_r_trace));
    PyObject* r_trace_capsule(py_capsule_new(r_trace));
    PyObject_SetAttrString(excValue, "trace", r_trace_capsule);
    Py_DecRef(r_trace_capsule);
    UNPROTECT(1);
  }
  case -1: // Exception raised when checking for attr
    PyErr_Clear();
  case 1: // has attr
    break;
  }

  // Otherwise, try to capture the current call.

  // A first draft of this tried using: SEXP r_call = get_last_call();
  // with get_last_call() defined in Rcpp headers. Unfortunately, that would
  // skip over the actual call of interest, and frequently return NULL
  // for shallow call stacks. So we fetch the call directly
  // using the R API.
  switch (PyObject_HasAttrStringWithError(excValue, "call")) {
  case 0: {  // attr present
    // Technically we don't need to protect call, since
    // it would already be protected by it's inclusion in the R callstack,
    // but rchk flags it anyway, and so ...
    RObject r_call( get_current_call() );
    PyObject* r_call_capsule(py_capsule_new(r_call));
    PyObject_SetAttrString(excValue, "call", r_call_capsule);
    Py_DecRef(r_call_capsule);
  }
  case -1: // Exception raised when checking for attr
    PyErr_Clear();
  case 1: // has attr
    break;
  }


  // get the cppstack, r_cppstack
  // FIXME: this doesn't seem to work, always returns NULL
  // SEXP r_cppstack = PROTECT(rcpp_get_stack_trace());
  // PyObject* r_cppstack_capsule(py_capsule_new(r_cppstack));
  // UNPROTECT(1);
  // PyObject_SetAttrString(excValue, "r_cppstack", r_cppstack_capsule);
  // Py_DecRef(r_cppstack_capsule);

  PyObjectRef cond(excValue, true);

  static SEXP sym_py_last_exception = Rf_install("py_last_exception");
  static SEXP pkg_globals = Rf_eval(Rf_install(".globals"), ns_reticulate); // eval to force PROMSXP

  Rf_defineVar(sym_py_last_exception, cond, pkg_globals);

  if (flush_std_buffers() == -1)
    warning(
        "Error encountered when flushing python buffers sys.stderr and "
        "sys.stdout");

  return cond;
}

// [[Rcpp::export]]
SEXP py_flush_output() {
  if(s_is_python_initialized) {
    GILScope _gil;
    flush_std_buffers();
  }
  return R_NilValue;
}


class PyFlushOutputOnScopeExit {
  public:
    ~PyFlushOutputOnScopeExit() {
      if (flush_std_buffers() == -1)
        warning(
          "Error encountered when flushing python buffers sys.stderr and "
          "sys.stdout");
  }
};



// Resolved when Python is initialized, before reticulate's import hook is
// installed. Importing 'traceback' while formatting the first error would run
// the hook's R callback, which can re-enter error formatting (#1935).
PyObject* s_format_exception_only = NULL;

void initialize_format_exception_only() {
  PyObjectPtr tb_module(py_import("traceback"));
  if (tb_module.is_null()) {
    PyErr_Print();
    Rcpp::stop("Failed to initialize Python; could not import traceback module");
  }

  s_format_exception_only = PyObject_GetAttrString(tb_module, "format_exception_only");
  if (s_format_exception_only == NULL) {
    PyErr_Print();
    Rcpp::stop("Failed to initialize Python; could not get traceback.format_exception_only");
  }
}

std::string conditionMessage_from_py_exception(PyObject* exc) {
  // invoke 'traceback.format_exception_only(<traceback>)'
  PyObjectPtr formatted(PyObject_CallFunctionObjArgs(
      s_format_exception_only, Py_TYPE(exc), exc, NULL));

  if (formatted.is_null()) {
    PyErr_Print();
    Rcpp::stop("Failed to format Python Exception; traceback.format_exception_only() raised an Exception");
  }

  std::string error;
  for (Py_ssize_t i = 0, n = PyList_Size(formatted); i < n; i++) {
    PyStringBuffer line(PyList_GetItem(formatted, i));
    error.append(line.data, line.size);
  }
  error += s_error_hint;

  SEXP max_msg_len_s = PROTECT(Rf_GetOption1(Rf_install("warning.length")));
  std::size_t max_msg_len(Rf_asInteger(max_msg_len_s));
  UNPROTECT(1);

  if (error.size() > max_msg_len) {
    // R has a modest byte size limit for error messages, default 1000, user
    // adjustable up to 8170. Error messages beyond the limit are silently
    // truncated. If the message will be truncated, we truncate it a little
    // better here and include a useful hint in the error message.

    std::string trunc("<...truncated...>");

    // TensorFlow since ~2.6 has been including a curated traceback as part of
    // the formatted exception message, with the most user-actionable content
    // towards the tail. Since the tail is the most useful part of the message,
    // truncate from the middle of the exception by default, after including the
    // first two lines.
    // +20 to accommodate "Error: " and similar accruals from R signal handlers.
    std::size_t reserved(trunc.size() + 20);
    std::size_t budget(max_msg_len > reserved ? max_msg_len - reserved : 0);

    std::size_t first_line_end_pos(error.find("\n"));
    std::size_t second_line_start_pos(
        first_line_end_pos == std::string::npos
            ? std::string::npos
            : error.find("\n", first_line_end_pos + 1));
    std::string head(second_line_start_pos == std::string::npos
                         ? std::string()
                         : error.substr(0, second_line_start_pos + 1));

    // The first two lines can fill the budget on their own, e.g. a SyntaxError
    // carrying a long source line. Keeping them would put the start of the
    // tail past the end of the string.
    if (head.size() > budget)
      head.clear();

    std::size_t tail_start(error.size() - (budget - head.size()));
    // Don't start the tail in the middle of a UTF-8 character.
    while (tail_start < error.size() &&
           (static_cast<unsigned char>(error[tail_start]) & 0xC0) == 0x80)
      tail_start++;

    error = head + trunc + error.substr(tail_start);
  }

  return error;
}

// [[Rcpp::export]]
std::string conditionMessage_from_py_exception(PyObjectRef exc) {
  GILScope _gil;
  return conditionMessage_from_py_exception(exc.get());
}

// Python ints are unbounded, and C long is only 32 bits on Windows.
// INT_MIN is accepted: R exports NA_integer_ as that Python int, so it
// converts back to NA_integer_.
// `x` must be a Python int, for which this extraction cannot raise.
static inline
bool py_long_as_int(PyObject* x, int* value) {
  int overflow;
  long result = PyLong_AsLongAndOverflow(x, &overflow);
  if (overflow != 0 || result < INT_MIN || result > INT_MAX)
    return false;
  *value = static_cast<int>(result);
  return true;
}

// PyLong_AsDouble rounds to the nearest double and reports overflow when
// the original Python integer is too large for a finite double.
static inline
double py_long_as_double(PyObject* x) {
  double result = PyLong_AsDouble(x);
  if (result == -1.0 && PyErr_Occurred())
    throw PythonException(py_fetch_error());
  return result;
}

// INT64_MIN is NA for integer64, so -2**63 stays a double like the Python
// ints outside the range of int64.
// `x` must be a Python int, for which this extraction cannot raise.
static inline
bool py_long_as_int64(PyObject* x, int64_t* value) {
  int overflow;
  long long result = PyLong_AsLongLongAndOverflow(x, &overflow);
  if (overflow != 0 || result == LLONG_MIN)
    return false;
  *value = static_cast<int64_t>(result);
  return true;
}

// Convert a list of Python ints to an R double vector. The first `n_done`
// elements were already converted to `done`; reuse them rather than
// extracting those Python integers again. INT_MIN stays missing.
static
SEXP py_int_list_as_double(PyObject* x, const int* done, Py_ssize_t n_done) {
  Py_ssize_t len = PyList_Size(x);
  Rcpp::NumericVector vec = no_init(len);
  for (Py_ssize_t i = 0; i<n_done; i++)
    vec[i] = done[i] == NA_INTEGER ? NA_REAL : done[i];
  for (Py_ssize_t i = n_done; i<len; i++) {
    double value = py_long_as_double(PyList_GetItem(x, i));
    vec[i] = value == NA_INTEGER ? NA_REAL : value;
  }
  return vec;
}

// Like py_int_list_as_double(), for options(reticulate.int64_as_bit64 = TRUE).
// INT_MIN stays missing. If any value is outside the range of integer64, the
// list becomes a double vector as usual.
static
SEXP py_int_list_as_integer64(PyObject* x, const int* done, Py_ssize_t n_done) {
  Py_ssize_t len = PyList_Size(x);
  Rcpp::NumericVector vec = no_init(len);
  double* data = REAL(vec);
  for (Py_ssize_t i = 0; i<n_done; i++)
    write_int64(&data[i], done[i] == NA_INTEGER ? INT64_MIN : done[i]);
  for (Py_ssize_t i = n_done; i<len; i++) {
    int64_t value;
    if (!py_long_as_int64(PyList_GetItem(x, i), &value))
      return py_int_list_as_double(x, done, n_done);
    write_int64(&data[i], value == NA_INTEGER ? INT64_MIN : value);
  }
  ensure_bit64_loaded();
  set_integer64_class(vec);
  return vec;
}

// check whether the PyObject can be mapped to an R scalar type
int r_scalar_type(PyObject* x) {

  if (PyBool_Check(x))
    return LGLSXP;

  // integer
  else if (PyLong_Check(x))
    return INTSXP;

  // double
  else if (PyFloat_Check(x))
    return REALSXP;

  // complex
  else if (PyComplex_Check(x))
    return CPLXSXP;

  else if (is_python_str(x))
    return STRSXP;

  // not a scalar
  else
    return NILSXP;
}

// check whether the PyObject is a list of a single R scalar type
int scalar_list_type(PyObject* x) {

  Py_ssize_t len = PyList_Size(x);
  if (len == 0)
    return NILSXP;

  PyObject* first = PyList_GetItem(x, 0);
  int scalarType = r_scalar_type(first);
  if (scalarType == NILSXP)
    return NILSXP;

  for (Py_ssize_t i = 1; i<len; i++) {
    PyObject* next = PyList_GetItem(x, i);
    if (r_scalar_type(next) != scalarType)
      return NILSXP;
  }

  return scalarType;
}

// Return a new reference without importing the module or running __getattr__.
static PyObject* get_loaded_module_attr(PyObject* module_name, PyObject* name) {
  PyObject* module = PyDict_GetItem(PyImport_GetModuleDict(), module_name);
  // Python uses None in sys.modules to block an import.
  if (module == NULL || !PyModule_Check(module))
    return NULL;
  PyObject* value = PyDict_GetItem(PyModule_GetDict(module), name); // borrowed
  if (value)
    Py_IncRef(value);
  return value;
}

PyObject* get_pandas_singleton(PyObject* name) {
  // Compare by identity because NAType's module changes across pandas versions.
  static PyObject* pandas_name = as_python_str("pandas");
  return get_loaded_module_attr(pandas_name, name);
}

PyObject* get_pandas_na() {
  static PyObject* na_name = as_python_str("NA");
  return get_pandas_singleton(na_name);
}

#define STATIC_MODULE(module)                                      \
  const static PyObject* mod = PyImport_ImportModule(module);      \
  if (mod == NULL) {                                               \
    throw PythonException(py_fetch_error());                       \
  }                                                                \
  return const_cast<PyObject*>(mod);

PyObject* numpy () {
  STATIC_MODULE("numpy")
}

enum class TemporalType { Timestamp, Date, Duration };

RObject numpy_temporal_to_r(PyObject* x, const IntegerVector& dims,
                            TemporalType type = TemporalType::Timestamp,
                            PyObject* nulls = NULL) {
  requireNumPy();
  PyObjectPtr dtype(PyObject_GetAttrString(x, "dtype"));
  if (dtype.is_null())
    throw PythonException(py_fetch_error());
  PyObjectPtr metadata(PyObject_CallMethod(numpy(), "datetime_data", "O", dtype.get()));
  if (metadata.is_null())
    throw PythonException(py_fetch_error());
  std::string unit = as_std_string(PyTuple_GetItem(metadata, 0));
  int64_t multiplier = PyLong_AsLong(PyTuple_GetItem(metadata, 1));
  if (PyErr_Occurred())
    throw PythonException(py_fetch_error());

  PyObjectPtr normalized;
  if (unit == "Y" || unit == "M") {
    // Calendar units have no fixed duration. Let NumPy resolve them to days;
    // dates outside the datetime64[D] range are not supported here.
    normalized.assign(PyObject_CallMethod(x, "astype", "s", "datetime64[D]"));
    if (normalized.is_null())
      throw PythonException(py_fetch_error());
    x = normalized;
    unit = "D";
    multiplier = 1;
  }

  // Divide subsecond counts by an exact power of ten. Multiplying by
  // 1e-9 can round an exact midnight into the previous day.
  struct Scale { double seconds, units; };
  const static std::map<std::string, Scale> scales = {
    {"W", {604800, 1}}, {"D", {86400, 1}}, {"h", {3600, 1}},
    {"m", {60, 1}}, {"s", {1, 1}}, {"generic", {1, 1}},
    {"ms", {1, 1e3}}, {"us", {1, 1e6}}, {"ns", {1, 1e9}},
    {"ps", {1, 1e12}}, {"fs", {1, 1e15}}, {"as", {1, 1e18}}
  };
  const Scale scale = scales.at(unit);
  // Reduce the ratio before scaling large counts so equivalent dtypes
  // (e.g. 1000ps and ns) round identically.
  int64_t units = static_cast<int64_t>(scale.units);
  int64_t gcd = units;
  for (int64_t n = multiplier; n != 0; ) {
    int64_t remainder = gcd % n;
    gcd = n;
    n = remainder;
  }
  const double seconds = scale.seconds * (multiplier / gcd);
  units /= gcd;
  if (type == TemporalType::Date)
    units *= 86400;  // R dates count days since the Unix epoch.

  // Keep the integer counts until NaT has been identified. Converting them
  // to nanoseconds can overflow, and converting to double first loses the
  // distinction between NaT and nearby valid int64 values.
  PyObjectPtr counts(PyArray_FromAny(
    x, PyArray_DescrFromType(NPY_LONGLONG), 0, 0,
    NPY_ARRAY_FARRAY_RO | NPY_ARRAY_FORCECAST, NULL));
  if (counts.is_null())
    throw PythonException(py_fetch_error());
  PyArrayObject* array = (PyArrayObject*) counts.get();
  int64_t* data = (int64_t*) PyArray_DATA(array);
  R_xlen_t size = PyArray_SIZE(array);

  // Arrow can store INT64_MIN as a valid count. Only its null bitmap
  // distinguishes that value from a null converted to NumPy NaT.
  PyObjectPtr mask;
  const npy_bool* missing = NULL;
  if (nulls != NULL) {
    mask.assign(PyArray_FromAny(nulls, PyArray_DescrFromType(NPY_BOOL),
                                1, 1, NPY_ARRAY_FARRAY_RO, NULL));
    if (mask.is_null())
      throw PythonException(py_fetch_error());
    PyArrayObject* flags = (PyArrayObject*) mask.get();
    if (PyArray_SIZE(flags) != size)
      stop("Temporal values and null mask differ in length");
    missing = (const npy_bool*) PyArray_DATA(flags);
  }

  NumericVector result = no_init(size);
  for (R_xlen_t i = 0; i < size; ++i) {
    const int64_t count = data[i];
    if (missing ? missing[i] : count == INT64_MIN) {
      result[i] = NA_REAL;
      continue;
    }
    // The count can exceed the exact integer range of a double even when
    // the whole seconds fit. Divide before converting to floating point.
    result[i] = (count / units) * seconds + (count % units) * seconds / units;
  }
  if (dims.size())
    result.attr("dim") = dims;
  if (type == TemporalType::Date) {
    result.attr("class") = "Date";
  } else if (type == TemporalType::Duration) {
    result.attr("class") = "difftime";
    result.attr("units") = "secs";
  } else {
    result.attr("class") = CharacterVector::create("POSIXct", "POSIXt");
  }
  return result;
}

PyObject* pandas_arrays () {
  STATIC_MODULE("pandas.arrays")
}

static inline bool is_unicode_string(PyObject* x) {
  // Avoid a call to PyType_GetFlags() for ordinary Python strings.
  return PyUnicode_CheckExact(x) || PyUnicode_Check(x);
}

bool is_pandas_na_like(PyObject* x, PyObject* na) {
  if (x == na || x == Py_None)
    return true;
  // np.nan is not the only NaN object, for example after unpickling.
  // np.float64 is a subclass of float.
  return PyObject_TypeCheck(x, (PyTypeObject*)Py_TYPE(Py_Float)) &&
    ISNAN(PyFloat_AsDouble(x));
}

void set_string_element(SEXP rArray, int i, PyObject* pyStr, PyObject* na) {
  bool missing = !is_unicode_string(pyStr) && is_pandas_na_like(pyStr, na);
  SEXP value = missing ? NA_STRING : as_r_char(pyStr);
  SET_STRING_ELT(rArray, i, value);
}

static inline
bool py_has_attr(PyObject* x_, const char* name) {
  switch (PyObject_HasAttrStringWithError(x_, name)) {
  case 1: return true;
  case 0: return false;
  case -1:
  default:
    PyErr_Clear();
    return false;
  }
}


bool py_is_callable(PyObject* x) {
  return PyCallable_Check(x) == 1 || py_has_attr(x, "__call__");
}

// [[Rcpp::export]]
PyObjectRef py_none_impl() {
  GILScope _gil;
  Py_IncRef(Py_None);
  return py_ref(Py_None, false);
}

// [[Rcpp::export]]
bool py_is_callable(PyObjectRef x) {
  if (x.is_null_xptr())
    return false;
  GILScope _gil;
  return py_is_callable(x.get());
}

static void copy_numpy_array(PyArrayObject* array, int typenum, void* data) {
  // Skip creating a NumPy view when a linear copy suffices.
  if (PyArray_FLAGS(array) & NPY_ARRAY_F_CONTIGUOUS) {
    const PyArray_Descr* descr = PyArray_DESCR(array);
    if (descr->type_num == typenum && descr->byteorder == '=') {
      npy_intp bytes = PyArray_SIZE(array) * PyArray_ITEMSIZE(array);
      memcpy(data, PyArray_DATA(array), bytes);
      return;
    }
    if (descr->type_num == NPY_BOOL) {
      // Boolean views can use any nonzero byte for true.
      const npy_bool* src = (const npy_bool*)PyArray_DATA(array);
      int* dst = (int*)data;
      for (npy_intp i = 0, n = PyArray_SIZE(array); i < n; ++i)
        dst[i] = src[i] != 0;
      return;
    }
  }

  // Cast and reorder directly into R storage. The writable Fortran-order
  // view borrows its buffer only for the duration of this copy.
  PyObjectPtr target(PyArray_New(&PyArray_Type, PyArray_NDIM(array),
                                 PyArray_DIMS(array), typenum, NULL, data,
                                 0, NPY_ARRAY_FARRAY, NULL));
  if (target.is_null() || PyArray_CopyInto((PyArrayObject*)target.get(), array) < 0)
    throw PythonException(py_fetch_error());
}

// caches np.nditer function so we don't need to obtain it everytime we want to
// cast numpy string arrays into R objects.
PyObject* get_np_nditer() {
  static PyObject* np_nditer = []() -> PyObject* {
    PyObject* np_nditer = PyObject_GetAttrString(numpy(), "nditer");
    if (np_nditer == NULL) {
      throw PythonException(py_fetch_error());
    }
    return np_nditer;
  }();

  // Return the static np_nditer
  return np_nditer;
}


static SEXP py_get_formals(PyObject* callable);

SEXP py_callable_as_function(SEXP refenv, PyObject* object) {
  static SEXP sym_function = Rf_install("function"); // R_FunctionSymbol requires R 4.1
  static SEXP sym_callable = Rf_install(".callable");

  // Use the formals pairlist directly. as.function() would require a
  // named list and then build a second pairlist from it.
  SEXP formals = PROTECT(py_get_formals(object));
  SEXP env = PROTECT(new_refenv(ns_reticulate));
  Rf_defineVar(sym_callable, refenv, env);
  SEXP def = PROTECT(Rf_lang3(sym_function, formals, py_call_body));
  SEXP f = PROTECT(Rcpp_fast_eval(def, env));

  Rf_setAttrib(f, R_ClassSymbol, Rf_getAttrib(refenv, R_ClassSymbol));
  Rf_setAttrib(f, sym_py_object, refenv);

  UNPROTECT(4);
  return f;
}



SEXP py_to_r_wrapper(SEXP x) {
  SEXP x2 = eval_call(r_func_py_to_r_wrapper, x);
  if(x == x2) // no method, py_to_r_wrapper.default() reflects
    return(x);

  PROTECT(x2);

#if defined(R_VERSION) && R_VERSION >= R_Version(3, 6, 0)
  // Prefer the official helper when available (R 3.6+ exports DUPLICATE_ATTRIB).
  DUPLICATE_ATTRIB(x2, x);
#else
  // Fall back to copying attributes one at a time on older R versions.
  for (SEXP a = ATTRIB(x); a != R_NilValue; a = CDR(a)) {
    Rf_setAttrib(x2, TAG(a), CAR(a));
  }
#endif

  UNPROTECT(1);
  return x2;
}


SEXP py_to_r_cpp(PyObject* x, bool convert, bool simple = true);

//' Check if x is a Python object
//'
//' Checks if `x` is a Python object, more efficiently
//' than `inherits(x, "python.builtin.object")`.
//'
//' @param x An \R or Python.
//'
//' @return \code{TRUE} or \code{FALSE}.
//' @export
//' @keywords internal
// [[Rcpp::export(rng = false)]]
bool is_py_object(SEXP x) {
  if(Rf_isObject(x)) {
    switch (TYPEOF(x)) {
    case ENVSXP:
    case CLOSXP:
      return inherits2(x, "python.builtin.object");
    case VECSXP:
      return inherits2(x, "python.builtin.object", "condition");
    }
  }
  return false;
}

static bool converting_callback_args = false;

struct CallbackConversionError {
  RObject condition;
};

// Load bit64 before returning an integer64, so that the result prints and
// computes as one. If bit64 is not installed, signal an R error, or give it
// to Python while converting callback arguments so that except and finally
// blocks run.
static void ensure_bit64_loaded() {
  RObject call(Rf_lang1(r_func_bit64_load_error));
  RObject error(Rcpp_fast_eval(call, ns_reticulate));
  if (error == R_NilValue)
    return;
  if (converting_callback_args)
    throw CallbackConversionError{error};
  RObject stop(Rf_lang2(Rf_install("stop"), error));
  Rcpp_fast_eval(stop, R_BaseEnv);
}

inline SEXP py_to_r_dispatch(SEXP result, SEXP env = ns_reticulate) {
  if (!is_py_object(result))
    return result;

  // Catch errors from R methods before they unwind past the Python caller.
  // Nested conversions are already covered by the outer method's handler.
  if (converting_callback_args) {
    ScopedAssign guard(&converting_callback_args, false);
    RObject out(eval_call(r_func_convert_callback_arg, result));
    if (Rf_inherits(out, "interrupt"))
      throw Rcpp::internal::InterruptedException();
    if (Rf_inherits(out, "error"))
      throw CallbackConversionError{out};
    return VECTOR_ELT(out, 0);
  }

  RObject call(Rf_lang2(r_func_py_to_r, result));
  return Rcpp_fast_eval(call, env);
}

// convert a python object to an R object
// if we fail to convert, this creates a new reference to x
// (i.e, caller should call Py_DecRef() / PyObjectPtr.detach() for any refs caller created)
SEXP py_to_r(PyObject* x, bool convert) {
  GILScope _gil;
  if(!convert) {
    Py_IncRef(x);
    return py_ref(x, convert);
  }

  return py_to_r_dispatch(py_to_r_cpp(x, true));
}

// pytz uses zone and zoneinfo uses key. A display name or offset alone
// cannot identify a time zone.
static PyObject* timezone_identifier(PyObject* tz) {
  for (auto name : {"zone", "key"}) {
    PyObjectPtr id(get_optional_attr(tz, name));
    if (!id.is_null() && PyUnicode_Check(id.get()))
      return id.detach();
  }
  return NULL;
}

// Compare tzinfo objects directly when no identifier is available.
PyObject* datetime_zone_key(PyObject* item) {
  // NumPy datetime64 has no time zone. Avoid a failed lookup per scalar.
  PyObjectPtr tz(isPyArrayScalar(item) ? NULL : get_optional_attr(item, "tzinfo"));
  if (tz.is_null() || tz.get() == Py_None) {
    Py_IncRef(Py_None);
    return Py_None;
  }
  PyObject* id = timezone_identifier(tz);
  return id ? id : tz.detach();
}

// Use the scalar conversions so that dates and datetimes keep their usual
// class and time zone. Missing values alone don't determine either.
struct TemporalScalars {
  SEXP klass = R_NilValue;
  SEXP tz = R_NilValue;
  PyObjectPtr zone_key;
  PyObjectPtr na;
  PyObjectPtr nat;

  bool accepts(PyObject* item, SEXP input, SEXP value) {
    // Only look up a pandas singleton when dispatch actually returned NA.
    if (TYPEOF(value) == LGLSXP && Rf_xlength(value) == 1 &&
        Rf_asLogical(value) == NA_LOGICAL &&
        reticulate_get_attrib_count(value) == 0) {
      if (Rf_inherits(input, "datetime.datetime")) {
        static PyObject* name = as_python_str("NaT");
        if (nat.is_null())
          nat.assign(get_pandas_singleton(name));
        return item == nat.get();
      }
      if (na.is_null())
        na.assign(get_pandas_na());
      return item == na.get();
    }

    if (TYPEOF(value) != REALSXP || Rf_xlength(value) != 1)
      return false;

    bool datetime = Rf_inherits(value, "POSIXct");
    if (!datetime && !Rf_inherits(value, "Date"))
      return false;

    // NumPy datetime64 scalars are already POSIXct before S3 dispatch.
    bool numpy_datetime = datetime && input == value && isPyArrayScalar(item);
    if (!numpy_datetime && !Rf_inherits(input, "datetime.date"))
      return false;

    // Preserve names, dimensions and other metadata from custom methods.
    static SEXP tzone = Rf_install("tzone");
    SEXP cls = Rf_getAttrib(value, R_ClassSymbol);
    SEXP zone_name = Rf_getAttrib(value, tzone);
    if (reticulate_get_attrib_count(value) != (zone_name == R_NilValue ? 1 : 2))
      return false;
    if (ISNAN(Rf_asReal(value)))
      return numpy_datetime;

    if (klass == R_NilValue) {
      klass = cls;
      tz = zone_name;
      if (datetime)
        zone_key.assign(datetime_zone_key(item));
      return true;
    }
    if (!R_compute_identical(klass, cls, 0) ||
        !R_compute_identical(tz, zone_name, 0))
      return false;
    if (!datetime)
      return true;

    PyObjectPtr other(datetime_zone_key(item));
    if (Py_TYPE(zone_key.get()) != Py_TYPE(other.get()))
      return false;
    int same = PyObject_RichCompareBool(zone_key, other, Py_EQ);
    if (same < 0)
      throw PythonException(py_fetch_error());
    return same;
  }
};

// PyDate_CheckExact uses DateType, the first field of PyDateTime_CAPI in
// datetime.h. The Python name datetime.date can be rebound to a subclass.
static PyTypeObject* datetime_date_type() {
  static PyObject* datetime = as_python_str("datetime");
  static PyObject* capi = as_python_str("datetime_CAPI");
  PyObjectPtr capsule(get_loaded_module_attr(datetime, capi));
  const char* name = "datetime.datetime_CAPI";
  if (!PyCapsule_IsValid(capsule, name))
    return NULL;
  PyTypeObject* type;
  memcpy(&type, PyCapsule_GetPointer(capsule, name), sizeof(type));
  return type;
}

// Convert a datetime.date like py_to_r.datetime.date(), without calling R.
static SEXP py_date_to_r(PyObject* date) {
  PyObjectPtr ordinal(PyObject_CallMethod(date, "toordinal", NULL));
  if (ordinal.is_null())
    throw PythonException(py_fetch_error());
  // date(1970, 1, 1).toordinal() is 719163.
  Shield<SEXP> days(Rf_ScalarReal(PyLong_AsLong(ordinal) - 719163.0));
  Shield<SEXP> cls(Rf_mkString("Date"));
  Rf_setAttrib(days, R_ClassSymbol, cls);
  return days;
}

template <typename GetItem>
SEXP py_to_r_objects(R_xlen_t len, GetItem get, SEXP dims = R_NilValue) {
  List values(len);
  if (dims != R_NilValue)
    values.attr("dim") = dims;

  TemporalScalars scalars;
  bool simplify = true;
  PyTypeObject* date_type = NULL;
  for (R_xlen_t i = 0; i < len; ++i) {
    PyObject* item = get(i); // borrowed
    if (item == NULL)
      throw PythonException(py_fetch_error());
    // A custom conversion can remove the item from the source list.
    Py_IncRef(item);
    PyObjectPtr protect(item);

    // The first date went through py_to_r() and scalars.accepts() below. The
    // rest only need its class.
    if (Py_TYPE(item) == date_type) {
      Shield<SEXP> value(py_date_to_r(item));
      SET_VECTOR_ELT(values, i, value);
      continue;
    }

    SEXP input = py_to_r_cpp(item, true);
    if (!Rf_isObject(input)) {
      SET_VECTOR_ELT(values, i, input);
      // Only None and scalar NaN qualify here. A nested list can also
      // convert to a single NaN, but must keep its own level.
      if (simplify)
        simplify = item == Py_None ||
          (TYPEOF(input) == REALSXP && Rf_xlength(input) == 1 &&
           ISNAN(Rf_asReal(input)) &&
           (PyFloat_Check(item) || isPyArrayScalar(item)) &&
           reticulate_get_attrib_count(input) == 0);
      continue;
    }

    Shield<SEXP> shield(input);
    SEXP value = py_to_r_dispatch(input);
    SET_VECTOR_ELT(values, i, value);
    if (simplify)
      simplify = scalars.accepts(item, input, value);
    // Class filters can rename a date, and other types can share its name.
    // Require both the usual R class and the exact Python type.
    if (date_type == NULL && is_py_object(input) &&
        std::strcmp(CHAR(STRING_ELT(Rf_getAttrib(input, R_ClassSymbol), 0)),
                    "datetime.date") == 0 &&
        Py_TYPE(item) == datetime_date_type())
      date_type = Py_TYPE(item);
  }
  if (!simplify || scalars.klass == R_NilValue)
    return values;

  NumericVector result = no_init(len);
  for (R_xlen_t i = 0; i < len; ++i) {
    double x = Rf_asReal(values[i]);
    result[i] = ISNAN(x) ? NA_REAL : x;
  }
  result.attr("class") = scalars.klass;
  if (scalars.tz != R_NilValue)
    result.attr("tzone") = scalars.tz;
  if (dims != R_NilValue)
    result.attr("dim") = dims;
  return result;
}

static SEXP numpy_objects_to_r(PyArrayObject* array, SEXP dims) {
  PyObjectPtr na(get_pandas_na());
  npy_intp len = PyArray_SIZE(array);
  PyObjectPtr snapshot;
  auto copy = [&]() {
    // PyArray_CastToType steals the descriptor and always makes a copy.
    snapshot.assign(PyArray_CastToType(array, PyArray_DescrFromType(NPY_OBJECT),
                                      NPY_ARRAY_FARRAY));
    if (snapshot.is_null())
      throw PythonException(py_fetch_error());
    return static_cast<PyObject**>(PyArray_DATA((PyArrayObject*)snapshot.get()));
  };

  // Borrow aligned, column-major data while reading strings. Other layouts
  // need a copy in R's order, which can also serve as the snapshot below.
  bool can_borrow = (PyArray_FLAGS(array) & NPY_ARRAY_FARRAY_RO) == NPY_ARRAY_FARRAY_RO;
  PyObject** items = can_borrow ? static_cast<PyObject**>(PyArray_DATA(array)) : copy();
  for (npy_intp i = 0; i < len; ++i) {
    // Check missing values before the more expensive NumPy scalar lookup.
    if (is_unicode_string(items[i]) || is_pandas_na_like(items[i], na) ||
        is_numpy_str(items[i]))
      continue;

    // A custom py_to_r() method can mutate the remaining elements.
    if (snapshot.is_null())
      items = copy();
    return py_to_r_objects(len, [items](R_xlen_t j) { return items[j]; }, dims);
  }

  CharacterVector result = Rf_allocArray(STRSXP, dims);
  for (npy_intp i = 0; i < len; ++i)
    set_string_element(result, i, items[i], na);
  return result;
}


// [[Rcpp::export(rng = false)]]
SEXP py_to_r_cpp(SEXP x) {

  // reflect non python objects
  if (!is_py_object(x)) return x;

  PyObjectRef ref(x, /*check =*/false);
  bool simple = ref.simple();

  // if we already know this is not a simple py object,
  // and `convert` is already TRUE, there is nothing to do;
  // return x unmodified
  if(!simple && ref.convert()) return x;

  GILScope _gil;
  // if simple = true, call py_to_r_cpp(PyObject) to (try to) simplify
  // if convert = false, call py_to_r_cpp(PyObject) to get a new ref with convert = true
  SEXP ret = py_to_r_cpp(ref.get(), /*convert =*/ true, simple);
  if(simple && is_py_object(ret)) {
    PROTECT(ret);
    Rf_defineVar(sym_simple, Rf_ScalarLogical(FALSE), ref.get_refenv());
    UNPROTECT(1);
  }
    // if we tried and failed to simplify the ref,
    // mark the ref as non simple so we can skip trying next time.
  return ret; // return the new ref
}

// fast path
SEXP py_to_r_cpp(PyObject* x, bool convert, bool simple) {
  // object is assumed to be simple unless proven otherwise.
  // simple==false allows for skipping all the checks.
  // an object can pass through here multiple times during conversion
  // because we call it before py_to_r S3 dispatch, and also,
  // in py_to_r.default.
  // we do this for consistency between objects that originate in cpp
  // and that originate from R.
  if (convert && simple) {

  // NULL for Python None
  if (py_is_none(x))
    return R_NilValue;

  // check for scalars
  int scalarType = r_scalar_type(x);
  if (scalarType != NILSXP) {

    // logical
    if (scalarType == LGLSXP)
      return LogicalVector::create(x == Py_True);

    // integer (promote values that do not fit in an R integer)
    else if (scalarType == INTSXP) {
      int value;
      if (py_long_as_int(x, &value))
        return IntegerVector::create(value);
      int64_t value64;
      if (int64_as_bit64_enabled() && py_long_as_int64(x, &value64))
        return make_integer64_scalar(value64);
      return NumericVector::create(py_long_as_double(x));
    }

    // double
    else if (scalarType == REALSXP)
      return NumericVector::create(PyFloat_AsDouble(x));

    // complex
    else if (scalarType == CPLXSXP) {
      Rcomplex cplx;
      cplx.r = PyComplex_RealAsDouble(x);
      cplx.i = PyComplex_ImagAsDouble(x);
      return ComplexVector::create(cplx);
    }

    // string
    else if (scalarType == STRSXP)
      return Rf_ScalarString(as_r_char(x));

    else
      return R_NilValue; // keep compiler happy
  }

  // list
  if (PyList_CheckExact(x)) {

    Py_ssize_t len = PyList_Size(x);
    int scalarType = scalar_list_type(x);
    if (scalarType == REALSXP) {
      Rcpp::NumericVector vec = no_init(len);
      for (Py_ssize_t i = 0; i<len; i++)
        vec[i] = PyFloat_AsDouble(PyList_GetItem(x, i));
      return vec;
    } else if (scalarType == INTSXP) {
      Rcpp::IntegerVector vec = no_init(len);
      int* ivec = INTEGER(vec);
      for (Py_ssize_t i = 0; i<len; i++) {
        if (!py_long_as_int(PyList_GetItem(x, i), &ivec[i]))
          return int64_as_bit64_enabled()
            ? py_int_list_as_integer64(x, ivec, i)
            : py_int_list_as_double(x, ivec, i);
      }
      return vec;
    } else if (scalarType == CPLXSXP) {
      Rcpp::ComplexVector vec = no_init(len);
      for (Py_ssize_t i = 0; i<len; i++) {
        PyObject* item = PyList_GetItem(x, i);
        Rcomplex cplx;
        cplx.r = PyComplex_RealAsDouble(item);
        cplx.i = PyComplex_ImagAsDouble(item);
        vec[i] = cplx;
      }
      return vec;
    } else if (scalarType == LGLSXP) {
      Rcpp::LogicalVector vec = no_init(len);
      for (Py_ssize_t i = 0; i<len; i++)
        vec[i] = PyList_GetItem(x, i) == Py_True;
      return vec;
    } else if (scalarType == STRSXP) {
      Rcpp::CharacterVector vec(len);
      for (Py_ssize_t i = 0; i<len; i++)
        SET_STRING_ELT(vec, i, as_r_char(PyList_GetItem(x, i)));
      return vec;
    } else {
      return py_to_r_objects(len, [x](R_xlen_t i) { return PyList_GetItem(x, i); });
    }
  }

  // tuple (but don't convert namedtuple as it's often a custom class)
  if (PyTuple_CheckExact(x) && !py_has_attr(x, "_fields")) {
    Py_ssize_t len = PyTuple_Size(x);
    Rcpp::List list(len);
    for (Py_ssize_t i = 0; i<len; i++)
      list[i] = py_to_r(PyTuple_GetItem(x, i), convert);
    return list;
  }

  // dict
  if (PyDict_CheckExact(x)) {
    // if you're tempted to change this to PyDict_Check() to allow subclasses, don't.
    // https://github.com/rstudio/reticulate/issues/1510
    // https://github.com/rstudio/reticulate/issues/1429#issuecomment-1658499679
    // https://github.com/rstudio/reticulate/issues/1360#issuecomment-1680413674


    // copy the dict and allocate
    PyObjectPtr dict(PyDict_Copy(x));
    Py_ssize_t size = PyDict_Size(dict);
    Rcpp::CharacterVector names(size);
    Rcpp::List list(size);

    // iterate over dict
    PyObject *key, *value;
    Py_ssize_t pos = 0;
    Py_ssize_t idx = 0;
    while (PyDict_Next(dict, &pos, &key, &value)) {
      set_key_name(names, idx, key);
      list[idx] = py_to_r(value, convert);
      idx++;
    }
    list.names() = names;
    return list;

  }

  // numpy array
  if (isPyArray(x)) {

    // R array to return
    RObject rArray = R_NilValue;

    PyArrayObject* array = (PyArrayObject*) x;
    int typenum = narrow_array_typenum(PyArray_TYPE(array));
    // Only one-byte void elements map to R raw values. Leave unsupported
    // arrays to S3 methods without imposing R's dimension limits.
    if (typenum == -1 || (typenum == NPY_VOID && PyArray_ITEMSIZE(array) != 1)) {
      simple = false;
      goto cant_convert;
    }

    // get the dimensions -- treat 0-dim array (numpy scalar) as
    // a 1-dim for conversion to R (will end up with a single
    // element R vector)
    int nd = PyArray_NDIM(array);
    Rcpp::IntegerVector dimsVector(nd);
    if (nd > 0) {
      npy_intp *dims = PyArray_DIMS(array);
      for (int i = 0; i < nd; i++) {
        if (dims[i] > INT_MAX)
          stop("NumPy array dimension exceeds R's integer limit");
        dimsVector[i] = dims[i];
      }
    } else {
      dimsVector.push_back(1);
    }

    if (is_numpy_int64(PyArray_TYPE(array)) && int64_as_bit64_enabled()) {
      ensure_bit64_loaded();
      rArray = Rf_allocArray(REALSXP, dimsVector);
      copy_numpy_array(array, kNpyInt64, REAL(rArray));
      set_integer64_class(rArray);
      return rArray;
    }

    switch (typenum) {
    case NPY_OBJECT:
      return numpy_objects_to_r(array, dimsVector);
    case NPY_DATETIME:
      return numpy_temporal_to_r(x, dimsVector);
    case NPY_BOOL:
      // R stores logical values as C ints.
      rArray = Rf_allocArray(LGLSXP, dimsVector);
      copy_numpy_array(array, NPY_INT, LOGICAL(rArray));
      return rArray;
    case NPY_INT:
      rArray = Rf_allocArray(INTSXP, dimsVector);
      copy_numpy_array(array, NPY_INT, INTEGER(rArray));
      return rArray;
    case NPY_DOUBLE:
      rArray = Rf_allocArray(REALSXP, dimsVector);
      copy_numpy_array(array, NPY_DOUBLE, REAL(rArray));
      return rArray;
    case NPY_CDOUBLE:
      rArray = Rf_allocArray(CPLXSXP, dimsVector);
      copy_numpy_array(array, NPY_CDOUBLE, COMPLEX(rArray));
      return rArray;
    }

    // The remaining conversions need a Fortran-order source array.
    // PyArray_FromAny steals the descriptor. NULL keeps the array's own one,
    // which a StringDType needs for its missing values.
    npy_intp len = PyArray_SIZE(array);
    PyArray_Descr* descr = typenum == NPY_VSTRING ? NULL : PyArray_DescrFromType(typenum);
    array = (PyArrayObject*) PyArray_FromAny(
      (PyObject*) array, descr, 0, 0,
      NPY_ARRAY_FARRAY_RO | NPY_ARRAY_FORCECAST, NULL);
    if (array == NULL)
      throw PythonException(py_fetch_error());

    // ensure we release it within this scope
    PyObjectPtr ptrArray((PyObject*)array);

    // copy the data as required per-type
    switch(typenum) {

      case NPY_STRING:
      case NPY_VSTRING:
      case NPY_UNICODE: {

        rArray = Rf_allocArray(STRSXP, dimsVector);
        RObject protectArray(rArray);

        // special case 0-size vectors, because np.nditer() throws:
        // ValueError: Iteration of zero-sized operands is not enabled
        if (Rf_length(rArray) == 0)
          break;

        static PyObject* nditerArgs = []() {
          PyObject* flags = PyTuple_New(1);
          // iterating over a StringDType requires us to pass 'refs_ok' flag,
          // since StringDTypes are really refs under the hood.
          PyTuple_SetItem(flags, 0, as_python_str("refs_ok")); // steals ref
          PyObject* args = PyTuple_New(2);
          PyTuple_SetItem(args, 1, flags); // steals ref
          return args;
        }();
        // PyTuple_SetItem steals reference the array, but it's already wrapped
        // into PyObjectPtr earlier (so it gets deleted after the scope of this function)
        // To avoid trying to delete it twice, we need to increase its ref count here.
        PyTuple_SetItem(nditerArgs, 0, (PyObject*)array);
        Py_IncRef((PyObject*)array);

        PyObjectPtr iter(PyObject_Call(get_np_nditer(), nditerArgs, NULL));
        PyTuple_SetItem(nditerArgs, 0, NULL); // clear ref to array

        if (iter.is_null()) {
          throw PythonException(py_fetch_error());
        }

        PyObjectPtr na(typenum == NPY_VSTRING
          ? get_optional_attr((PyObject*) PyArray_DESCR(array), "na_object")
          : get_pandas_na());
        for (int i=0; i<len; i++) {
          PyObjectPtr el(PyIter_Next(iter)); // returns an scalar array.
          PyObjectPtr pyStr(PyObject_CallMethod(el, "item", NULL));
          if (pyStr.is_null()) {
            throw PythonException(py_fetch_error());
          }
          set_string_element(rArray, i, pyStr, na);
        }
        break;
      }

    case NPY_VOID: {
      npy_ubyte* pData = (npy_ubyte*)PyArray_DATA(array);
      rArray = Rf_allocArray(RAWSXP, dimsVector);
      Rbyte* rArray_ptr = RAW(rArray);
      memcpy(rArray_ptr, pData, len * sizeof(npy_ubyte));
    }
    }

    // return the R Array
    return rArray;

  }

  // check for numpy scalar
  if (isPyArrayScalar(x)) {

    // determine the type to convert to
    PyArray_DescrPtr descrPtr(PyArray_DescrFromScalar(x));
    int og_typenum = descrPtr.get()->type_num;
    if (og_typenum == NPY_DATETIME)
      return numpy_temporal_to_r(x, IntegerVector());
    if (is_numpy_int64(og_typenum) && int64_as_bit64_enabled()) {
      PyArray_DescrPtr toDescr(PyArray_DescrFromType(kNpyInt64));
      int64_t value;
      PyArray_CastScalarToCtype(x, (void*)&value, toDescr);
      return make_integer64_scalar(value);
    }
    int typenum = narrow_array_typenum(og_typenum);
    // Leave void scalars, such as structured array elements, to S3 methods.
    if (typenum == -1 || typenum == NPY_VOID) {
      simple = false;
      goto cant_convert;
    }

    PyArray_DescrPtr toDescr(PyArray_DescrFromType(typenum));

    // convert to R type (guaranteed to by NPY_BOOL, NPY_INT, or NPY_DOUBLE
    // as per the contract of narrow_arrow_typenum)
    switch(typenum) {

    case NPY_BOOL:
    {
      npy_bool value;
      PyArray_CastScalarToCtype(x, (void*)&value, toDescr);
      return LogicalVector::create(value);
    }

    case NPY_INT:
    {
      int value;
      PyArray_CastScalarToCtype(x, (void*)&value, toDescr);
      return IntegerVector::create(value);
    }

    case NPY_DOUBLE:
    {
      npy_double value;
      PyArray_CastScalarToCtype(x, (void*)&value, toDescr);
      SEXP out = PROTECT(Rf_ScalarReal(value)); //  NumericVector::create(value);
      UNPROTECT(1);
      return out;
    }

    case NPY_CDOUBLE:
    {
      npy_complex128 value;
      PyArray_CastScalarToCtype(x, (void*)&value, toDescr);
      Rcomplex cpx;
      cpx.r = value.real;
      cpx.i = value.imag;
      return ComplexVector::create(cpx);
    }

    default:
    {
      stop("Unsupported array conversion from %d", typenum);
    }

    }

  }

  // bytearray
  if (PyByteArray_Check(x)) {

    auto size = PyByteArray_Size(x);
    if (size == 0)
      return RawVector();

    char* data = PyByteArray_AsString(x);
    return RawVector(data, data + size);

  }

  if (is_r_primitive(x)) {
    PyObjectPtr capsule(get_attr(x, "_capsule"));
    return py_capsule_read(capsule);
  }

  // r object capsule
  if (is_r_object_capsule(x)) {
    return py_capsule_read(x);
  }


  // default is to return opaque wrapper to python object. we pass convert = true
  // because if we hit this code then conversion has been either implicitly
  // or explicitly requested.

  // mark that the object is not a simple python object
  // i.e., not fast-path convertable by r_to_py_cpp()
  // (this lets us skip checking next time, if we go through this code path twice,
  // once in r_to_py() before dispatch, and again if we invoke r_to_py.default()
  simple = false;

  } // end convert == true && simple == true

  cant_convert:
  Py_IncRef(x);
  return PyObjectRef(x, convert, simple);

}

/* stretchy list, modified from R sources
   CAR of the list points to the last cons-cell
   CDR points to the first.
*/

SEXP NewList(void) {
  SEXP s = Rf_cons(R_NilValue, R_NilValue);
  SETCAR(s, s);
  return s;
}

/* Add named element to the end of a stretchy list */
void GrowList(SEXP args_list, SEXP tag, SEXP dflt) {
  PROTECT(dflt);
  SEXP tmp = PROTECT(Rf_cons(dflt, R_NilValue));
  SET_TAG(tmp, tag);

  SETCDR(CAR(args_list), tmp); // set cdr on the last cons-cell
  SETCAR(args_list, tmp);      // update pointer to last cons cell
  UNPROTECT(2);
}

static SEXP dots_formals() {
  SEXP out = PROTECT(Rf_cons(R_MissingArg, R_NilValue));
  SET_TAG(out, R_DotsSymbol);
  UNPROTECT(1);
  return out;
}

static SEXP py_get_formals(PyObject* callable)
{
  // RPrimitive always forwards *args and **kwargs.
  if (is_r_primitive(callable))
    return dots_formals();

  static PyObject *inspect_module = NULL;
  static PyObject *inspect_signature = NULL;
  static PyObject *inspect_Parameter = NULL;
  static PyObject *inspect_Parameter_VAR_KEYWORD = NULL;
  static PyObject *inspect_Parameter_VAR_POSITIONAL = NULL;
  static PyObject *inspect_Parameter_KEYWORD_ONLY = NULL;
  static PyObject *inspect_Parameter_empty = NULL;

  if (!inspect_Parameter_empty)
  {
    // initialize static variables to avoid repeat lookups

    inspect_module = PyImport_ImportModule("inspect");
    if (!inspect_module) throw PythonException(py_fetch_error());

    inspect_signature = PyObject_GetAttrString(inspect_module, "signature");
    if (!inspect_signature) throw PythonException(py_fetch_error());

    inspect_Parameter = PyObject_GetAttrString(inspect_module, "Parameter");
    if (!inspect_Parameter) throw PythonException(py_fetch_error());

    inspect_Parameter_VAR_KEYWORD = PyObject_GetAttrString(inspect_Parameter, "VAR_KEYWORD");
    if (!inspect_Parameter_VAR_KEYWORD) throw PythonException(py_fetch_error());

    inspect_Parameter_VAR_POSITIONAL = PyObject_GetAttrString(inspect_Parameter, "VAR_POSITIONAL");
    if (!inspect_Parameter_VAR_POSITIONAL) throw PythonException(py_fetch_error());

    inspect_Parameter_KEYWORD_ONLY = PyObject_GetAttrString(inspect_Parameter, "KEYWORD_ONLY");
    if (!inspect_Parameter_KEYWORD_ONLY) throw PythonException(py_fetch_error());

    inspect_Parameter_empty = PyObject_GetAttrString(inspect_Parameter, "empty");
    if (!inspect_Parameter_empty) throw PythonException(py_fetch_error());

  }

  PyObjectPtr sig(PyObject_CallFunctionObjArgs(inspect_signature, callable, NULL));
  if (sig.is_null())
  {
    // inspect.signature() can error on builtins in cpython,
    // or python functions built in C from modules
    // fallback to returning formals of `...`.
    PyErr_Clear();
    return dots_formals();
  }

  PyObjectPtr parameters(PyObject_GetAttrString(sig, "parameters"));
  if (parameters.is_null()) throw PythonException(py_fetch_error());

  PyObjectPtr items_method(PyObject_GetAttrString(parameters, "items"));
  if (items_method.is_null()) throw PythonException(py_fetch_error());

  PyObjectPtr parameters_items(PyObject_CallFunctionObjArgs(items_method, NULL));
  if (parameters_items.is_null()) throw PythonException(py_fetch_error());

  PyObjectPtr parameters_iterator(PyObject_GetIter(parameters_items));
  if (parameters_iterator.is_null()) throw PythonException(py_fetch_error());

  RObject r_args(NewList());
  PyObject *item;
  bool has_dots = false;

  while ((item = PyIter_Next(parameters_iterator))) // new ref
  {
    PyObjectPtr item_(item); // auto-decref
    PyObject *name = PyTuple_GetItem(item, 0);  // borrowed reference
    PyObject *param = PyTuple_GetItem(item, 1); // borrowed reference

    PyObjectPtr kind_(PyObject_GetAttrString(param, "kind")); // new ref
    if (kind_.is_null()) throw PythonException(py_fetch_error());
    PyObject *kind = kind_.get();

    if (kind == inspect_Parameter_VAR_KEYWORD ||
        kind == inspect_Parameter_VAR_POSITIONAL)
    {
      if (!has_dots)
      {
          GrowList(r_args, R_DotsSymbol, R_MissingArg);
          has_dots = true;
      }
      continue;
    }

    if (!has_dots && kind == inspect_Parameter_KEYWORD_ONLY)
    {
      GrowList(r_args, R_DotsSymbol, R_MissingArg);
      has_dots = true;
    }

    const char *name_char = PyUnicode_AsUTF8(name);
    if (name_char == NULL) throw PythonException(py_fetch_error());

    SEXP name_sym = Rf_installChar(Rf_mkCharCE(name_char, CE_UTF8));

    SEXP arg_default = R_MissingArg;
    PyObjectPtr param_default(PyObject_GetAttrString(param, "default")); // new ref
    if (param_default.is_null())
      throw PythonException(py_fetch_error());

    if (param_default.get() != inspect_Parameter_empty) {
      // Python supplies omitted arguments. Don't decode bytes or traverse
      // containers for formals(). Scalars and factories can be iterable too.
      PyObject* value = param_default.get();
      bool defer = PyBytes_Check(value) ||
        (r_scalar_type(value) == NILSXP && !PyCallable_Check(value) &&
         py_has_attr(value, "__iter__"));
      arg_default = py_to_r(value, !defer);
    }

    GrowList(r_args, name_sym, arg_default); // protects arg_default
  }

  if (PyErr_Occurred())
    throw PythonException(py_fetch_error());

  return CDR(r_args);
}

bool is_convertible_to_numpy(SEXP x) {

  if (!haveNumPy())
    return false;

  int type = TYPEOF(x);

  return
    type == INTSXP  ||
    type == REALSXP ||
    type == LGLSXP  ||
    type == CPLXSXP ||
    type == STRSXP;
}

// Repeated strings in x share a CHARSXP. The cache borrows the key from x
// and the Python string from the list or array being filled.
template <bool na_to_none, typename Set>
void r_strings_to_py(SEXP x, Set set) {
  R_xlen_t n = XLENGTH(x);
  const auto* data = static_cast<const SEXP*>(DATAPTR_OR_NULL(x));
  if (!data) {
    // Read deferred strings without forcing materialization.
    for (R_xlen_t i = 0; i < n; ++i)
      set(i, as_python_str(STRING_ELT(x, i), na_to_none));
    return;
  }

  struct Entry { SEXP key; PyObject* value; };
  // Largest prime number of entries that fits in 16 KiB on a 64-bit machine.
  constexpr size_t capacity = 1021;
  Entry cache[capacity];

  // Only clear the slots we use. Round n up to an odd number so aligned
  // pointers can reach every slot.
  const size_t slots = std::min<size_t>(capacity, n | 1);
  std::fill_n(cache, slots, Entry{});

  for (R_xlen_t i = 0; i < n; ++i) {
    SEXP key = data[i];
    Entry& entry = cache[reinterpret_cast<uintptr_t>(key) % slots];
    if (entry.key == key)
      Py_IncRef(entry.value);
    else
      entry = {key, as_python_str(key, na_to_none)};
    // Each position owns a reference, even after a collision replaces the entry.
    set(i, entry.value);
  }
}

PyObject* r_to_py_numpy(SEXP sexp, SEXP dim) {
  int type = TYPEOF(sexp);

  int nd = dim == R_NilValue ? 1 : Rf_length(dim);
  std::vector<npy_intp> dims(nd);
  if (dim == R_NilValue) {
    dims[0] = XLENGTH(sexp);
  } else {
    for (int i = 0; i < nd; i++)
      dims[i] = INTEGER_ELT(dim, i);
  }

  // get pointer + type for underlying data
  int typenum;
  void* data;
  if (type == INTSXP) {
    if (sizeof(long) == 4)
      typenum = NPY_LONG;
    else
      typenum = NPY_INT;
    data = &(INTEGER(sexp)[0]);
  } else if (type == REALSXP) {
    typenum = is_integer64(sexp) ? kNpyInt64 : NPY_DOUBLE;
    data = &(REAL(sexp)[0]);
  } else if (type == LGLSXP) {
    typenum = NPY_BOOL;
    data = &(LOGICAL(sexp)[0]);
  } else if (type == CPLXSXP) {
    typenum = NPY_CDOUBLE;
    data = &(COMPLEX(sexp)[0]);
  } else if (type == STRSXP) {
    typenum = NPY_OBJECT;
    data = NULL;
  } else if (type == RAWSXP) {
    // NPY_UBYTE (np.uint8) might be a more natural choice,
    // but it can't roundtrip.
    typenum = NPY_VOID;
    data = &(RAW(sexp)[0]);
  } else {
    stop("Matrix type cannot be converted to python (only integer, "
           "numeric, complex, logical, and character matrixes can be "
           "converted");
  }

  int flags = NPY_ARRAY_FARRAY_RO;

  // because R logical vectors are just ints under the
  // hood, we create a strided view of the ints, to avoid
  // an allocation.
  npy_intp* strides = NULL;
  if (typenum == NPY_BOOL) {
    // Hack to allocate some memory
    SEXP strides_s = PROTECT(Rf_allocVector(INTSXP, nd * (sizeof(npy_intp) / sizeof(int))));
    // note: npy_intp is typically 8 bytes, int is 4 bytes. Could hardcode to nd*2 if I
    // had more confidence in npy_intp always being 8 bytes.
    strides = (npy_intp*) INTEGER(strides_s);
    int element_size = sizeof(int);
    for (int i = 0; i < nd; i++) {
      strides[i] = element_size;
      if (dims[i])
        element_size *= dims[i];
    }

  }
  // create the array
  PyObjectPtr array(PyArray_New(&PyArray_Type,
                                nd,
                                &(dims[0]),
                                typenum,
                                strides,
                                data,
                                // itemsize, in bytes. Only consulted if
                                // typenum is unsized (e.g., V, U, S). Otherwise ignored.
                                // RAWSXP is converted to void8 (i.e., V1)
                                typenum == NPY_VOID ? 1 : 0, // itemsize
                                flags,
                                NULL));

  if(typenum == NPY_BOOL)
    UNPROTECT(1); // strides_s

  // check for error
  if (array.is_null())
    throw PythonException(py_fetch_error());

  // if this is a character vector we need to convert and set the elements,
  // otherwise the memory is shared with the underlying R vector
  if (type == STRSXP) {
    void** pData = (void**)PyArray_DATA((PyArrayObject*)array.get());
    r_strings_to_py</*na_to_none=*/true>(sexp, [pData](R_xlen_t i, PyObject* value) {
      pData[i] = value;
    });

  } else {
    // wrap the R object in a capsule that's tied to the lifetime of the matrix
    // (so the R doesn't deallocate the memory while python is still pointing to it)
    PyObjectPtr capsule(py_capsule_new(sexp));

    // set base object using correct version of the API (detach since this
    // effectively steals a reference to the provided base object)
    if (PyArray_GetNDArrayCFeatureVersion() >= NPY_1_7_API_VERSION) {
      int res = PyArray_SetBaseObject((PyArrayObject *)array.get(), capsule.detach());
      if (res != 0)
        throw PythonException(py_fetch_error());
    } else {
      PyArray_BASE(array.get()) = capsule.detach();
    }
  }

  // return it
  return array.detach();

}

PyObject* r_to_py_cpp(SEXP sexp, bool convert);

// Return a new Python reference. Keep the input protected across R dispatch.
static PyObject* r_to_py_protected(const Shield<SEXP>& shield, bool convert) {
  SEXP x = shield;

  // if the object bit is not set, we can skip R dispatch
  if (Rf_isObject(x) == 0)
    return r_to_py_cpp(x, convert);

  if(is_py_object(x)) {
    PyObject* obj = PyObjectRef(x, false).get();
    Py_IncRef(obj);
    return(obj);
  }

  // call the R version and hold the return value in a PyObjectRef (SEXP wrapper)
  // this object will be released when the function returns
  // ideally this would call in userenv, so UseMethod() finds methods there.
  // rchk complains that PyObjectRef(eval()) leaves eval() result unprotected
  // while PyObjectRef constructor might allocate, which it only if throwing
  // an exception... do the indirect construction to avoid the warning.
  RObject ref_sexp(eval_call(r_func_r_to_py, x, Rf_ScalarLogical(convert)));
  PyObjectRef ref(ref_sexp);

  // get the underlying Python object and call Py_IncRef before returning it
  // this allows this function to provide the same memory semantics as the
  // previous C++ version of r_to_py (which is now r_to_py_cpp), which always
  // calls Py_IncRef on Python objects before returning them
  PyObject* obj = ref.get();
  Py_IncRef(obj);

  // return the Python object
  return obj;
}

PyObject* r_to_py(SEXP x, bool convert) {
  // VECTOR_ELT() can produce a fresh value. Protect it across callbacks
  // without allocating an RObject preservation cell for every element.
  return r_to_py_protected(Shield<SEXP>(x), convert);
}

template <typename Convert>
PyObject* r_vector_to_py(R_xlen_t length, Convert convert) {
  if (length == 1)
    return convert(0);

  PyObjectPtr list(PyList_New(length));
  for (R_xlen_t i = 0; i < length; i++) {
    // PyList_SetItem steals the converted value's reference.
    if (PyList_SetItem(list, i, convert(i)))
      throw PythonException(py_fetch_error());
  }
  return list.detach();
}

static PyObject* r_integer_to_py(SEXP x) {
  const int* data = INTEGER(x);
  return r_vector_to_py(XLENGTH(x), [data](R_xlen_t i) {
    return PyLong_FromLong(data[i]);
  });
}

// Convert the elements of an atomic vector without consulting its dimensions.
static PyObject* r_atomic_vector_to_py(SEXP sexp) {
  int type = TYPEOF(sexp);
  if (type == INTSXP)
    return r_integer_to_py(sexp);

  if (type == REALSXP) {
    double* psexp = REAL(sexp);
    if (is_integer64(sexp)) {
      return r_vector_to_py(XLENGTH(sexp), [psexp](R_xlen_t i) {
        return py_int64(read_int64(psexp[i]));
      });
    }
    return r_vector_to_py(XLENGTH(sexp), [psexp](R_xlen_t i) {
      return PyFloat_FromDouble(psexp[i]);
    });
  }

  if (type == CPLXSXP) {
    Rcomplex* psexp = COMPLEX(sexp);
    return r_vector_to_py(XLENGTH(sexp), [psexp](R_xlen_t i) {
      return PyComplex_FromDoubles(psexp[i].r, psexp[i].i);
    });
  }

  if (type == LGLSXP) {
    int* psexp = LOGICAL(sexp);
    return r_vector_to_py(XLENGTH(sexp), [psexp](R_xlen_t i) {
      return PyBool_FromLong(psexp[i]);
    });
  }

  if (type == STRSXP) {
    R_xlen_t n = XLENGTH(sexp);
    if (n == 1)
      return as_python_str(STRING_ELT(sexp, 0));

    PyObjectPtr list(PyList_New(n));
    if (list.is_null())
      throw PythonException(py_fetch_error());
    r_strings_to_py</*na_to_none=*/false>(sexp, [&list](R_xlen_t i, PyObject* value) {
      if (PyList_SetItem(list, i, value))
        throw PythonException(py_fetch_error());
    });
    return list.detach();
  }

  // Raw vectors always become bytearrays, regardless of length.
  R_xlen_t n = XLENGTH(sexp);
  const char* data = n ? reinterpret_cast<const char*>(RAW(sexp)) : nullptr;
  return PyByteArray_FromStringAndSize(data, n);
}

static PyObject* callback_factory(const char* name) {
  PyObjectPtr module(py_import("rpytools.call"));
  if (module.is_null())
    throw PythonException(py_fetch_error());
  return get_attr(module, name);
}

// The caller protects sexp during conversion. Capsules preserve R objects
// that Python retains, including functions and shared NumPy buffers.
// Return a new reference. The convert flag applies to R functions wrapped in Python.
PyObject* r_to_py_cpp(SEXP sexp, bool convert) {
  GILScope _gil;

  if (sexp == R_NilValue) {
    Py_IncRef(Py_None);
    return Py_None;
  }

  // Pass Python objects through, resolving module proxies if necessary.
  if (is_py_object(sexp)) {
    PyObject* pyobj = PyObjectRef(sexp).get();
    Py_IncRef(pyobj);
    return pyobj;
  }

  SEXP dim = Rf_getAttrib(sexp, R_DimSymbol);
  if (dim != R_NilValue && requireNumPy())
    return r_to_py_numpy(sexp, dim);

  if (Rf_isVectorAtomic(sexp))
    return r_atomic_vector_to_py(sexp);

  int type = TYPEOF(sexp);
  // list
  if (type == VECSXP) {

    R_xlen_t len = XLENGTH(sexp);

    // create a dict for names
    Shield<SEXP> names(Rf_getAttrib(sexp, R_NamesSymbol));
    if (names != R_NilValue) {
      PyObjectPtr dict(PyDict_New());
      for (R_xlen_t i = 0; i<len; i++) {
        // The translated name may borrow a string from a deferred vector.
        Shield<SEXP> key(STRING_ELT(names, i));
        const char* name = as_python_dict_key(key);
        PyObjectPtr item(r_to_py(VECTOR_ELT(sexp, i), convert));
        if (PyDict_SetItemString(dict, name, item))
          throw PythonException(py_fetch_error());
      }

      return dict.detach();

    }

    // create a list if there are no names
    PyObjectPtr list(PyList_New(len));
    for (R_xlen_t i = 0; i<len; i++) {
      PyObject* item = r_to_py(VECTOR_ELT(sexp, i), convert);
      // NOTE: reference to added value is "stolen" by the list
      int res = PyList_SetItem(list, i, item);
      if (res != 0)
        throw PythonException(py_fetch_error());
    }

    return list.detach();

  }

  if (type == CLOSXP || type == BUILTINSXP || type == SPECIALSXP) {

    // create an R object capsule for the R function
    PyObjectPtr capsule(py_capsule_new(sexp));
    PyCapsule_SetContext(capsule, (void*)convert);
    if (type != CLOSXP) {
      if (!r_primitive_type)
        r_primitive_type = callback_factory("RPrimitive");
      PyObject* wrapper = PyObject_CallFunctionObjArgs(
        r_primitive_type, capsule.get(), NULL);
      if (!wrapper)
        throw PythonException(py_fetch_error());
      return wrapper;
    }

    // Protect the attribute here so rchk can see it is safe across conversion.
    SEXP name = Rf_getAttrib(sexp, Rf_install("py_function_name"));
    PyObjectPtr pyFunctionName(r_to_py_protected(Shield<SEXP>(name), convert));

    static PyObject* make_python_function = callback_factory("make_python_function");

    // create the python wrapper function
    PyObjectPtr wrapper(
        PyObject_CallFunctionObjArgs(
          make_python_function,
          capsule.get(),
          pyFunctionName.get(),
          NULL));

    if (wrapper.is_null())
      throw PythonException(py_fetch_error());

    // return the wrapper
    return wrapper.detach();

  }

  // default fallback, wrap the r object in a py capsule
  return py_capsule_new(sexp);

}

// [[Rcpp::export]]
PyObjectRef r_to_py_impl(RObject object, bool convert) {
  GILScope _gil;
  return py_ref(r_to_py_cpp(object, convert), convert);
}

class AllowPyThreadsScope
{
private:
  PyThreadState *_save;

public:
  AllowPyThreadsScope() {
    _save = PyEval_SaveThread();
  }

  ~AllowPyThreadsScope() {
    PyEval_RestoreThread(_save);
  }
};

// custom module used for calling R functions from python wrappers


void safe_print_value(SEXP value, const char* warn_print_failed) {
    // Use R_ToplevelExec to safely execute Rf_PrintValue with an inlined lambda
    if (!R_ToplevelExec([](void* data) -> void {
            Rf_PrintValue(static_cast<SEXP>(data));
        }, value)) {
        // Handle the case where Rf_PrintValue failed due to an error
        Rf_warning("%s", warn_print_failed);
    }
}

// The caller owns the non-null reference.
struct PythonCallResult {
  PyObject* value;
  PyObject* exception;

  static PythonCallResult interrupt() {
    Py_IncRef(PyExc_KeyboardInterrupt);
    return {NULL, PyExc_KeyboardInterrupt};
  }

  static PythonCallResult error(const char* message) {
    return {NULL, PyUnicode_FromString(message)};
  }
};

// Accesses the R API. Must run on the main thread.
PythonCallResult actually_call_r_function(PyObject* args, PyObject* keywords) {
  GILScope _gil;
  PyObject* capsule = PyTuple_GetItem(args, 0);
  RObject rFunction = py_capsule_read(capsule);

  bool convert = (bool)PyCapsule_GetContext(capsule);

  // The first positional argument is the R function capsule.
  Py_ssize_t nargs = PyTuple_Size(args) - 1;
  List rArgs(nargs);
  List rKeywords;

  // Return conversion errors to Python so its except and finally blocks run.
  try {
    ScopedAssign guard(&converting_callback_args, true);

    for (Py_ssize_t i = 0; i < nargs; i++)
      rArgs[i] = py_to_r(PyTuple_GetItem(args, i + 1), convert);

    // get keyword arguments
    Py_ssize_t nkeywords = keywords ? PyDict_Size(keywords) : 0;
    if (nkeywords) {

      if (convert) {
        rKeywords = py_to_r(keywords, convert);
      } else {

        PyObject *key, *value;
        Py_ssize_t pos = 0;
        rKeywords = List(nkeywords);
        CharacterVector names(nkeywords);
        Py_ssize_t i = 0;

        while (PyDict_Next(keywords, &pos, &key, &value)) {
          set_stringified_name(names, i, key);
          rKeywords[i] = py_to_r(value, convert);
          i++;
        }

        rKeywords.names() = names;
      }

      // do.call() can escape unrepresentable keywords into other names.
      // Only check the round trip if R translated the name.
      SEXP names = Rf_getAttrib(rKeywords, R_NamesSymbol);
      for (Py_ssize_t i = 0; i < nkeywords; ++i) {
        SEXP key = STRING_ELT(names, i);
        const char* native = Rf_translateChar(key);
        if (native != CHAR(key) &&
            strcmp(CHAR(key), Rf_reEnc(native, CE_NATIVE, CE_UTF8, 0)) != 0)
          return PythonCallResult::error(
            "Python keyword names must be representable in R's native encoding.");
      }
    }

  } catch (const CallbackConversionError& e) {
    return PythonCallResult{NULL, r_to_py(e.condition, true)};
  } catch (const PythonException& e) {
    return PythonCallResult{NULL, r_to_py(e.condition, true)};
  } catch (const Rcpp::internal::InterruptedException&) {
    return PythonCallResult::interrupt();
  } catch (const std::exception& e) {
    return PythonCallResult::error(e.what());
  }

  static SEXP call_r_function_s = []() {
    // Use an expression that deparses nicely for traceback printing purposes
    SEXP cl = Rf_lang3(Rf_install(":::"), Rf_install("reticulate"), Rf_install("call_r_function"));
    R_PreserveObject(cl);
    return cl;
  }();

  RObject call_r_func_call(
    TYPEOF(rFunction) == CLOSXP
      ? Rf_lang4(call_r_function_s, rFunction, rArgs, rKeywords)
      : Rf_lang5(call_r_function_s, rFunction, rArgs, rKeywords, Rf_ScalarLogical(TRUE)));

  PyObject* exception = NULL;
  SEXP err_cnd = NULL;

  try {
    // use current_env() here so that in case of error, rlang::trace_back()
    // prints this frame as a node of the parent rather than a top-level call.
    // Rf_eval() is safe to use here because call_r_function() setups up calling handlers
    // so there should be no risk of a longjump from here
    // Technically we don't need to protct env, since
    // it would already be protected by it's inclusion in the R callstack frames,
    // but rchk flags it anyway, and so ...
    RObject env(current_env());
    Rcpp::List result;
    {
      AllowPyThreadsScope _allow_threads;
      result = Rf_eval(call_r_func_call, env);
    }

    // result is either
    // (return_value, NULL) or
    // (NULL, condition)
    if (result[1] == R_NilValue) { // no error
      PyObject* value = r_to_py(result[0], convert);
      return PythonCallResult {value, NULL};
    }


    // R signaled an error
    // Convert the R error condition to a Python Exception
    err_cnd = result[1];
    exception = r_to_py(err_cnd, true);

  } catch (const PythonException& e) {
    return PythonCallResult{NULL, r_to_py(e.condition, true)};
  } catch (const Rcpp::internal::InterruptedException&) {
    return PythonCallResult::interrupt();
  } catch (const std::exception& e) {
    return PythonCallResult::error(e.what());
  } catch (...) {
    return PythonCallResult::error("(Unknown exception occurred)");
  }

  if (exception == NULL) {
    REprintf("Exception raised when converting R error to Python Exception.");
    if (PyErr_Occurred()) PyErr_Print();
    safe_print_value(err_cnd, "Printing the R error condition raised an error");
  }

  return PythonCallResult{NULL, exception};
}

extern "C" PyObject* call_r_function(PyObject *self, PyObject* args, PyObject* keywords)
{

  GILScope _gil;
  PythonCallResult res;
  if(is_main_thread()) {
    res = actually_call_r_function(args, keywords);
  } else {
    static PyObject* safe_call_r_function_on_main_thread = []() -> PyObject* {
      PyObjectPtr thread_tools(PyImport_ImportModule("rpytools.thread"));
      return PyObject_GetAttrString(thread_tools, "safe_call_r_function_on_main_thread");
    }();

    PyObjectPtr res_(PyObject_Call(safe_call_r_function_on_main_thread, args, keywords));
    if (res_.is_null())
      return NULL;

    PyObject *exception = PyTuple_GetItem(res_, 1);
    if (exception == Py_None) { // No Exception raised

      PyObject *value = PyTuple_GetItem(res_, 0);
      Py_IncRef(value);
      res = PythonCallResult{value, NULL};

    } else { // Exception raised

      Py_IncRef(exception);
      res = PythonCallResult {NULL, exception};

    }
  }

  if (res.value)
    return res.value;

  // PyErr_SetObject and PyErr_SetNone borrow their arguments.
  PyObjectPtr exception(res.exception);
  if (exception.is_null()) {
    exception.assign(PyUnicode_FromString("(Unknown exception)"));
    if (exception.is_null())
      return NULL;
  }
  PyObject* exc = exception.get();
  if (PyExceptionInstance_Check(exc))
    PyErr_SetObject((PyObject*) Py_TYPE(exc), exc);
  else if (PyExceptionClass_Check(exc))
    PyErr_SetNone(exc);
  else if (PyUnicode_Check(exc) &&
           PyUnicode_CompareWithASCIIString(exc, "KeyboardInterrupt") == 0)
    PyErr_SetNone(PyExc_KeyboardInterrupt);
  else
    PyErr_SetObject(PyExc_RuntimeError, exc);
  return NULL;
}

struct PythonCall {
  PythonCall(PyObject* func, PyObject* data) : func(func), data(data) {
    Py_IncRef(func);
    Py_IncRef(data);
  }
  ~PythonCall() {
    Py_DecRef(func);
    Py_DecRef(data);
  }
  PyObject* func;
  PyObject* data;
private:
  PythonCall(const PythonCall& other);
  PythonCall& operator=(const PythonCall&);
};

int call_python_function(void* data) {

  // cast to call
  PythonCall* call = (PythonCall*)data;

  // call the function
  PyObject* arg = py_is_none(call->data) ? NULL : call->data;
  PyObjectPtr res(PyObject_CallFunctionObjArgs(call->func, arg, NULL));

  // delete the call object (will decref the members)
  delete call;

  // return status as per https://docs.python.org/3/c-api/init.html#c.Py_AddPendingCall
  if (!res.is_null())
    return 0;
  else
    return -1;
}


extern "C" PyObject* schedule_python_function_on_main_thread(
                PyObject *self, PyObject* args, PyObject* keywords) {


  // arguments are the python function to call and an optional data argument
  // capture them and then incref them so they survive past this call (we'll
  // decref them in the call_python_function callback)
  PyObject* func = PyTuple_GetItem(args, 0);
  PyObject* data = PyTuple_GetItem(args, 1);

  // create the call object (the func and data will be automaticlaly incref'd then
  // decrefed when the call object is destroyed)
  PythonCall* call = new PythonCall(func, data);

  // Schedule calling the function. Note that we have at least one report of Py_AddPendingCall
  // returning -1, the source code for Py_AddPendingCall is here:
  // https://github.com/python/cpython/blob/faa135acbfcd55f79fb97f7525c8aa6f5a5b6a22/Python/ceval.c#L321-L361
  // From this it looks like it can fail if:
  //
  //   (a) It can't acquire the _PyRuntime.ceval.pending.lock after 100 tries; or
  //   (b) There are more than NPENDINGCALLS already queued
  //
  // As a result we need to check for failure and then sleep and retry in that case.
  //
  // This could in theory result in waiting "forever" but note that if we never successfully
  // add the pending call then we will wait forever anyway as the result queue will
  // never be signaled, i.e. see this code which waits on the call:
  // https://github.com/rstudio/reticulate/blob/b507f954dc08c16710f0fb39328b9770175567c0/inst/python/rpytools/generator.py#L27-L36)
  //
  // As a diagnostic for perverse failure to schedule the call, print a message to stderr
  // every 60 seconds
  //
  const size_t wait_ms = 100;
  size_t waited_ms = 0;
  while(true) {

    // try to schedule the pending call (exit loop on success)
    if (Py_AddPendingCall(call_python_function, call) == 0)
      break;

    // Let the main thread acquire the GIL and drain the pending-call queue.
    {
      AllowPyThreadsScope allow_threads;
      tthread::this_thread::sleep_for(tthread::chrono::milliseconds(wait_ms));
    }

    // increment total wait time and print a warning every 60 seconds
    waited_ms += wait_ms;
    if ((waited_ms % 60000) == 0)
      PySys_WriteStderr("Waiting to schedule call on main R interpreter thread...\n");
  }

  pending_py_calls_notifier::notify();

  // return none
  Py_IncRef(Py_None);
  return Py_None;
}

#ifdef _WIN32

static void (*s_interrupt_handler)(int) = nullptr;

static int win32_interrupt_handler(long unsigned int ignored) {
  if (s_interrupt_handler != nullptr) {
    s_interrupt_handler(SIGINT);
  }
  return TRUE;
}

#endif

static PyOS_sighandler_t reticulate_setsig(int signum, PyOS_sighandler_t handler) {

#ifdef _WIN32
  s_interrupt_handler = handler;
  SetConsoleCtrlHandler(NULL, FALSE);
  SetConsoleCtrlHandler(win32_interrupt_handler, FALSE);
  SetConsoleCtrlHandler(win32_interrupt_handler, TRUE);
#endif

  return PyOS_setsig(signum, handler);

}


static void interrupt_handler(int signum) {

  // Tell R that an interrupt is pending. This will cause R to signal an
  // "interrupt" R condition next time R_CheckUserInterrupt() is called
  R_interrupts_pending = 1;

  // Tell Python there is an interrupt pending. Internally, this calls Python
  // trip_signal(), but does not raise the exception yet. This will cause Python
  // to call the installed Python handler next time PyCheckSignals() is called.
  // The installed Python handler will then be expected to raise a
  // KeyboardInterrupt exception.
  //
  // This does *not* need the GIL, it is safe to call from the c handler.
  PyErr_SetInterrupt();

  // Now, it is a race between R and Python to handle the interrupt.
  // i.e., if R_CheckUserInterrupt() or PyCheckSignals(), is called first.

  // Reinstall this C handler, as it may have been cleared when invoked by the OS
  reticulate_setsig(signum, interrupt_handler);

}


PyOS_sighandler_t orig_interrupt_handler = NULL;

#ifndef _WIN32
static bool s_restore_sigpipe_handler = false;
static PyOS_sighandler_t s_orig_sigpipe_handler = SIG_DFL;
#endif

PyOS_sighandler_t install_interrupt_handlers_() {
  // Installs a C handler and a Python handler
  // Exported as an R symbol in case the user did some action that cleared the
  // handlers, e.g., calling signal.signal() in Python, and wants to restore
  // the correct handler.

  // First, install the Python handler
  GILScope _gil;
  PyObject *main = PyImport_AddModule("__main__"); // borrowed ref
  PyObject *main_dict = PyModule_GetDict(main); // borrowed ref
  PyObjectPtr locals(PyDict_New());

  const char* string =
    "from rpycall import python_interrupt_handler\n"
    "from signal import signal, SIGINT\n"
    "signal(SIGINT, python_interrupt_handler)\n";

  PyObjectPtr result(PyRun_StringFlags(string, Py_file_input, main_dict, locals, NULL));
  if (result.is_null()) {
    PyErr_Print();
    Rcpp::warning("Failed to set interrupt signal handlers");
    return NULL;
  }

  // install the C handler.
  //
  // This *must* be after setting the Python handler, because signal.signal()
  // will also reset the OS C handler to one that is not aware of R.
  return reticulate_setsig(SIGINT, interrupt_handler);
}

// [[Rcpp::export]]
void install_interrupt_handlers() {
  install_interrupt_handlers_();
}

extern "C"
PyObject* python_interrupt_handler(PyObject *module, PyObject *args)
{
  // This handler is called by Python from PyCheckSignals(), if
  // it sees that trip_signals() had been called.

  // args will be (signalnum, frame), but we ignore them
  GILScope _gil;
  if (R_interrupts_pending == 0) {
    // R won the race to handle the interrupt. The interrupt has already been
    // signaled as an R condition. There is nothing for this handler to do.
     Py_IncRef(Py_None); return Py_None;
  }

  if (R_interrupts_suspended) {
    // Can't handle the interrupt right now, reschedule self.
    //
    // Note, if this rescheduling approach ends up being too aggressive, we can
    // alternatively rely on rescheduling by the event polling worker, which
    // already runs on a throttled schedule. (Perhaps deferring to that after `n`
    // of these aggressive reschedules).
    PyErr_SetInterrupt();
    Py_IncRef(Py_None); return Py_None;
  }

  // Tell R we handled the interrupt and raise a KeyboardInterrupt exception.
  R_interrupts_pending = 0;
  PyErr_SetNone(PyExc_KeyboardInterrupt);
  return NULL;
}


PyMethodDef RPYCallMethods[] = {
  { "call_r_function", (PyCFunction)call_r_function,
    METH_VARARGS | METH_KEYWORDS, "Call an R function" },
  { "schedule_python_function_on_main_thread", (PyCFunction)schedule_python_function_on_main_thread,
    METH_VARARGS | METH_KEYWORDS, "Call a Python function on the main thread" },
  { "python_interrupt_handler", (PyCFunction)python_interrupt_handler,
    METH_VARARGS, "Handle an interrupt signal" },
  { NULL, NULL, 0, NULL }
};

static struct PyModuleDef RPYCallModuleDef = {
  PyModuleDef_HEAD_INIT,
  "rpycall",
  NULL,
  -1,
  RPYCallMethods,
  NULL,
  NULL,
  NULL,
  NULL
};

extern "C" PyObject* initializeRPYCall(void) {
  return PyModule_Create(&RPYCallModuleDef, _PYTHON3_ABI_VERSION);
}


// [[Rcpp::export]]
void py_activate_virtualenv(const std::string& script) {
  GILScope _gil;

  // import runpy
  PyObjectPtr runpy_module(PyImport_ImportModule("runpy"));
  if (runpy_module.is_null())
    throw PythonException(py_fetch_error());

  // get ref to runpy.run_path()
  PyObjectPtr run_path_func(PyObject_GetAttrString(runpy_module, "run_path"));
  if (run_path_func.is_null())
    throw PythonException(py_fetch_error());

  // make a Python string of the script path
  PyObjectPtr py_script_path(PyUnicode_FromString(script.c_str()));
  if (py_script_path.is_null())
    throw PythonException(py_fetch_error());

  // Call runpy.run_path(script_path) function
  PyObjectPtr result(PyObject_CallFunctionObjArgs(run_path_func, py_script_path.get(), NULL));
  if (result.is_null())
    throw PythonException(py_fetch_error());

}

void trace_print(int threadId, PyFrameObject *frame) {
  std::string tracemsg = "";
  while (NULL != frame) {
    std::string filename = as_std_string(frame->f_code->co_filename);
    std::string funcname = as_std_string(frame->f_code->co_name);
    tracemsg = funcname + " " + tracemsg;

    frame = frame->f_back;
  }

  tracemsg = "THREAD: [" + tracemsg + "]\n";
  PySys_WriteStderr(tracemsg.c_str());
}

void trace_thread_main(void* aArg) {


  int* tracems = (int*)aArg;

  while (true) {
    PyGILState_STATE gstate;
    gstate = PyGILState_Ensure();

    PyThreadState* pState = PyGILState_GetThisThreadState();

    while (pState != NULL) {
      trace_print(pState->thread_id, pState->frame);
      pState = PyThreadState_Next(pState);
    }

    PyGILState_Release(gstate);

    tthread::this_thread::sleep_for(tthread::chrono::milliseconds(*tracems));
  }
}

tthread::thread* ptrace_thread;
void trace_thread_init(int tracems) {
  ptrace_thread = new tthread::thread(trace_thread_main, &tracems);
}

namespace {

#ifdef _WIN32

SEXP main_process_python_info_win32() {
  // NYI
  return R_NilValue;
}

#else

// a simplified version of loadSymbol adopted from libpython.cpp
void loadSymbol(void* pLib, const std::string& name, void** ppSymbol) {
  *ppSymbol = NULL;
  *ppSymbol = ::dlsym(pLib, name.c_str());
}

SEXP main_process_python_info_unix() {

  // bail early if we already know that Python symbols are not available
  // (initialize as true to first assume symbols are available)
  static bool py_symbols_available = true;
  if (!py_symbols_available)
    return R_NilValue;

  // attempt to load some required Python symbols
  void* pLib = NULL;
  pLib = ::dlopen(NULL, RTLD_NOW | RTLD_GLOBAL);

  if (Py_IsInitialized == NULL)
    loadSymbol(pLib, "Py_IsInitialized", (void**) &Py_IsInitialized);

  if (Py_GetVersion == NULL)
    loadSymbol(pLib, "Py_GetVersion", (void**) &Py_GetVersion);

  ::dlclose(pLib);

  // check and see if loading of these symbols failed
  if (Py_IsInitialized == NULL || Py_GetVersion == NULL) {
    py_symbols_available = false;
    return R_NilValue;
  }

  // retrieve DLL info
  Dl_info dinfo;
  if (dladdr((void*) Py_IsInitialized, &dinfo) == 0) {
    py_symbols_available = false;
    return R_NilValue;
  }

  if (PyGILState_Release == NULL) {
    loadSymbol(pLib, "PyGILState_Release", (void**)&PyGILState_Release);
    // PyGILState_Ensure is always not NULL, since we set it in reticulate_init()
    loadSymbol(pLib, "PyGILState_Ensure", (void**)&PyGILState_Ensure);
  }

  GILScope scope;

  // Discovery can run before the R initialization checks.
  if (Py_GetVersion()[0] < '3')
    stop("Python 3 is required; Python 2 is no longer supported.");

  // read Python program path
  loadSymbol(pLib, "Py_GetProgramFullPath", (void**) &Py_GetProgramFullPath); // deprecated in 3.13
  const std::wstring wide_python_path(Py_GetProgramFullPath());
  std::string python_path = to_string(wide_python_path);

  RObject libpython;
  // read libpython file path
  if (strcmp(dinfo.dli_fname, python_path.c_str()) == 0 ||
      strcmp(dinfo.dli_fname, "python") == 0) {
    // if the library is the same as the executable, it's probably a PIE.
    // Any consequent dlopen on the PIE may fail, return NA to indicate this.
    // when R is embedded by rpy2, dli_fname can be 'python'
    libpython = Rf_ScalarString(R_NaString);
  } else {
    libpython = Rf_mkString(dinfo.dli_fname);
  }

  return List::create(_["python"] = python_path,
                      _["libpython"] = libpython);

}

#endif

} // end anonymous namespace

// [[Rcpp::export]]
SEXP main_process_python_info() {

#ifdef _WIN32
  return main_process_python_info_win32();
#else
  return main_process_python_info_unix();
#endif

}


// [[Rcpp::export]]
void py_clear_error() {
  GILScope _gil;
  DBG("Clearing Python errors.");
  PyErr_Clear();
}

// [[Rcpp::export]]
void py_initialize(const std::string& python,
                   const std::string& libpython,
                   const std::string& pythonhome,
                   const std::string& virtualenv_activate,
                   int python_minor_version,
                   bool interactive,
                   const std::string& numpy_load_error) {

  s_isInteractive = interactive;

  Environment globals(reticulate_get_ns_var(".globals"));
  s_error_hint = as<std::string>(globals["py_last_error_hint"]);

  // load the library
  std::string err;
  if (!libPython().load(libpython, python_minor_version, &err))
    stop(err);

  if (Py_IsInitialized()) {
    // if R is embedded in a python environment, rpycall has to be loaded as a regular
    // module.
    GILScope scope;
    PyImport_AddModule("rpycall");
    PyDict_SetItemString(PyImport_GetModuleDict(), "rpycall", initializeRPYCall());

  } else {

    // set program name
    s_python = to_wstring(python);
    Py_SetProgramName(const_cast<wchar_t*>(s_python.c_str()));

    // set program home
    s_pythonhome = to_wstring(pythonhome);
    Py_SetPythonHome(const_cast<wchar_t*>(s_pythonhome.c_str()));

    // add rpycall module
    PyImport_AppendInittab("rpycall", &initializeRPYCall);

    // initialize python
    Py_InitializeEx(0); // 0 means "do not install signal handlers"
    s_was_python_initialized_by_reticulate = true;

#ifndef _WIN32
    // Python ignores SIGPIPE by default to avoid the process being
    // interrupted during normal pipe / IPC usage (EPIPE is handled as an
    // exception instead). Because reticulate uses Py_InitializeEx(0), we
    // must explicitly mirror that behavior.
    s_orig_sigpipe_handler = PyOS_setsig(SIGPIPE, SIG_IGN);
    s_restore_sigpipe_handler = true;
#endif

    const wchar_t *argv[1] = {s_python.c_str()};
    PySys_SetArgv(1, const_cast<wchar_t**>(argv));

    orig_interrupt_handler = install_interrupt_handlers_();
  }

  initialize_main_thread();
  s_is_python_initialized = true;
  GILScope _gil;

  // initialize type objects
  initialize_type_objects();

  // needed to format Python errors, which the steps below can raise
  initialize_format_exception_only();

  // execute activate_this.py script for virtualenv if necessary
  if (!virtualenv_activate.empty())
    py_activate_virtualenv(virtualenv_activate);

  // resovlve numpy
  if (numpy_load_error.empty())
    import_numpy_api(&s_numpy_load_error);
  else
    s_numpy_load_error = numpy_load_error;

  // initialize trace
  Function sysGetEnv("Sys.getenv");
  RObject tracems_env_( sysGetEnv("RETICULATE_DUMP_STACK_TRACE", 0) );
  std::string tracems_env = as<std::string>(tracems_env_);
  int tracems = ::atoi(tracems_env.c_str());
  if (tracems > 0)
    trace_thread_init(tracems);

  // poll for events while executing python code
  reticulate::event_loop::initialize();

  pending_py_calls_notifier::initialize([]() {
    GILScope _gil;
    R_ToplevelExec([](void* data) {
      // TODO: report back errors to the python thread
      Py_MakePendingCalls();
    }, nullptr);
    flush_std_buffers();
  });
}

bool is_py_finalized = false;

// [[Rcpp::export]]
void py_finalize() {

  if (R_ParseEvalString(".globals$finalized", ns_reticulate) != R_NilValue)
    stop("py_finalize() can only be called once per R session");

  reticulate::event_loop::deinitialize(/*wait =*/ false);
  pending_py_calls_notifier::deinitialize();

  // We shouldn't call PyFinalize() if R is embedded in Python. https://github.com/rpy2/rpy2/issues/872
  if(!s_is_python_initialized || !s_was_python_initialized_by_reticulate)
    return;

  {
    PyGILState_Ensure();
    Py_MakePendingCalls();
    if (orig_interrupt_handler)
      reticulate_setsig(SIGINT, orig_interrupt_handler);

#ifndef _WIN32
    if (s_restore_sigpipe_handler) {
      PyOS_setsig(SIGPIPE, s_orig_sigpipe_handler);
      s_restore_sigpipe_handler = false;
    }
#endif

    is_py_finalized = true;
    Py_Finalize();
  }

  {
    // To allow to call py_initialize() again would take:
    // - tracking and invalidating all objects declared in functions with
    //   `static PyObject*` (including static modules like numpy).
    // - unloading the Python shared library;
    // - setting all loaded symbols to NULL;
    // - check if internal symbols Python loads persist in the process, and
    //   if they need to be somehow discovered and unloaded.
    // - ... problably other things too.
  }

  s_is_python_initialized = false;
  s_was_python_initialized_by_reticulate = false;

  // Make sure that attempting to get the gil again will call
  // `ensure_python_initialized()`, which will now throw an error.
  R_ParseEvalString("local({ "
      "rm(list = names(.globals), envir = .globals); " // clear R-level references to previous config or python objects
      ".globals$finalized <- TRUE; "
      ".globals$py_repl_active <- FALSE; " // used by IDE?
    "})",
    ns_reticulate);
  PyGILState_Ensure = &_initialize_python_and_PyGILState_Ensure;

  // reticulate::event_loop::deinitialize(/*wait =*/ true);
}

// [[Rcpp::export]]
bool py_is_none(PyObjectRef x) {
  GILScope _gil;
  return py_is_none(x.get());
}

// [[Rcpp::export]]
bool py_compare_impl(PyObjectRef a, PyObjectRef b, const std::string& op) {

  GILScope _gil;
  int opcode;
  if (op == "==")
    opcode = Py_EQ;
  else if (op == "!=")
    opcode = Py_NE;
  else if (op == ">")
    opcode = Py_GT;
  else if (op == ">=")
    opcode = Py_GE;
  else if (op == "<")
    opcode = Py_LT;
  else if (op == "<=")
    opcode = Py_LE;
  else
    stop("Unexpected comparison operation " + op);

  // do the comparison
  int res = PyObject_RichCompareBool(a, b, opcode);
  if (res == -1)
    throw PythonException(py_fetch_error());
  else
    return res == 1;
}

// as.character() needs the stored string even for a callable str subclass
// or one that overrides __str__().
// [[Rcpp::export]]
SEXP py_str_value(PyObjectRef x) {
  GILScope _gil;
  return Rf_ScalarString(as_r_char(x));
}

// [[Rcpp::export]]
CharacterVector py_str_impl(PyObjectRef x) {
  GILScope _gil;
  PyObjectPtr str(PyObject_Str(x));
  if (str.is_null())
    throw PythonException(py_fetch_error());
  return Rf_ScalarString(as_r_char(str));
}


//' @export
//' @rdname py_str
// [[Rcpp::export]]
SEXP py_repr(PyObjectRef object) {
  GILScope _gil;

  if(py_is_null_xptr(object))
    return CharacterVector::create(String("<pointer: 0x0>"));

  PyObjectPtr repr(PyObject_Repr(object));

  if (repr.is_null())
    throw PythonException(py_fetch_error());

  return Rf_ScalarString(as_r_char(repr));
}


// [[Rcpp::export]]
void py_print(PyObjectRef x) {
  CharacterVector out = py_str_impl(x);
  Rf_PrintValue(out);
  Rcout << std::endl;
}

// [[Rcpp::export]]
bool py_is_function(PyObjectRef x) {
  GILScope _gil;
  return PyFunction_Check(x) == 1;
}




// [[Rcpp::export]]
bool py_numpy_available_impl() {
  return haveNumPy();
}


// [[Rcpp::export]]
CharacterVector py_list_attributes_impl(PyObjectRef x) {
  GILScope _gil;
  PyObject* x_ = x.get(); // ensure python initialized, module proxy resolved
  PyObjectPtr attrs(PyObject_Dir(x_));
  if (attrs.is_null())
    throw PythonException(py_fetch_error());

  Py_ssize_t len = PyList_Size(attrs);
  CharacterVector attributes(len);
  for (Py_ssize_t i = 0; i < len; ++i)
    SET_STRING_ELT(attributes, i, as_r_name(PyList_GetItem(attrs, i)));
  return attributes;
}


// [[Rcpp::export(rng = false)]]
SEXP py_get_convert(PyObjectRef x) {
  return Rf_ScalarLogical(x.convert());
}

// [[Rcpp::export]]
SEXP py_set_convert(PyObjectRef x, bool value) {
  Rf_defineVar(sym_convert, Rf_ScalarLogical(value), x.get_refenv());
  return x;
}


// [[Rcpp::export]]
PyObjectRef py_new_ref(PyObjectRef x, SEXP convert) {
  bool convert_ = (convert == R_NilValue)
  ? x.convert() :
  ((bool) Rf_asLogical(convert));

  GILScope _gil;
  PyObject* pyobj = x.get();
  Py_IncRef(pyobj);
  return py_ref(pyobj, convert_);
}


//' Check if a Python object has an attribute
//'
//' Check whether a Python object \code{x} has an attribute
//' \code{name}.
//'
//' @param x A python object.
//' @param name The attribute to be accessed.
//'
//' @return \code{TRUE} if the object has the attribute \code{name}, and
//'   \code{FALSE} otherwise.
//' @export
// [[Rcpp::export(rng = false)]]
bool py_has_attr(PyObjectRef x, const char* name) {
  GILScope _gil;
  return py_has_attr(x.get(), name);
}

//' Get an attribute of a Python object
//'
//' @param x Python object
//' @param name Attribute name
//' @param silent \code{TRUE} to return \code{NULL} if the attribute
//'  doesn't exist (default is \code{FALSE} which will raise an error)
//'
//' @return Attribute of Python object
//' @export
// [[Rcpp::export(rng = false)]]
PyObjectRef py_get_attr(PyObjectRef x,
                        const char* name,
                        bool silent = false)
{
  GILScope _gil;
  PyObject* attr = silent ? get_optional_attr(x.get(), name) : get_attr(x.get(), name);
  if (attr == NULL)
    return PyObjectRef(R_NilValue, false);
  return PyObjectRef(attr, x.convert());
}

// Python callables and exceptions keep their wrappers even for scalar
// subclasses. An R primitive converts back to the original R function.
static SEXP py_convert_result(PyObjectPtr& value) {
  if ((PyCallable_Check(value) && !is_r_primitive(value)) ||
      PyExceptionInstance_Check(value))
    return py_ref(value.detach(), true);
  return py_to_r_cpp(value, true);
}

// Brackets use Python integers for whole numbers. Explicit py_get_item()
// keeps the ordinary R to Python conversion, including for whole doubles.
static PyObject* bracket_key(SEXP key) {
  if (Rf_isObject(key))
    return r_to_py(key, false);
  if (TYPEOF(key) == INTSXP)
    return r_integer_to_py(key);
  if (TYPEOF(key) != REALSXP)
    return r_to_py(key, false);

  // Preserve a mixed vector as a whole. Only scalar keys can use Python
  // integers outside the range of non-missing R integers.
  R_xlen_t n = XLENGTH(key);
  const double* data = REAL(key);
  for (R_xlen_t i = 0; i < n; ++i) {
    double v = data[i];
    if (!std::isfinite(v) || v != std::trunc(v) ||
        (n != 1 && std::abs(v) > INT_MAX))
      return r_to_py(key, false);
  }

  return r_vector_to_py(n, [data](R_xlen_t i) {
    return PyLong_FromDouble(data[i]);
  });
}

static PyObject* get_item(PyObject* x, SEXP key, bool brackets = false) {
  PyObjectPtr py_key(brackets ? bracket_key(key) : r_to_py(key, false));
  return PyObject_GetItem(x, py_key);
}

static bool can_index_by_name(PyObject* x) {
  // Check the mapping slot without binding __getitem__ a second time.
  // Classes without a mapping slot may still support __class_getitem__.
  // Keep attribute priority there unless the class exposes __getitem__.
  return PyMapping_Check(x) || (PyType_Check(x) && py_has_attr(x, "__getitem__"));
}

// Brackets prefer items. For backwards compatibility a single string key can
// also name an attribute, including on objects without __getitem__.
static PyObject* get_item_or_attr(PyObject* x, SEXP key) {
  const char* name = TYPEOF(key) == STRSXP && Rf_xlength(key) == 1
    ? as<const char*>(key)
    : NULL;
  if (name && !can_index_by_name(x)) {
    PyObject* attr = get_optional_attr(x, name);
    if (attr)
      return attr;
    name = NULL;
  }

  PyObject* item = get_item(x, key, /*brackets=*/true);
  if (item)
    return item;

  // Only evaluate a fallback property on a miss. Preserve the original
  // item error if the attribute is also unavailable.
  if (name) {
    PyErrorScopeGuard error;
    item = get_optional_attr(x, name);
  }
  if (item == NULL)
    throw PythonException(py_fetch_error());
  PyErr_Clear();
  return item;
}

// [[Rcpp::export(rng = false)]]
SEXP py_get_attr_or_item(PyObjectRef x, SEXP name, bool prefer_attr,
                         SEXP caller, SEXP on_missing = R_NilValue) {
  // Ordinary objects return NULL for a serialized reference. Modules report
  // invalid references and can resolve a delayed import on first use.
  if (on_missing == R_NilValue && x.is_null_xptr())
    return R_NilValue;

  RObject result;
  bool found;
  {
    GILScope _gil;
    PyObject* object = x.get();
    PyObjectPtr value;
    if (!prefer_attr)
      value.assign(get_item_or_attr(object, name));
    else if (on_missing == R_NilValue)
      value.assign(get_attr(object, as<const char*>(name)));
    else
      value.assign(get_optional_attr(object, as<const char*>(name)));

    found = !value.is_null();
    if (found) {
      if (!x.convert())
        return py_ref(value.detach(), false);
      result = py_convert_result(value);
    }
  }
  // Python None also converts to NULL. Only a failed lookup uses the fallback.
  if (!found)
    return eval_call(on_missing, x, name);
  return py_to_r_dispatch(result, caller);
}


//' Set an attribute of a Python object
//'
//' @param x Python object
//' @param name Attribute name
//' @param value Attribute value
//'
//' @export
// [[Rcpp::export(invisible = true)]]
PyObjectRef py_set_attr(PyObjectRef x,
                        const std::string& name,
                        RObject value)
{
  GILScope _gil;
  PyObject* x_ = x.get(); // ensure python initialized, module proxy resolved
  PyObjectPtr value_(r_to_py(value, x.convert()));
  int res = PyObject_SetAttrString(x_, name.c_str(), value_);
  if (res != 0)
    throw PythonException(py_fetch_error());
  return x;
}

//' Delete an attribute of a Python object
//'
//' @param x A Python object.
//' @param name The attribute name.
//'
//' @export
// [[Rcpp::export(invisible = true)]]
PyObjectRef py_del_attr(PyObjectRef x, const std::string& name)
{
  GILScope _gil;
  PyObject* x_ = x.get(); // ensure python initialized, module proxy resolved
  int res = PyObject_SetAttrString(x_, name.c_str(), NULL);
  if (res != 0)
    throw PythonException(py_fetch_error());
  return x;
}

//' @rdname py_get_item
//' @export
// [[Rcpp::export(rng = false)]]
PyObjectRef py_get_item(PyObjectRef x, SEXP key, bool silent = false)
{
  GILScope _gil;
  PyObject* item = get_item(x.get(), key);
  if (item == NULL) {
    if (!silent)
      throw PythonException(py_fetch_error());
    PyErr_Clear();
    return PyObjectRef(R_NilValue, false);
  }
  return PyObjectRef(item, x.convert());
}

//' @rdname py_get_item
//' @export
// [[Rcpp::export(invisible = true)]]
PyObjectRef py_set_item(PyObjectRef x, RObject key, RObject value)
{
  GILScope _gil;
  PyObject* x_ = x.get(); // ensure python initialized, module proxy resolved
  PyObjectPtr py_key(r_to_py(key, true));
  PyObjectPtr py_val(r_to_py(value, true));

  int res = PyObject_SetItem(x_, py_key, py_val);
  if (res != 0)
    throw PythonException(py_fetch_error());
  return x;
}

//' @rdname py_get_item
//' @export
// [[Rcpp::export(invisible = true)]]
PyObjectRef py_del_item(PyObjectRef x, RObject key) {
  GILScope _gil;
  PyObject* x_ = x.get(); // ensure python initialized, module proxy resolved
  PyObjectPtr pyKey(r_to_py(key, true));
  int res = PyObject_DelItem(x_, pyKey.get());
  if (res != 0)
    throw PythonException(py_fetch_error());
  return x;
}


// [[Rcpp::export]]
IntegerVector py_get_attr_types(
    PyObjectRef x,
    CharacterVector attrs,
    bool resolve_properties = false)
{
  GILScope _gil;
  PyObject* x_ = x.get(); // ensure python initialized, module proxy resolved
  const int UNKNOWN     =  0;
  const int VECTOR      =  1;
  const int ARRAY       =  2;
  const int LIST        =  4;
  const int ENVIRONMENT =  5;
  const int FUNCTION    =  6;
  PyErrorScopeGuard _g;
  PyObjectPtr type( PyObject_GetAttrString(x_, "__class__") );

  R_xlen_t n = attrs.size();
  IntegerVector types = no_init(n);
  for (R_xlen_t i = 0; i < n; i++) {
    const char* name = CHAR(STRING_ELT(attrs, i));

    // check if this is a property; if so, avoid resolving it unless
    // requested as this could imply running arbitrary Python code
    if (!resolve_properties) {
      PyObjectPtr attr(PyObject_GetAttrString(type, name));
      if (attr.is_null())
        PyErr_Clear();
      else if (PyObject_TypeCheck(attr, PyProperty_Type)) {
        types[i] = UNKNOWN;
        continue;
      }
    }

    PyObjectPtr attr(PyObject_GetAttrString(x_, name));

    if(attr.is_null()) {
      PyErr_Clear();
      types[i] = UNKNOWN;
    }
    else if (attr.get() == Py_None)
      types[i] = UNKNOWN;
    else if (PyType_Check(attr))
      types[i] = UNKNOWN;
    else if (PyCallable_Check(attr))
      types[i] = FUNCTION;
    else if (PyList_Check(attr)  ||
             PyTuple_Check(attr) ||
             PyDict_Check(attr))
      types[i] = LIST;
    else if (isPyArray(attr))
      types[i] = ARRAY;
    else if (PyBool_Check(attr)   ||
             PyLong_Check(attr)   ||
             PyFloat_Check(attr)  ||
             is_python_str(attr))
      types[i] = VECTOR;
    else if (PyObject_IsInstance(attr, (PyObject*)PyModule_Type))
      types[i] = ENVIRONMENT;
    else
      // presume that other types are objects
      types[i] = LIST;
  }

  return types;
}


// [[Rcpp::export]]
SEXP py_ref_to_r_with_convert(PyObjectRef x, bool convert) {
  return py_to_r(x, convert);
}

// [[Rcpp::export]]
SEXP py_ref_to_r(PyObjectRef x) {
  return py_ref_to_r_with_convert(x, x.convert());
}

// Keep the argument containers local to the call so they are released
// before we allocate the R result.
static PyObject* py_call(const PyObjectRef& x, SEXP args, bool convert) {
  SEXP names = Rf_getAttrib(args, R_NamesSymbol);
  const R_xlen_t n = Rf_xlength(args);
  auto named = [names](R_xlen_t i) {
    return names != R_NilValue && STRING_ELT(names, i) != R_BlankString;
  };
  R_xlen_t positional = n;
  if (names != R_NilValue) {
    for (R_xlen_t i = 0; i < n; i++) {
      if (named(i))
        positional--;
    }
  }

  // Convert positional arguments first, then keywords, without splitting the R list.
  PyObjectPtr pyArgs(PyTuple_New(positional));
  for (R_xlen_t i = 0, j = 0; i < n; i++) {
    if (named(i))
      continue;
    PyObject* arg = r_to_py(VECTOR_ELT(args, i), convert);
    if (PyTuple_SetItem(pyArgs, j++, arg) != 0) // steals arg
      throw PythonException(py_fetch_error());
  }

  PyObjectPtr pyKeywords;
  if (positional < n) {
    pyKeywords.assign(PyDict_New());
    for (R_xlen_t i = 0; i < n; i++) {
      if (!named(i))
        continue;
      const char* name = as_python_dict_key(STRING_ELT(names, i));
      PyObjectPtr arg(r_to_py(VECTOR_ELT(args, i), convert));
      if (PyDict_SetItemString(pyKeywords, name, arg) != 0)
        throw PythonException(py_fetch_error());
    }
  }

  PyObject* res = PyObject_Call(x, pyArgs, pyKeywords);
  if (res == NULL)
    throw PythonException(py_fetch_error(true));
  return res;
}

// The bridge doesn't draw from R's RNG. R callbacks manage their own RNG state.
// [[Rcpp::export(rng = false)]]
RObject py_call_impl(PyObjectRef x, List args) {
  GILScope _gil;
  bool convert = x.convert();
  return py_ref(py_call(x, args, convert), convert);
}

static SEXP py_call_as_r_impl(SEXP callable, SEXP args, SEXP caller) {
  BEGIN_RCPP
  RObject result;
  {
    PyObjectRef x(callable);
    GILScope _gil;
    bool convert = x.convert();
    PyObjectPtr res(py_call(x, args, convert));
    if (!convert)
      return py_ref(res.detach(), false);
    result = py_convert_result(res);
  }
  // Drop the call's reference and release the GIL before an R method can
  // modify the result or wait for a Python worker.
  return py_to_r_dispatch(result, caller);
  END_RCPP
}

static SEXP cached_base_call(const char* name) {
  SEXP call = PROTECT(Rf_lang1(Rf_findFun(Rf_install(name), R_BaseEnv)));
  R_PreserveObject(call);
  UNPROTECT(1);
  return call;
}

static SEXP py_call_as_r(SEXP, SEXP, SEXP args, SEXP env) {
  static SEXP sys_call = cached_base_call("sys.call");
  static SEXP parent_frame = cached_base_call("parent.frame");
  static SEXP invisible = cached_base_call("invisible");
  SEXP call = PROTECT(Rf_eval(sys_call, env));
  SEXP caller = PROTECT(Rf_eval(parent_frame, env));

  // Replay the original arguments with list2() for dynamic dots before
  // acquiring the GIL or owning any C++ resources. This includes list2()'s
  // handling of Unicode escapes such as "<U+00E9>" in spliced names.
  SEXP values = R_NilValue;
  if (CDR(call) != R_NilValue) {
    SEXP collect = PROTECT(Rf_lcons(r_func_list2, CDR(call)));
    values = Rf_eval(collect, caller);
    UNPROTECT(1);
  }

  PROTECT(values);
  SEXP result = PROTECT(py_call_as_r_impl(CADR(args), values, caller));

  // .External2 preserves visibility. Evaluate invisible() or a visible NULL
  // to reset it after callbacks, without evaluating the result itself.
  Rf_eval(result == R_NilValue ? invisible : R_NilValue, R_BaseEnv);
  UNPROTECT(4);
  return result;
}

// [[Rcpp::export]]
PyObjectRef py_dict_impl(const List& keys, const List& items, bool convert) {
  GILScope _gil;

  PyObjectPtr dict(PyDict_New());

  for (R_xlen_t i = 0; i < keys.length(); i++) {
    PyObjectPtr key(r_to_py(keys.at(i), convert));
    PyObjectPtr val(r_to_py(items.at(i), convert));
    if (PyDict_SetItem(dict, key, val))
      throw PythonException(py_fetch_error());
  }

  return py_ref(dict.detach(), convert);

}


// [[Rcpp::export(rng = false)]]
SEXP py_dict_get_item(PyObjectRef dict, RObject key) {
  GILScope _gil;
  PyObject* dict_ = dict.get(); // ensure python initialized, module proxy resolved

  if (!PyDict_CheckExact(dict_)) {
    PyObjectRef ref(py_get_item(dict, key, false));
    if(dict.convert()) {
      // py_get_item_impl returns PyObjectRef always
      // RObject, so that the SEXP is protected while ref destructor is called
      // which rchks flags as a potential issue
      return RObject(py_to_r(ref.get(), true)); // py_to_r() does *not* steal a ref
    } else {
      return ref;
    }
  }

  PyObjectPtr pyKey(r_to_py(key, false));

  // NOTE: returns borrowed reference
  // NOTE: does *not* set an exception if key is missing
  PyObject* item = PyDict_GetItem(dict_, pyKey);
  if (item == NULL)
    item = Py_None;

  return py_to_r(item, dict.convert());
}

// [[Rcpp::export]]
void py_dict_set_item(PyObjectRef dict, RObject key, RObject val) {
  GILScope _gil;
  PyObject* dict_ = dict.get(); // ensure python initialized, module proxy resolved

  if (!PyDict_CheckExact(dict_)) {
    py_set_item(dict, key, val);
    return ;
  }

  PyObjectPtr py_key(r_to_py(key, dict.convert()));
  PyObjectPtr py_val(r_to_py(val, dict.convert()));
  if (PyDict_SetItem(dict_, py_key, py_val))
    throw PythonException(py_fetch_error());

}

// [[Rcpp::export]]
int py_dict_length(PyObjectRef dict) {
  GILScope _gil;

  if (!PyDict_CheckExact(dict))
    return PyObject_Size(dict);

  return PyDict_Size(dict);

}

namespace {

PyObject* py_dict_get_keys_impl(PyObject* dict) {
  PyObject* keys;
  if (PyDict_Check(dict)) {
    keys = PyDict_Keys(dict);
  } else {
    // A mapping proxy can return an arbitrary iterable from keys().
    PyObjectPtr iterable(PyObject_CallMethod(dict, "keys", NULL));
    if (iterable.is_null())
      throw PythonException(py_fetch_error());
    keys = PySequence_List(iterable);
  }
  if (keys == NULL)
    throw PythonException(py_fetch_error());
  return keys;
}

} // end anonymous namespace

// [[Rcpp::export]]
PyObjectRef py_dict_get_keys(PyObjectRef dict) {
  GILScope _gil;
  PyObject* keys = py_dict_get_keys_impl(dict);
  return py_ref(keys, dict.convert());
}

// [[Rcpp::export]]
CharacterVector py_dict_get_keys_as_str(PyObjectRef dict) {
  GILScope _gil;
  PyObjectPtr keys(py_dict_get_keys_impl(dict));
  Py_ssize_t len = PyList_Size(keys);
  CharacterVector names(len);
  for (Py_ssize_t i = 0; i < len; ++i)
    set_key_name(names, i, PyList_GetItem(keys, i));
  return names;
}


// [[Rcpp::export]]
PyObjectRef py_tuple(const List& items, bool convert) {
  GILScope _gil;

  R_xlen_t n = items.length();
  PyObjectPtr tuple(PyTuple_New(n));
  for (R_xlen_t i = 0; i < n; i++) {
    PyObject* item = r_to_py(items.at(i), convert);
    // NOTE: reference to arg is "stolen" by the tuple
    int res = PyTuple_SetItem(tuple, i, item);
    if (res != 0)
      throw PythonException(py_fetch_error());
  }

  return py_ref(tuple.detach(), convert);

}

// [[Rcpp::export]]
int py_tuple_length(PyObjectRef tuple) {
  GILScope _gil;
  if (!PyTuple_CheckExact(tuple))
    return PyObject_Size(tuple);

  return PyTuple_Size(tuple);

}


// [[Rcpp::export]]
PyObjectRef py_module_import(const std::string& module, bool convert) {
  GILScope _gil;
  PyObject* pModule = py_import(module);
  if (pModule == NULL)
    throw PythonException(py_fetch_error());

  return py_ref(pModule, convert);

}

// [[Rcpp::export]]
void py_module_proxy_import(PyObjectRef proxy) {
  SEXP refenv = proxy.get_refenv();
  SEXP module_sym = Rf_install("module");
  SEXP r_module = reticulate_get_var_or_null(refenv, module_sym);
  if (r_module != NULL) {
    GILScope _gil;
    std::string module = as<std::string>(Rcpp::RObject(r_module));
    PyObject* pModule = py_import(module);
    if (pModule == NULL)
      throw PythonException(py_fetch_error());
    proxy.set(pModule);
    R_removeVarFromFrame(module_sym, refenv);
  }// else, if !exists("module", <refenv>),
   // then we're unwinding a recursive py_resolve_module_proxy() call, e.g.:
   // -> py_resolve_module_proxy() -> import() -> py_module_onload() ->
   //  <r-hook-that-forces-a-module-proxy> -> py_resolve_module_proxy()
}



// [[Rcpp::export]]
CharacterVector py_list_submodules(const std::string& module) {

  GILScope _gil;
  std::vector<std::string> modules;

  PyObject* modulesDict = PyImport_GetModuleDict();
  PyObject *key, *value;
  Py_ssize_t pos = 0;
  std::string prefix = module + ".";
  while (PyDict_Next(modulesDict, &pos, &key, &value)) {
    if (PyBytes_Check(key) && !py_is_none(value)) {
      std::string name = as_std_string(key);
      if (name.find(prefix) == 0) {
        std::string submodule = name.substr(prefix.length());
        if (submodule.find('.') == std::string::npos)
          modules.push_back(submodule);
      }
    }
  }

  return wrap(modules);
}


// [[Rcpp::export]]
SEXP py_run_string_impl(const std::string& code,
                        bool local = false,
                        bool convert = true)
{
  GILScope _gil;
  PyFlushOutputOnScopeExit flush_;
  // retrieve reference to main module dictionary
  // note: both PyImport_AddModule() and PyModule_GetDict()
  // return borrowed references
  PyObject* main = PyImport_AddModule("__main__");
  PyObject* globals = PyModule_GetDict(main);

  if (local) {

    // create dictionary to capture locals
    PyObjectPtr locals(PyDict_New());

    // run the requested code
    PyObjectPtr res(PyRun_StringFlags(code.c_str(), Py_file_input, globals, locals, NULL));
    if (res.is_null())
      throw PythonException(py_fetch_error());

    // return locals dictionary (detach so we don't decref on scope exit)
    return py_ref(locals.detach(), convert);

  } else {

    // run the requested code
    PyObjectPtr res(PyRun_StringFlags(code.c_str(), Py_file_input, globals, globals, NULL));
    if (res.is_null())
      throw PythonException(py_fetch_error());

    // because globals is borrowed, we need to incref here
    Py_IncRef(globals);
    return py_ref(globals, convert);

  }

}

// [[Rcpp::export]]
PyObjectRef py_run_file_impl(const std::string& file,
                      bool local = false,
                      bool convert = true) {
  GILScope _gil;
  FILE* fp = fopen(file.c_str(), "rb");
  if (fp == NULL) stop("Unable to open file '%s'", file);

  PyObject* main = PyImport_AddModule("__main__");  // borrowed reference
  PyObject* globals = PyModule_GetDict(main);       // borrowed reference
  PyObject* locals;

  if (local)
    locals = PyDict_New();  // new reference
  else {
    locals = globals;
    Py_IncRef(locals);
  }

  PyObjectPtr locals_w_finalizer(locals);  // ensure decref on early return

  if (PyDict_SetItemString(locals, "__file__", as_python_str(file)) < 0)
    throw PythonException(py_fetch_error());

  if (PyDict_SetItemString(locals, "__cached__", Py_None) < 0)
    throw PythonException(py_fetch_error());

  PyObjectPtr res(PyRun_FileEx(fp, file.c_str(), Py_file_input, globals,
                               locals, 1));  // 1 here closes fp before it returns

  if (res.is_null())
    throw PythonException(py_fetch_error());

  // try delete dunders; mimic PyRun_SimpleFile() behavior
  if (PyDict_DelItemString(locals, "__file__"))   PyErr_Clear();
  if (PyDict_DelItemString(locals, "__cached__")) PyErr_Clear();

  if (flush_std_buffers() == -1)
    warning(
        "Error encountered when flushing python buffers sys.stderr and "
        "sys.stdout");

  return py_ref(locals_w_finalizer.detach(), convert);
}

// [[Rcpp::export]]
SEXP py_eval_impl(const std::string& code, bool convert = true) {
  GILScope _gil;
  // compile the code
  PyObjectPtr compiledCode(Py_CompileStringExFlags(
    code.c_str(), "reticulate_eval", Py_eval_input, NULL, 0));

  if (compiledCode.is_null())
    throw PythonException(py_fetch_error());

  // execute the code
  PyObject* main = PyImport_AddModule("__main__");
  PyObject* dict = PyModule_GetDict(main);
  PyObjectPtr local_dict(PyDict_New());
  PyObjectPtr res(PyEval_EvalCode(compiledCode, dict, local_dict));
  if (res.is_null())
    throw PythonException(py_fetch_error());

  // return (convert to R if requested)
  return py_to_r(res, convert);
}

class PyBuffer {
protected:
  Py_buffer view = {};

public:
  explicit PyBuffer(PyObject* x, int flags = PyBUF_SIMPLE) {
    // Arrow uses None for an absent validity bitmap.
    if (x != Py_None && PyObject_GetBuffer(x, &view, flags) < 0)
      throw PythonException(py_fetch_error());
  }

  PyBuffer(const PyBuffer&) = delete;
  PyBuffer& operator=(const PyBuffer&) = delete;
  ~PyBuffer() { PyBuffer_Release(&view); }

  const char* data() const { return static_cast<const char*>(view.buf); }
  Py_ssize_t bytes() const { return view.len; }
};

// Series.to_numpy(copy=False) can return a strided view of the original data.
template <typename T>
class PandasBuffer : private PyBuffer {
public:
  explicit PandasBuffer(PyObject* array) : PyBuffer(array, PyBUF_STRIDES) {
    if (view.ndim != 1 || view.itemsize != sizeof(T))
      stop("Unexpected buffer for pandas nullable array");
  }

  Py_ssize_t size() const { return view.shape[0]; }

  T operator[](Py_ssize_t i) const {
    // NumPy views need not be aligned.
    T value;
    memcpy(&value, data() + i * view.strides[0], sizeof(T));
    return value;
  }
};

template <int RTYPE, typename T>
RObject pandas_nullable_copy(const PandasBuffer<T>& data,
                            const PandasBuffer<npy_bool>* mask) {
  Vector<RTYPE> output = no_init(data.size());
  for (Py_ssize_t i = 0, n = data.size(); i < n; ++i) {
    if (mask && (*mask)[i])
      output[i] = Rcpp::traits::get_na<RTYPE>();
    else if (RTYPE == LGLSXP)
      output[i] = data[i] != 0;
    else if (RTYPE == REALSXP && data[i] != data[i])
      output[i] = R_NaN; // One NaN payload is reserved for R's NA.
    else
      output[i] = data[i];
  }
  return output;
}

// Signed 64-bit values with options(reticulate.int64_as_bit64 = TRUE).
template <typename T>
RObject pandas_nullable_integer64(const PandasBuffer<T>& data,
                                  const PandasBuffer<npy_bool>* mask) {
  ensure_bit64_loaded();
  NumericVector output = no_init(data.size());
  double* out = REAL(output);
  for (Py_ssize_t i = 0, n = data.size(); i < n; ++i) {
    bool missing = mask && (*mask)[i];
    write_int64(&out[i], missing ? INT64_MIN : static_cast<int64_t>(data[i]));
  }
  set_integer64_class(output);
  return output;
}

template <typename T, int RTYPE = INTSXP>
RObject pandas_nullable_values(PyObject* values, PyObject* missing) {
  PandasBuffer<T> data(values);
  auto copy = [&](const PandasBuffer<npy_bool>* mask) {
    if (std::is_same<T, int64_t>::value && int64_as_bit64_enabled())
      return pandas_nullable_integer64(data, mask);
    // Choose the result type before allocating it. R reserves INT_MIN for NA.
    // Missing entries were filled with zero, which is always in range.
    if (RTYPE == INTSXP && sizeof(T) >= sizeof(int)) {
      for (Py_ssize_t i = 0, n = data.size(); i < n; ++i) {
        double value = data[i];
        if (value <= INT_MIN || value > INT_MAX)
          return pandas_nullable_copy<REALSXP>(data, mask);
      }
    }
    return pandas_nullable_copy<RTYPE>(data, mask);
  };

  if (!missing)
    return copy(nullptr);
  PandasBuffer<npy_bool> mask(missing);
  if (data.size() != mask.size())
    stop("Nullable values and mask differ in length");
  return copy(&mask);
}

// String Series retain the one-dimensional shape of the NumPy conversion.
static CharacterVector pandas_string_array(PyObject* values) {
  Py_ssize_t n = PyObject_Size(values);
  if (n < 0)
    throw PythonException(py_fetch_error());
  if (n > INT_MAX)
    stop("String array dimension exceeds R's integer limit");
  return Rf_allocArray(STRSXP, IntegerVector::create(static_cast<int>(n)));
}

// Python-backed strings already live in an object array. Iterate it without
// taking the snapshot needed for arbitrary objects and their S3 callbacks.
static SEXP pandas_python_strings(PyObject* series) {
  PyObjectPtr strings(PyObject_CallMethod(series, "to_numpy", NULL));
  if (strings.is_null())
    throw PythonException(py_fetch_error());
  PyObjectPtr iter(PyObject_GetIter(strings));
  if (iter.is_null())
    throw PythonException(py_fetch_error());

  PyObjectPtr na(get_pandas_na());
  CharacterVector output = pandas_string_array(strings);
  for (int i = 0, n = output.size(); i < n; ++i) {
    PyObjectPtr item(PyIter_Next(iter));
    if (item.is_null())
      throw PythonException(py_fetch_error());
    set_string_element(output, i, item, na);
  }
  return output;
}

// Arrow string arrays have a validity bitmap, a table of byte offsets, and
// UTF-8 data. A slice shares all three buffers with the original array.
template <typename Offset>
void copy_arrow_strings(SEXP output, Py_ssize_t dest, PyObject* chunk, Py_ssize_t n) {
  PyObjectPtr offset(get_attr(chunk, "offset"));
  Py_ssize_t start = PyLong_AsSsize_t(offset);
  if (start == -1 && PyErr_Occurred())
    throw PythonException(py_fetch_error());
  PyObjectPtr buffers(PyObject_CallMethod(chunk, "buffers", NULL));
  if (buffers.is_null())
    throw PythonException(py_fetch_error());
  if (!PyList_Check(buffers) || PyList_Size(buffers) != 3)
    stop("Expected three Arrow string buffers");

  PyBuffer valid(PyList_GetItem(buffers, 0));
  PyBuffer offsets(PyList_GetItem(buffers, 1));
  PyBuffer text(PyList_GetItem(buffers, 2));
  Py_ssize_t count = offsets.bytes() / sizeof(Offset);
  if (start < 0 || start >= count - n ||
      (valid.data() && (start + n - 1) / 8 >= valid.bytes()))
    stop("Arrow string buffers are too short");

  auto at = [&](Py_ssize_t i) {
    Offset value;
    memcpy(&value, offsets.data() + i * sizeof(Offset), sizeof(Offset));
    return value;
  };
  Offset begin = at(start);
  for (Py_ssize_t j = 0; j < n; ++j) {
    Py_ssize_t i = start + j;
    Offset end = at(i + 1);
    if (begin < 0 || end < begin || end > text.bytes())
      stop("Invalid Arrow string offsets");
    if (valid.data() && !(valid.data()[i / 8] & (1 << (i % 8)))) {
      SET_STRING_ELT(output, dest + j, NA_STRING);
    } else if (end == begin) {
      SET_STRING_ELT(output, dest + j, R_BlankString);
    } else {
      if (end - begin > INT_MAX)
        stop("R character strings are limited to 2^31-1 bytes");
      const char* s = text.data() + begin;
      if (std::memchr(s, '\0', end - begin))
        throw Rcpp::embedded_nul_in_string();
      int len = static_cast<int>(end - begin);
      SET_STRING_ELT(output, dest + j, Rf_mkCharLenCE(s, len, CE_UTF8));
    }
    begin = end;
  }
}

// [[Rcpp::export]]
SEXP py_convert_arrow_strings(PyObjectRef x) {
  GILScope _gil;
  PyObjectPtr arrow(PyObject_CallMethod(x, "__arrow_array__", NULL));
  if (arrow.is_null())
    throw PythonException(py_fetch_error());

  // The Arrow type determines the offset width. R's py_str() methods can
  // customize its display independently of the underlying storage.
  PyObjectPtr type(get_attr(arrow, "type"));
  auto is_type = [&](const char* name) {
    PyObjectPtr same(PyObject_CallMethod(type, "equals", "s", name));
    if (same.is_null())
      throw PythonException(py_fetch_error());
    return same.get() == Py_True;
  };

  bool large = is_type("large_string");
  PyObjectPtr decoded;
  if (!large && !is_type("string")) {
    // pandas 2.x also accepts dictionary-encoded strings.
    decoded.assign(PyObject_CallMethod(arrow, "cast", "s", "large_string"));
    if (decoded.is_null())
      throw PythonException(py_fetch_error());
    large = true;
  }
  PyObject* array = decoded.is_null() ? arrow.get() : decoded.get();
  PyObjectPtr iter(PyObject_CallMethod(array, "iterchunks", NULL));
  if (iter.is_null())
    throw PythonException(py_fetch_error());

  CharacterVector output = pandas_string_array(array);
  Py_ssize_t size = output.size();
  Py_ssize_t dest = 0;
  while (dest < size) {
    PyObjectPtr chunk(PyIter_Next(iter));
    if (chunk.is_null())
      throw PythonException(py_fetch_error());
    Py_ssize_t n = PyObject_Size(chunk);
    if (n < 0)
      throw PythonException(py_fetch_error());
    if (!n)
      continue;
    if (n > size - dest)
      stop("Arrow string chunk exceeds array length");
    if (large)
      copy_arrow_strings<int64_t>(output, dest, chunk, n);
    else
      copy_arrow_strings<int32_t>(output, dest, chunk, n);
    dest += n;
  }
  return output;
}

// Native datetimes need only their labels. For object arrays, checking S3
// dispatch once is sufficient only if all levels have the same Python type.
bool pandas_can_format_categories(PyObject* values) {
  if (!isPyArray(values))
    return false;
  auto* array = (PyArrayObject*) values;
  int type = PyArray_TYPE(array);
  if (type != NPY_OBJECT)
    return type == NPY_DATETIME;

  // A sliced index can have non-contiguous or reversed storage.
  PyObjectPtr contiguous(PyArray_FromAny(
    values, NULL, 0, 0, NPY_ARRAY_CARRAY_RO, NULL));
  if (contiguous.is_null())
    throw PythonException(py_fetch_error());
  array = (PyArrayObject*) contiguous.get();
  npy_intp n = PyArray_SIZE(array);
  auto** items = (PyObject**) PyArray_DATA(array);
  if (!n || PyUnicode_Check(items[0]))
    return false;
  for (npy_intp i = 1; i < n; ++i)
    if (Py_TYPE(items[i]) != Py_TYPE(items[0]))
      return false;

  // NumPy datetime64 scalars also convert before S3 dispatch.
  if (isPyArrayScalar(items[0])) {
    PyArray_DescrPtr dtype(PyArray_DescrFromScalar(items[0]));
    return dtype.get()->type_num == NPY_DATETIME;
  }

  RObject classes = py_class_names(items[0]);
  SEXP can_format = reticulate_get_ns_var("pandas_can_format_categories");
  return Rf_asLogical(eval_call(can_format, classes));
}

// Both conversions read UTC counts. Restore the zone from the dtype even
// if every value is missing, without changing the instants.
static void set_pandas_timezone(RObject& result, PyObject* tz) {
  if (!tz || tz == Py_None)
    return;
  if (PyUnicode_Check(tz)) {
    // Arrow also accepts numeric offsets such as +03:00, which R cannot
    // use as time zone identifiers.
    std::string name = as_std_string(tz);
    if (!name.empty() && name[0] != '+' && name[0] != '-')
      result.attr("tzone") = name;
  } else if (PyObjectPtr id{timezone_identifier(tz)}) {
    result.attr("tzone") = Rf_ScalarString(as_r_char(id));
  } else {
    // pandas also uses datetime.timezone.utc, which has no zone or key.
    PyObjectPtr datetime(PyImport_ImportModule("datetime"));
    if (datetime.is_null())
      throw PythonException(py_fetch_error());
    PyObjectPtr timezone(get_attr(datetime, "timezone"));
    PyObjectPtr utc(get_attr(timezone, "utc"));
    if (tz == utc.get())
      result.attr("tzone") = "UTC";
  }
}

// Leave final S3 dispatch to the Series or DataFrame converter.
// [[Rcpp::export]]
SEXP py_convert_pandas_series(PyObjectRef series_) {
  GILScope _gil;
  PyObject* series = series_.get();

  PyObjectPtr dtype(get_attr(series, "dtype"));
  const auto name = as_std_string(PyObjectPtr(get_attr(dtype, "name")));
  const auto kind = as_std_string(PyObjectPtr(get_attr(dtype, "kind")));

  using NullableConverter = RObject (*)(PyObject*, PyObject*);
  static const std::map<std::string, NullableConverter> nullable_dtypes = {
    {"Int8", pandas_nullable_values<int8_t>},
    {"Int16", pandas_nullable_values<int16_t>},
    {"Int32", pandas_nullable_values<int32_t>},
    {"Int64", pandas_nullable_values<int64_t>},
    {"UInt8", pandas_nullable_values<uint8_t>},
    {"UInt16", pandas_nullable_values<uint16_t>},
    {"UInt32", pandas_nullable_values<uint32_t>},
    {"UInt64", pandas_nullable_values<uint64_t>},
    {"Float32", pandas_nullable_values<float, REALSXP>},
    {"Float64", pandas_nullable_values<double, REALSXP>},
    {"boolean", pandas_nullable_values<npy_bool, LGLSXP>}
  };
  auto nullable = nullable_dtypes.find(name);

  // Arrow dtypes and the nullable dtype with the same conversion to R.
  static const std::map<std::string, std::string> arrow_dtypes = {
    {"int8[pyarrow]", "Int8"},
    {"int16[pyarrow]", "Int16"},
    {"int32[pyarrow]", "Int32"},
    {"int64[pyarrow]", "Int64"},
    {"uint8[pyarrow]", "UInt8"},
    {"uint16[pyarrow]", "UInt16"},
    {"uint32[pyarrow]", "UInt32"},
    {"uint64[pyarrow]", "UInt64"},
    {"float[pyarrow]", "Float32"},
    {"double[pyarrow]", "Float64"},
    {"bool[pyarrow]", "boolean"},
    {"string[pyarrow]", "string"},
    {"large_string[pyarrow]", "string"}
  };
  auto arrow_dtype = arrow_dtypes.find(name);

  // special treatment for pd.Categorical
  if (name == "category") {

    // get actual values and convert to R
    PyObjectPtr cat(get_attr(series, "cat"));
    PyObjectPtr codes(get_attr(cat, "codes"));
    PyObjectPtr code_values(get_attr(codes, "values"));
    IntegerVector factor = py_to_r(code_values, true);

    // get levels and convert to R
    PyObjectPtr categories(get_attr(dtype, "categories"));
    PyObjectPtr category_values(get_attr(categories, "values"));
    bool format = pandas_can_format_categories(category_values);
    RObject R_levels = format ? R_NilValue : py_to_r(category_values, true);
    if (format || Rf_isObject(R_levels) || TYPEOF(R_levels) == VECSXP) {
      PyObjectRef index(categories.detach(), false);
      R_levels = eval_call(r_func_pandas_category_labels, index, R_levels);
    }

    // get "ordered" attribute
    PyObjectPtr ordered(get_attr(dtype, "ordered"));


    // Conversion already copied the codes into R-owned storage. Reindex in place.
    int* codes_int = INTEGER(factor);
    for (R_xlen_t i = 0, n = factor.size(); i < n; ++i) {
      int code = codes_int[i];
      codes_int[i] = code == -1 ? NA_INTEGER : code + 1;
    }
    factor.attr("dim") = R_NilValue;

    // populate character vector to hold levels
    CharacterVector factor_levels(R_levels);
    factor_levels.attr("dim") = R_NilValue;
    if (Rf_any_duplicated(factor_levels, static_cast<Rboolean>(false)))
      stop("Distinct pandas categories have identical factor labels");

    factor.attr("levels") = factor_levels;
    if (PyObject_IsTrue(ordered))
      factor.attr("class") = CharacterVector({"ordered", "factor"});
    else
      factor.attr("class") = "factor";

    return factor;

  // Datetimes ("M") and timedeltas ("m") share the .dt accessor with periods.
  } else if (kind == "M" || kind == "m") {

    PyObjectPtr pandas(PyImport_ImportModule("pandas"));
    if (pandas.is_null())
      throw PythonException(py_fetch_error());
    PyObjectPtr sparse_dtype(get_attr(pandas, "SparseDtype"));
    int is_sparse = PyObject_IsInstance(dtype, sparse_dtype);
    if (is_sparse < 0)
      throw PythonException(py_fetch_error());
    if (is_sparse) {
      // Keep sparse columns as Python arrays.
      PyObjectPtr values(get_attr(series, "values"));
      return py_to_r_cpp(values, true);
    }

    if (py_has_attr(dtype, "pyarrow_dtype")) {
      // Iterating Arrow scalars can round timestamps or overflow long durations.
      PyObjectPtr values(get_attr(series, "array"));
      PyObjectPtr arrow(PyObject_CallMethod(values, "__arrow_array__", NULL));
      if (arrow.is_null())
        throw PythonException(py_fetch_error());

      TemporalType type = TemporalType::Duration;
      PyObjectPtr utc, timezone;
      if (kind == "M") {
        // Only Arrow timestamps expose tz, which is None for naive timestamps.
        PyObjectPtr arrow_type(get_attr(arrow, "type"));
        PyObject* tz;
        if (PyObject_GetOptionalAttrString(arrow_type, "tz", &tz) < 0)
          throw PythonException(py_fetch_error());
        timezone.assign(tz);
        type = timezone.is_null() ? TemporalType::Date : TemporalType::Timestamp;
        if (tz && tz != Py_None) {
          // PyArrow 10 promotes zoned timestamps to nanoseconds in to_numpy().
          // Drop the zone metadata while preserving the UTC counts and unit.
          PyObjectPtr unit(get_attr(arrow_type, "unit"));
          std::string target = "timestamp[" + as_std_string(unit) + "]";
          utc.assign(PyObject_CallMethod(arrow, "cast", "s", target.c_str()));
          if (utc.is_null())
            throw PythonException(py_fetch_error());
        }
      }
      PyObject* source = utc.is_null() ? arrow.get() : utc.get();
      PyObjectPtr array(PyObject_CallMethod(source, "to_numpy", NULL));
      if (array.is_null())
        throw PythonException(py_fetch_error());
      PyObjectPtr nulls(PyObject_CallMethod(arrow, "is_null", NULL));
      if (nulls.is_null())
        throw PythonException(py_fetch_error());
      RObject result = numpy_temporal_to_r(array, IntegerVector(), type, nulls);
      set_pandas_timezone(result, timezone);
      return result;
    }

    if (kind == "m") {
      PyObjectPtr values(get_attr(series, "values"));
      return numpy_temporal_to_r(values, IntegerVector(), TemporalType::Duration);
    }

    requireNumPy();
    PyObjectPtr array;
    PyObject* tz;
    if (PyObject_GetOptionalAttrString(dtype, "tz", &tz) < 0)
      throw PythonException(py_fetch_error());
    PyObjectPtr timezone(tz);
    if (tz) {
      // Without an explicit dtype, zoned timestamps become Python objects.
      // Request UTC instants in the original unit to avoid nanosecond overflow.
      PyObjectPtr unit(get_attr(dtype, "unit"));
      std::string target = "datetime64[" + as_std_string(unit) + "]";
      array.assign(PyObject_CallMethod(series, "to_numpy", "s", target.c_str()));
    } else {
      array.assign(PyObject_CallMethod(series, "to_numpy", NULL));
    }
    if (array.is_null())
      throw PythonException(py_fetch_error());
    RObject result = py_to_r_cpp(array, true);
    set_pandas_timezone(result, timezone);
    return result;

  } else if (nullable != nullable_dtypes.end()) {
    // Request the native NumPy dtype and fill missing values with zero.
    // The separate mask distinguishes missing entries from real zeros and NaNs.
    PyObjectPtr type(get_attr(dtype, "type"));
    PyObjectPtr values(PyObject_CallMethod(series, "to_numpy", "OOi",
                                           type.get(), Py_False, 0));
    if (values.is_null())
      throw PythonException(py_fetch_error());
    PyObjectPtr array(get_attr(series, "array"));
    PyObjectPtr missing(PyObject_CallMethod(array, "isna", NULL));
    if (missing.is_null())
      throw PythonException(py_fetch_error());
    return nullable->second(values, missing);

  } else if (name == "string") {
    // Before pandas 1.3 only Python storage was available. Arrow-backed
    // strings (including "pyarrow_numpy") dispatch on the array below.
    PyObjectPtr storage(get_optional_attr(dtype, "storage"));
    if (storage.is_null() || as_std_string(storage) == "python")
      return pandas_python_strings(series);

  } else if (arrow_dtype != arrow_dtypes.end()) {
    PyObjectPtr extension(get_attr(series, "array"));
    PyObjectPtr arrow(PyObject_CallMethod(extension, "__arrow_array__", NULL));
    if (arrow.is_null())
      throw PythonException(py_fetch_error());

    // pandas uses chunked arrays. Keep subclasses that don't as Python objects.
    if (py_has_attr(arrow, "iterchunks")) {
      if (arrow_dtype->second == "string")
        return py_convert_arrow_strings(PyObjectRef(extension.detach(), true));

      auto count = [&](const char* attr) {
        PyObjectPtr value(get_attr(arrow, attr));
        Py_ssize_t n = PyLong_AsSsize_t(value);
        if (n == -1 && PyErr_Occurred())
          throw PythonException(py_fetch_error());
        return n;
      };
      PyObjectPtr source, missing;
      bool has_nulls = count("null_count") != 0;
      bool combine = !has_nulls && count("num_chunks") > 1;
      if (has_nulls) {
        PyObjectPtr nulls(PyObject_CallMethod(arrow, "is_null", NULL));
        if (nulls.is_null())
          throw PythonException(py_fetch_error());
        missing.assign(PyObject_CallMethod(nulls, "to_numpy", NULL));
        if (missing.is_null())
          throw PythonException(py_fetch_error());

        // Fill nulls first. Otherwise integers with nulls become doubles.
        PyObjectPtr zero(kind == "b" ? PyBool_FromLong(0) : PyLong_FromLong(0));
        source.assign(PyObject_CallMethod(arrow, "fill_null", "O", zero.get()));
      } else if (combine) {
        // Let Arrow combine the buffers. NumPy conversion of chunked floats
        // can otherwise visit each element individually.
        source.assign(PyObject_CallMethod(arrow, "combine_chunks", NULL));
      } else {
        source.assign(arrow.detach());
      }
      if (source.is_null())
        throw PythonException(py_fetch_error());
      // Array needs zero_copy_only=False for bit-packed Booleans. Older
      // versions of ChunkedArray.to_numpy() accept no arguments.
      PyObjectPtr values(combine
        ? PyObject_CallMethod(source, "to_numpy", "O", Py_False)
        : PyObject_CallMethod(source, "to_numpy", NULL));
      if (values.is_null())
        throw PythonException(py_fetch_error());
      return nullable_dtypes.at(arrow_dtype->second)(values, missing);
    }

  } else {
    PyObjectPtr pandas(PyImport_ImportModule("pandas"));
    if (pandas.is_null())
      throw PythonException(py_fetch_error());
    PyObjectPtr period_dtype(get_attr(pandas, "PeriodDtype"));
    int is_period = PyObject_IsInstance(dtype, period_dtype);
    if (is_period < 0)
      throw PythonException(py_fetch_error());
    if (is_period) {
      // Keep the frequency and interval intact; callers can explicitly choose
      // labels or start/end timestamps in pandas before converting to R.
      PyObjectPtr nat(get_attr(pandas, "NaT"));
      Py_ssize_t size = PyObject_Size(series);
      if (size < 0)
        throw PythonException(py_fetch_error());
      PyObjectPtr iter(PyObject_GetIter(series));
      if (iter.is_null())
        throw PythonException(py_fetch_error());
      List result(size);
      for (Py_ssize_t i = 0; i < size; ++i) {
        PyObjectPtr value(PyIter_Next(iter));
        if (value.is_null())
          throw PythonException(py_fetch_error());
        if (value.get() == nat.get())
          result[i] = LogicalVector::create(NA_LOGICAL);
        else
          result[i] = py_to_r(value, true);
      }
      return result;
    }
  }

  PyObjectPtr values(get_attr(series, "values"));
  return py_to_r_cpp(values, true);
}

// [[Rcpp::export]]
SEXP py_convert_pandas_df(PyObjectRef df) {
  GILScope _gil;

  // pd.DataFrame.items() returns an iterator over (column name, Series) pairs
  PyObjectPtr items(PyObject_CallMethod(df, "items", NULL));
  if (!PyIter_Check(items))
    stop("Cannot iterate over object");

  std::vector<RObject> list;

  while (true) {

    // get next tuple
    PyObjectPtr tuple(PyIter_Next(items));
    if (tuple.is_null()) {
      if (PyErr_Occurred())
        throw PythonException(py_fetch_error());
      else
        break;
    }

    // access Series in slot 1
    PyObjectPtr series(PySequence_GetItem(tuple, 1));

    // delegate to py_convert_pandas_series
    PyObjectRef series_ref(series.detach(), true);
    RObject R_obj = py_to_r_dispatch(py_convert_pandas_series(series_ref));

    list.push_back(R_obj);

  }

  return List(list.begin(), list.end());

}

PyObject* na_mask (SEXP x) {

  const size_t n(XLENGTH(x));
  npy_intp dims(n);

  PyObject* mask(PyArray_SimpleNew(1, &dims, NPY_BOOL));
  if (!mask) throw PythonException(py_fetch_error());

  // Instead of using R's Logical
  // data points to mask 'owned' memory, so we don't need to free it.
  bool* data = (bool*) PyArray_DATA((PyArrayObject*) mask);
  if (!data) throw PythonException(py_fetch_error());

  size_t i;

  // This is modified from R primitive do_isna - backing the `is.na()`:
  // https://github.com/wch/r-source/blob/6b5d4ca5d1e3b4b9e4bbfb8f75577aff396a378a/src/main/coerce.c#L2221
  // Unfortunately couldn't find a simple way to find NA's for whichever atomic type.
  switch (TYPEOF(x)) {
  case LGLSXP:
    for (i = 0; i < n; i++)
      data[i] = (LOGICAL_ELT(x, i) == NA_LOGICAL);
    break;
  case INTSXP:
    for (i = 0; i < n; i++)
      data[i] = (INTEGER_ELT(x, i) == NA_INTEGER);
    break;
  case REALSXP:
    if (is_integer64(x)) {
      for (i = 0; i < n; i++)
        data[i] = (read_int64(REAL_ELT(x, i)) == INT64_MIN);
      break;
    }
    for (i = 0; i < n; i++)
      data[i] = ISNAN(REAL_ELT(x, i));
    break;
  case CPLXSXP:
    for (i = 0; i < n; i++) {
      Rcomplex v = COMPLEX_ELT(x, i);
      data[i] = (ISNAN(v.r) || ISNAN(v.i));
    }
    break;
  case STRSXP:
    for (i = 0; i < n; i++)
      data[i] = (STRING_ELT(x, i) == NA_STRING);
    break;
  }

  return mask;
}

PyObject* r_to_py_pandas_nullable_series(const RObject& column, SEXP dim) {

  PyObject* constructor;
  // integer64 columns become nullable Int64 columns.
  switch (is_integer64(column) ? INTSXP : TYPEOF(column)) {
  case INTSXP:
    const static PyObject* IntArray(
        PyObject_GetAttrString(pandas_arrays(), "IntegerArray")
    );
    constructor = const_cast<PyObject*>(IntArray);
    break;
  case REALSXP:
    const static PyObject* FloatArray(
        PyObject_GetAttrString(pandas_arrays(), "FloatingArray")
    );
    constructor =  const_cast<PyObject*>(FloatArray);
    break;
  case LGLSXP:
    const static PyObject* BoolArray(
        PyObject_GetAttrString(pandas_arrays(), "BooleanArray")
    );
    constructor =  const_cast<PyObject*>(BoolArray);
    break;
  case STRSXP:
    const static PyObject* StringArray(
        PyObject_GetAttrString(pandas_arrays(), "StringArray")
    );
    constructor =  const_cast<PyObject*>(StringArray);
    break;
  default:
    Rcpp::stop("R type not handled. Please supply one of int, double, logical or character");
  }

  if (!constructor) {
    // if the constructor is not available it means that the user doesn't have
    // the minimum pandas version.
    // we show a warning and force the numpy construction.
    Rcpp::warning(
      "Nullable data types require pandas version >= 1.2.0. "
      "Forcing numpy cast. Use `options(reticulate.pandas_use_nullable_dtypes = FALSE)` "
      "to disable this warning."
    );

    return r_to_py_numpy(column, dim);
  }

  // strings are not built using np array + mask. Instead they take a
  // np array with OBJECT type, with None's in the place of NA's
  if (TYPEOF(column) == STRSXP) {
    PyObjectPtr args(PyTuple_New(1));
    PyTuple_SetItem(args, 0, (PyObject*)r_to_py_numpy(column, dim));

    PyObject* pd_col(PyObject_Call(constructor, args, NULL));

    if (!pd_col) {
      // it's likely that the error is caused by using an old version of pandas
      // that don't accept `None` as a `NA` value.
      // we force the old cast method after a warning.
      Rcpp::warning(
        "String nullable data types require pandas version >= 1.5.0. "
        "Forcing numpy cast. Use `options(reticulate.pandas_use_nullable_dtypes = FALSE)` "
        "to disable this warning."
      );

      return r_to_py_numpy(column, dim);
    }

    return pd_col;
  }

  // tuples own the objects - thus we don't leak the value and mask
  PyObjectPtr args(PyTuple_New(3));
  PyTuple_SetItem(args, 0, (PyObject*)r_to_py_numpy(column, dim)); // value
  PyTuple_SetItem(args, 1, (PyObject*)na_mask(column));                // mask
  Py_IncRef(Py_False); // PyTuple_SetItem steals a reference.
  PyTuple_SetItem(args, 2, Py_False);                                  // copy=False

  PyObject* pd_col(PyObject_Call(constructor, args, NULL));
  if (!pd_col)
    throw PythonException(py_fetch_error());
  return pd_col;
}

// Convert seconds and fractions separately. Scaling epoch seconds by 1e9
// can turn an exact millisecond into 999936 ns. Return NULL if either UTC
// or local time might exceed the nanosecond range (offsets are < 24 hours).
// [[Rcpp::export]]
SEXP numpy_datetime64(NumericVector seconds, bool zoned = false,
                      bool microseconds = false) {
  GILScope _gil;
  requireNumPy();
  const int64_t scale = microseconds ? 1000000 : 1000000000;
  const double limit = static_cast<double>(INT64_MAX) / scale - (zoned ? 86400 : 0);
  npy_intp n = seconds.size();
  PyObjectPtr counts(PyArray_SimpleNew(1, &n, NPY_LONGLONG));
  if (counts.is_null())
    throw PythonException(py_fetch_error());
  auto* data = (int64_t*) PyArray_DATA((PyArrayObject*) counts.get());
  for (npy_intp i = 0; i < n; ++i) {
    double t = seconds[i];
    if (ISNAN(t)) {
      data[i] = INT64_MIN; // NaT
      continue;
    }
    if (std::abs(t) >= limit) {
      if (microseconds)
        stop("Timestamp outside the range of datetime64[us]");
      return R_NilValue;
    }

    double whole = std::trunc(t);
    data[i] = static_cast<int64_t>(whole) * scale;
    if (t != whole) {
      double fraction = t - whole;
      double units = std::round(fraction * 1e6);
      // Use exact microseconds when they recover the original timestamp.
      if (!microseconds)
        units = (whole + units / 1e6 == t) ? units * 1000 : std::round(fraction * 1e9);
      data[i] += static_cast<int64_t>(units);
    }
  }

  const char* dtype = microseconds ? "datetime64[us]" : "datetime64[ns]";
  PyObjectPtr values(PyObject_CallMethod(counts.get(), "view", "s", dtype));
  if (values.is_null())
    throw PythonException(py_fetch_error());
  return py_ref(values.detach(), false);
}

// Plain and I() integer64 columns share an int64 NumPy buffer, unless an
// r_to_py() method for integer64 (or AsIs when wrapped in I()) is defined.
static bool is_native_integer64_column(SEXP x) {
  if (!is_plain_integer64(x))
    return false;
  Shield<SEXP> asis(Rf_ScalarLogical(Rf_inherits(x, "AsIs")));
  RObject call(Rf_lang2(r_func_has_r_to_py_integer64_method, asis));
  return !Rf_asLogical(Rcpp_fast_eval(call, ns_reticulate));
}

static bool is_single_column_matrix(SEXP x, SEXP dim) {
  if (dim == R_NilValue || Rf_length(dim) != 2 ||
      INTEGER_ELT(dim, 1) != 1 || !Rf_isVectorAtomic(x))
    return false;

  // I() alone can use the vector conversion, including nullable dtypes, and
  // so can integer64. Preserve S3 dispatch for matrix subclasses, even when
  // wrapped in I().
  return !Rf_isObject(x) || is_native_integer64_column(x) ||
    (Rf_length(Rf_getAttrib(x, R_ClassSymbol)) == 1 && Rf_inherits(x, "AsIs"));
}

// [[Rcpp::export]]
PyObjectRef r_convert_dataframe(RObject dataframe, bool convert) {
  GILScope _gil;
  Function r_convert_dataframe_column(r_func_r_convert_dataframe_column);

  PyObjectRef columns = py_ref(PyDict_New(), convert);
  PyObject* dict = columns.get();

  CharacterVector names = dataframe.attr("names");
  // when this is set we cast R atomic vectors to numpy arrays and don't
  // use pandas dtypes that can handle missing values.
  bool nullable_dtypes = option_is_true("reticulate.pandas_use_nullable_dtypes");

  for (R_xlen_t i = 0, n = Rf_xlength(dataframe); i < n; i++)
  {
    RObject column = VECTOR_ELT(dataframe, i);

    // ensure name is converted to appropriate encoding
    PyObjectPtr name(as_python_str(names[i]));

    int status = 0;

    // pandas needs a 1-D column. Give it a vector view of e.g. scale(x)
    // without changing or copying the R matrix.
    SEXP dim = Rf_getAttrib(column, R_DimSymbol);
    if (is_single_column_matrix(column, dim)) {
      dim = R_NilValue;
    } else if (Rf_isObject(column) && !is_native_integer64_column(column)) {
      // An object with a class attribute, we dispatch to the S3 method
      // and continue to the next column. integer64 columns share the
      // NumPy buffer below.
      // See r_to_py_protected() for why we preserve the result first.
      RObject ref_(r_convert_dataframe_column(column, columns, i + 1));
      PyObjectRef ref(ref_);
      status = PyDict_SetItem(dict, name, ref.get());
      if (status != 0)
        throw PythonException(py_fetch_error());

      continue;
    }

    if (!is_convertible_to_numpy(column)) {
      // Raw columns and columns converted without NumPy use the vector
      // conversion directly so a one-column matrix stays one-dimensional.
      PyObjectPtr value(dim == R_NilValue && Rf_isVectorAtomic(column)
                        ? r_atomic_vector_to_py(column)
                        : r_to_py_cpp(column, convert));
      status = PyDict_SetItem(dict, name, value);
    } else if (!nullable_dtypes || TYPEOF(column) == CPLXSXP) {
      PyObjectPtr value(r_to_py_numpy(column, dim));
      status = PyDict_SetItem(dict, name, value);
    } else {
      // use Pandas nullable data types.
      PyObjectPtr value(r_to_py_pandas_nullable_series(column, dim));
      status = PyDict_SetItem(dict, name, value);
    }

    if (status != 0)
      throw PythonException(py_fetch_error());
  }

  return columns;
}

namespace {

PyObject* r_convert_date_impl(PyObject* datetime,
                              Date date)
{
  // datetime.date can't represent a missing date
  if (date.is_na()) {
    Py_IncRef(Py_None);
    return Py_None;
  }

  PyObjectPtr py_date(PyObject_CallMethod(
      datetime, "date", "iii",
      static_cast<int>(date.getYear()),
      static_cast<int>(date.getMonth()),
      static_cast<int>(date.getDay())));

  if (py_date == NULL)
    throw PythonException(py_fetch_error());

  return py_date.detach();
}

} // end anonymous namespace

// [[Rcpp::export]]
PyObjectRef r_convert_date(DateVector dates, bool convert) {

  GILScope _gil;
  PyObjectPtr datetime(PyImport_ImportModule("datetime"));

  // short path for n == 1
  R_xlen_t n = dates.size();
  if (n == 1) {
    Date date = dates[0];
    return py_ref(r_convert_date_impl(datetime, date), convert);
  }

  // regular path for n > 1
  PyObjectPtr list(PyList_New(n));

  for (R_xlen_t i = 0; i < n; ++i) {
    Date date = dates[i];
    PyList_SetItem(list, i, r_convert_date_impl(datetime, date));
  }

  return py_ref(list.detach(), convert);

}

namespace {

SEXP check_posixt_interrupt(void*) {
  R_CheckUserInterrupt();
  return R_NilValue;
}

} // end anonymous namespace

// [[Rcpp::export]]
PyObjectRef r_convert_posixt(SEXP seconds, SEXP tz) {

  GILScope _gil;

  Shield<SEXP> names(Rf_getAttrib(seconds, R_NamesSymbol));
  Shield<SEXP> coerced(TYPEOF(seconds) == REALSXP
                         ? seconds
                         : Rf_coerceVector(seconds, REALSXP));

  R_xlen_t n = XLENGTH(coerced);
  const auto* data = static_cast<const double*>(DATAPTR_OR_NULL(coerced));

  PyObjectPtr py_tz;
  if (tz == R_NilValue) {
    Py_IncRef(Py_None);
    py_tz.assign(Py_None);
  } else {
    PyObject* tz_obj = PyObjectRef(tz).get();
    Py_IncRef(tz_obj);
    py_tz.assign(tz_obj);
  }

  PyObjectPtr fromtimestamp;
  auto convert_element = [&](double t) -> PyObject* {
    if (ISNAN(t)) {
      Py_IncRef(Py_None);
      return Py_None;
    }

    if (fromtimestamp.is_null()) {
      PyObjectPtr datetime_mod(PyImport_ImportModule("datetime"));
      if (datetime_mod.is_null())
        throw PythonException(py_fetch_error());
      PyObjectPtr datetime_cls(PyObject_GetAttrString(datetime_mod, "datetime"));
      if (datetime_cls.is_null())
        throw PythonException(py_fetch_error());
      fromtimestamp.assign(PyObject_GetAttrString(datetime_cls, "fromtimestamp"));
      if (fromtimestamp.is_null())
        throw PythonException(py_fetch_error());
    }

    PyObjectPtr py_time(PyFloat_FromDouble(t));
    if (py_time.is_null())
      throw PythonException(py_fetch_error());

    PyObject* py_dt = PyObject_CallFunctionObjArgs(
      fromtimestamp.get(), py_time.get(), py_tz.get(), NULL);
    if (py_dt == NULL)
      throw PythonException(py_fetch_error());

    return py_dt;
  };

  if (names != R_NilValue) {
    PyObjectPtr dict(PyDict_New());
    if (dict.is_null())
      throw PythonException(py_fetch_error());

    for (R_xlen_t i = 0; i < n; ++i) {
      if (i % 32 == 0)
        Rcpp::unwindProtect(check_posixt_interrupt, NULL);
      double t = data ? data[i] : REAL_ELT(coerced, i);
      PyObjectPtr item(convert_element(t));
      Shield<SEXP> key(STRING_ELT(names, i));
      const char* name = as_python_dict_key(key);
      if (PyDict_SetItemString(dict, name, item) != 0)
        throw PythonException(py_fetch_error());
    }

    return py_ref(dict.detach(), false);
  }

  PyObjectPtr list(PyList_New(n));
  if (list.is_null())
    throw PythonException(py_fetch_error());

  for (R_xlen_t i = 0; i < n; ++i) {
    if (i % 32 == 0)
      Rcpp::unwindProtect(check_posixt_interrupt, NULL);
    double t = data ? data[i] : REAL_ELT(coerced, i);
    // PyList_SetItem steals the reference returned by convert_element.
    if (PyList_SetItem(list, i, convert_element(t)) != 0)
      throw PythonException(py_fetch_error());
  }

  return py_ref(list.detach(), false);

}


// [[Rcpp::export]]
SEXP py_list_length(PyObjectRef x) {
  GILScope _gil;

  Py_ssize_t value;
  if (PyList_CheckExact(x))
    value = PyList_Size(x);
  else
    value = PyObject_Size(x);

  if (value <= static_cast<Py_ssize_t>(INT_MAX))
    return Rf_ScalarInteger((int) value);
  else
    return Rf_ScalarReal((double) value);
}

// [[Rcpp::export]]
SEXP py_len_impl(PyObjectRef x, SEXP defaultValue = R_NilValue) {
  GILScope _gil;
  PyObject *er_type, *er_value, *er_traceback;
  if (defaultValue != R_NilValue)
    PyErr_Fetch(&er_type, &er_value, &er_traceback);

  Py_ssize_t value = PyObject_Size(x);
  if (value == -1) {
   // object is missing a `__len__` method, or a `__len__` method that
   // intentionally raises an Exception
    if (defaultValue == R_NilValue) {
      throw PythonException(py_fetch_error());
    } else {
      PyErr_Restore(er_type, er_value, er_traceback);
      return defaultValue;
    }
  }

  if (value <= static_cast<Py_ssize_t>(INT_MAX))
    return Rf_ScalarInteger((int) value);
  else
    return Rf_ScalarReal((double) value);
}

// [[Rcpp::export]]
SEXP py_bool_impl(PyObjectRef x, bool silent = false) {
  GILScope _gil;
  int result;
  if(silent) {
    PyErrorScopeGuard _g;

    // evaluate Python `not not x`
    result = PyObject_IsTrue(x);
    // result==-1 should only happen if the object has a
    // __bool__() method that intentionally raises an exception.
    if(result == -1)
      result = NA_LOGICAL;

  } else {

    result = PyObject_IsTrue(x);
    if(result == -1)
      throw PythonException(py_fetch_error());

  }

  return Rf_ScalarLogical(result);
}


// [[Rcpp::export]]
SEXP py_has_method(PyObjectRef object, const std::string& name) {
  GILScope _gil;
  PyObject* object_ = object.get(); // ensure python initialized, module proxy resolved

  PyObjectPtr attr(PyObject_GetAttrString(object_, name.c_str()));
  if (attr.is_null()) {
    PyErr_Clear();
    return Rf_ScalarLogical(false);
  }

  int result = PyMethod_Check(attr);
  return Rf_ScalarLogical(result);
}


//' Unique identifer for Python object
//'
//' Get a globally unique identifier for a Python object.
//'
//' @note In the current implementation of CPython this is the
//'  memory address of the object.
//'
//' @param object Python object
//'
//' @return Unique identifer (as string) or `NULL`
//'
//' @export
// [[Rcpp::export]]
SEXP py_id(PyObjectRef object) {
  if (py_is_null_xptr(object))
    return R_NilValue;
  GILScope _gil;

  std::stringstream id;
  id << (uintptr_t) object.get();

  return CharacterVector({id.str()});
}


// [[Rcpp::export]]
PyObjectRef py_capsule(SEXP x) {
  GILScope _gil;

  return py_ref(py_capsule_new(x), false);
}


// [[Rcpp::export]]
PyObjectRef py_slice(SEXP start = R_NilValue, SEXP stop = R_NilValue, SEXP step = R_NilValue) {
  GILScope _gil;

  auto coerce_slice_arg = [](SEXP x) -> PyObject* {
    if (x == R_NilValue) {
      return NULL;
    }
    if (is_integer64(x))
      return XLENGTH(x) == 1
        ? py_int64(read_int64(REAL_ELT(x, 0)))
        : r_to_py(x, false);
    if (TYPEOF(x) == INTSXP || TYPEOF(x) == REALSXP) {
      return PyLong_FromLong(Rf_asInteger(x));
    }
    if (is_py_object(x)) {
      PyObject* pyobj = PyObjectRef(x, false).get();
      Py_IncRef(pyobj);
      return pyobj;
    }
    return r_to_py(x, false);
  };

  PyObjectPtr start_(coerce_slice_arg(start));
  PyObjectPtr  stop_(coerce_slice_arg(stop));
  PyObjectPtr  step_(coerce_slice_arg(step));

  PyObject* out = PySlice_New(start_, stop_, step_);
  if (out == NULL)
    throw PythonException(py_fetch_error());

  return py_ref(out, false);
}



//' @rdname iterate
//' @export
// [[Rcpp::export]]
SEXP as_iterator(SEXP x) {
  GILScope _gil;

  // If already inherits from iterator, return as is
  if (inherits2(x, "python.builtin.iterator"))
    return x;

  PyObject* iterable;
  PyObjectPtr iterable_ptr;
  bool convert;

  if (is_py_object(x)) {
    // unwrap PyObjectRef / Python objects
    PyObjectRef ref(x, false);
    iterable = ref.get();
    convert = ref.convert();
  }
  else {
    // If not already a py object, cast with r_to_py()
    iterable = r_to_py(x, true);   // returns a new ref
    iterable_ptr.assign(iterable); // decref on scope exit
    convert = true;
  }

  PyObject* iterator(PyObject_GetIter(iterable)); // returns new ref
  if(iterator == NULL)
    throw PythonException(py_fetch_error());

  return py_ref(iterator, convert);
}


// [[Rcpp::export]]
SEXP py_iter_next(PyObjectRef iterator, RObject completed) {
  GILScope _gil;

  if(!PyIter_Check(iterator))
    stop("object is not an iterator");

  PyObjectPtr item(PyIter_Next(iterator));
  if (item.is_null()) {

    // null could mean that iteraton is done so we check to
    // ensure that an error actually occrred
    if (PyErr_Occurred())
      throw PythonException(py_fetch_error());

    // if there wasn't an error then return the 'completed' sentinel
    return completed;

  } else {

    // return R object (PyObjectRef or converted obj)
    return py_to_r(item, iterator.convert());
  }
}


// Traverse a Python iterator or generator

// [[Rcpp::export]]
SEXP py_iterate(PyObjectRef x, Function f, bool simplify = true) {

  GILScope _gil;

  SEXP out;
  { // open scope so we can invoke c++ destructors before
    // calling UNPROTECT on the out object

  // List to return, extended as needed
  RObject list = Rf_allocVector(VECSXP, 64);
  R_xlen_t list_size = 0;

  // skip the default function, unless it's being traced
  bool is_identity = !Rf_isObject(f) &&
    (SEXP) f == reticulate_get_var(Rf_install("identity"), R_BaseEnv);

  // get the iterator
  PyObjectPtr iterator(PyObject_GetIter(x));
  if (iterator.is_null())
    throw PythonException(py_fetch_error());

  bool convert(x.convert());
  int outType = simplify && convert ? NILSXP : VECSXP;
  // loop over it
  while (true) {

    // calling an R function checks for interrupts and time limits
    if (is_identity && list_size % 32 == 0)
      Rcpp::unwindProtect([] { R_CheckUserInterrupt(); return R_NilValue; });

    // check next item
    PyObjectPtr item(PyIter_Next(iterator));
    if (item.is_null()) {
      // null return means either iteration is done or
      // that there is an error
      if (PyErr_Occurred())
        throw PythonException(py_fetch_error());
      else
        break;
    }

    // get sexp (PyObjectRef or converted r obj)
    RObject value = py_to_r(item, convert);
    if (!is_identity)
      value = f(value);

    // Check each result while collecting, including the first one.
    if (outType == NILSXP) {
      switch (TYPEOF(value)) {
      case INTSXP:
      case REALSXP:
      case LGLSXP:
      case STRSXP:
      case CPLXSXP:
        outType = TYPEOF(value);
        break;
      default:
        outType = VECSXP;
      }
    }
    if (outType != VECSXP &&
        (TYPEOF(value) != outType || Rf_isObject(value) || Rf_xlength(value) != 1))
      outType = VECSXP;

    if (list_size == Rf_xlength(list))
      list = Rcpp::unwindProtect([&] {
        return Rf_xlengthgets(list, 2 * list_size);
      });
    SET_VECTOR_ELT(list, list_size++, value);
  }

  if (list_size == 0)
    outType = VECSXP;
  // allocate an R object of type outType
  // copy over the list elements
  out = PROTECT(Rcpp::unwindProtect([&] {
    return Rf_allocVector(outType, list_size);
  }));
  switch (outType)
  {
  case LGLSXP: {
      int *pout = LOGICAL(out);
      for (R_xlen_t i = 0; i < list_size; i++)
          pout[i] = LOGICAL_ELT(VECTOR_ELT(list, i), 0);
      break;
  }

  case INTSXP: {
      int *pout = INTEGER(out);
      for (R_xlen_t i = 0; i < list_size; i++)
          pout[i] = INTEGER_ELT(VECTOR_ELT(list, i), 0);
      break;
  }

  case REALSXP: {
      double *pout = REAL(out);
      for (R_xlen_t i = 0; i < list_size; i++)
          pout[i] = REAL_ELT(VECTOR_ELT(list, i), 0);
      break;
  }

  case CPLXSXP: {
      Rcomplex *pout = COMPLEX(out);
      for (R_xlen_t i = 0; i < list_size; i++)
          pout[i] = COMPLEX_ELT(VECTOR_ELT(list, i), 0);
      break;
  }

  case STRSXP: {
      for (R_xlen_t i = 0; i < list_size; i++)
          SET_STRING_ELT(out, i, STRING_ELT(VECTOR_ELT(list, i), 0));
      break;
  }

  case VECSXP: {
      for (R_xlen_t i = 0; i < list_size; i++)
          SET_VECTOR_ELT(out, i, VECTOR_ELT(list, i));
      break;
  }

  default:
      // should never happen
      Rcpp::stop("Internal error: unexpected type encountered in py_iterate");
  }
  }
  UNPROTECT(1);
  return out;
}


bool try_py_resolve_module_proxy(SEXP proxy) {
  Rcpp::Function py_resolve_module_proxy(r_func_py_resolve_module_proxy);
  return py_resolve_module_proxy(proxy);
}



SEXP py_exception_as_condition(PyObject* object, SEXP refenv) {
  static SEXP names = []() {
    SEXP names = Rf_allocVector(STRSXP, 2);
    R_PreserveObject(names);
    SET_STRING_ELT(names, 0, Rf_mkChar("message"));
    SET_STRING_ELT(names, 1, Rf_mkChar("call"));
    return names;
  }();
  Shield<SEXP> out(Rf_allocVector(VECSXP, 2));

  SET_VECTOR_ELT(out, 0, Rcpp::wrap(conditionMessage_from_py_exception(object)));
  if (PyObjectPtr call{get_optional_attr(object, "call")})
    SET_VECTOR_ELT(out, 1, py_to_r(call, true));

  Rf_setAttrib(out, R_NamesSymbol, names);
  Rf_setAttrib(out, R_ClassSymbol, Rf_getAttrib(refenv, R_ClassSymbol));
  Rf_setAttrib(out, sym_py_object, refenv);
  return out;
}


// [[Rcpp::export]]
bool py_allow_threads_impl(bool allow = true) {
  PyGILState_STATE gstate = PyGILState_Ensure();
  if (allow) {
    PyGILState_Release(PyGILState_UNLOCKED);
  } else {
    PyGILState_Release(PyGILState_LOCKED);
  }
  return gstate == PyGILState_UNLOCKED;
}
