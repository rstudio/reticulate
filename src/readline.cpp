#include <R.h>
#include <Rinternals.h>
#include <Rversion.h>

#include <cstring>
#include <string>
#define READLINE_BUFFER_SIZE (64 * 1024)
extern "C" int R_ReadConsole(const char*, unsigned char*, int, int);

// [[Rcpp::export]]
SEXP readline(const char* prompt)
{
  // R cannot distinguish an embedded newline at the end of a full buffer
  // from the final terminator. Keep ordinary pastes in a single read.
  char* buffer = R_alloc(READLINE_BUFFER_SIZE, 1);
  std::string input;
  for (;;) {
    if (!R_ReadConsole(prompt, (unsigned char*) buffer, READLINE_BUFFER_SIZE, 1))
      return R_NilValue;

    // Strip only the newline added by R. A bracketed paste can contain more.
    buffer[READLINE_BUFFER_SIZE - 1] = '\0';
    size_t n = strlen(buffer);
    if (n && buffer[n - 1] == '\n') {
      buffer[n - 1] = '\0';
      if (input.empty())
        return Rf_mkString(buffer);
      input.append(buffer, n - 1);
      return Rf_mkString(input.c_str());
    }

    if (n < READLINE_BUFFER_SIZE - 1)
      return R_NilValue;  // Canceled.

#if R_VERSION >= R_Version(4, 5, 0)
    // R 4.5 added support for reading the rest of a long readline input.
    input.append(buffer, n);
#else
    // Earlier versions discard the remainder. Another read would take
    // the user's next command.
    Rf_warning("Console input too long for this version of R, discarding it");
    return Rf_mkString("");
#endif
  }
}
