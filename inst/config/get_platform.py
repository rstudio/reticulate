# Print the platform this Python was built for. Run this file as a script, so
# that its directory, not the working directory, is first on sys.path. The file
# name must not shadow a standard library module, for the same reason.
import sys
import sysconfig

sys.stdout.write(sysconfig.get_platform())
