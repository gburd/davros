#ifndef DAVROS_CORE_COMPAT_H
#define DAVROS_CORE_COMPAT_H

/*
 * core/compat: the POSIX and GNU C-library names davros uses that the
 * Microsoft C runtime spells differently or lacks, for the few that libxtc
 * has no API for (libxtc's own MSVC shims in src/inc/compat cover pthread,
 * unistd, sched and sys/time; they are on the MSVC include path).
 *
 * Elsewhere this header includes <strings.h> and declares nothing, so a
 * POSIX build sees the system's own functions. Include it after the system
 * headers a file needs.
 */

#if defined(_MSC_VER)
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define strcasecmp  _stricmp
#define strncasecmp _strnicmp
#define strtok_r    strtok_s

#ifndef STDIN_FILENO
#define STDIN_FILENO  0
#define STDOUT_FILENO 1
#define STDERR_FILENO 2
#endif

/* setenv/unsetenv over _putenv_s; unsetenv's empty value removes the
 * variable, which is what _putenv_s does with "". */
static __inline int tn__setenv(const char *name, const char *value, int overwrite) {
    if (!overwrite && getenv(name)) return 0;
    return _putenv_s(name, value) == 0 ? 0 : -1;
}
#define setenv(n, v, o) tn__setenv((n), (v), (o))
#define unsetenv(n)     tn__setenv((n), "", 1)

/* mkdtemp: fill the trailing XXXXXX and create the directory, as POSIX. */
#include <direct.h>
#include <io.h>
static __inline char *tn__mkdtemp(char *tmpl) {
    if (_mktemp_s(tmpl, strlen(tmpl) + 1) != 0) return NULL;
    return _mkdir(tmpl) == 0 ? tmpl : NULL;
}
#define mkdtemp(t) tn__mkdtemp(t)

/* The reentrant time conversions: same names as POSIX, arguments swapped
 * in the CRT's *_s forms. */
#define gmtime_r(t, tm)    (gmtime_s((tm), (t)) == 0 ? (tm) : NULL)
#define localtime_r(t, tm) (localtime_s((tm), (t)) == 0 ? (tm) : NULL)
#else
#include <strings.h>
#endif

/* strcasestr is a GNU/BSD extension: glibc and the BSDs have it (glibc
 * needs _GNU_SOURCE), the Microsoft CRT does not. */
#if defined(_MSC_VER)
static __inline char *tn__strcasestr(const char *hay, const char *needle) {
    size_t n = strlen(needle);
    for (; *hay; hay++)
        if (_strnicmp(hay, needle, n) == 0) return (char *)hay;
    return n == 0 ? (char *)hay : NULL;
}
#define strcasestr tn__strcasestr
#endif

#endif /* DAVROS_CORE_COMPAT_H */
