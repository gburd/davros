/* _DEFAULT_SOURCE for realpath() under strict -std=c99 on Linux/glibc —
 * defined before any system header to take effect. */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#include "agent/cmd_exec.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

/* The tool runs an allow-listed command with no shell. echo, pwd and date
 * answer in this process (run_builtin). The rest run as a program in a
 * sandbox: on POSIX an allow-listed utility from /bin or /usr/bin in a
 * forked child with rlimits; on Windows a fixed tool from the system
 * directory (win_tools) in a job object under a restricted token. */
#if defined(_WIN32)
#include <direct.h>
#include <stdlib.h>
#include <windows.h>
#else
#include <stdlib.h>
#include <errno.h>
#include <limits.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <sys/resource.h>
#include <signal.h>
#include <fcntl.h>
#include <sys/select.h>
#endif
#include "core/compat.h"   /* localtime_r on MSVC */

/* Very small allow-list to prevent destructive commands. Extend as needed. */
static const char *allowlist[] = {"echo", "ls", "cat", "pwd", "uname", "date", "id", NULL};

int exec_policy_allows(const char *cmd_name) {
    if (!cmd_name) return 0;
    for (size_t i = 0; allowlist[i] != NULL; i++) {
        if (strcmp(cmd_name, allowlist[i]) == 0) return 1;
    }
    return 0;
}

/* Appends s to the output, keeping room for the NUL; returns the new length.
 * Output past the buffer is dropped, as a child's is. */
static size_t out_put(char *out, size_t cap, size_t len, const char *s) {
    size_t n = strlen(s);
    if (!out || cap == 0 || len >= cap - 1) return len;
    if (n > cap - 1 - len) n = cap - 1 - len;
    memcpy(out + len, s, n);
    out[len + n] = '\0';
    return len + n;
}

/* Whether every conversion in a date +FORMAT is one of C99 strftime's
 * (no E or O modifier, no flags): the C runtime is not asked about one it
 * may not have, which the Microsoft runtime answers by ending the process. */
static int date_format_ok(const char *fmt) {
    static const char conv[] = "aAbBcCdDeFgGhHIjmMnprRStTuUVwWxXyYzZ%";
    for (const char *p = fmt; *p; p++) {
        if (*p != '%') continue;
        p++;
        if (!*p || !strchr(conv, *p)) return 0;
    }
    return 1;
}

/* The working directory in UTF-8, into buf; 0, or -1. */
static int cwd_utf8(char *buf, size_t cap) {
#if defined(_WIN32)
    wchar_t w[4096];
    DWORD n = GetCurrentDirectoryW(4096, w);
    if (n == 0 || n >= 4096) return -1;
    return WideCharToMultiByte(CP_UTF8, 0, w, -1, buf, (int)cap, NULL, NULL) > 0 ? 0 : -1;
#else
    return getcwd(buf, cap) ? 0 : -1;
#endif
}

/* echo, pwd and date, answered in this process: none needs a program, and
 * a shell's builtins would bring a shell. Returns 1 with *res filled when
 * argv[0] is one of them (the policy has passed), 0 otherwise. */
static int run_builtin(char *const argv[], char *out, size_t cap, ExecResult *res) {
    char buf[4096];
    size_t len = 0;
    res->exit_code = 0;
    if (out && cap) out[0] = '\0';
    if (strcmp(argv[0], "echo") == 0) {
        for (int i = 1; argv[i]; i++) {
            if (i > 1) len = out_put(out, cap, len, " ");
            len = out_put(out, cap, len, argv[i]);
        }
        len = out_put(out, cap, len, "\n");
    } else if (strcmp(argv[0], "pwd") == 0) {
        if (cwd_utf8(buf, sizeof(buf)) != 0) {
            res->exit_code = 1;
            len = out_put(out, cap, len, "pwd: cannot read the working directory\n");
        } else {
            len = out_put(out, cap, len, buf);
            len = out_put(out, cap, len, "\n");
        }
    } else if (strcmp(argv[0], "date") == 0) {
        /* The policy allows no argument or one +FORMAT; POSIX date's
         * default output in the C locale is "%a %b %e %H:%M:%S %Z %Y". */
        const char *fmt = argv[1] ? argv[1] + 1 : "%a %b %e %H:%M:%S %Z %Y";
        time_t now = time(NULL);
        struct tm tm;
        size_t n = 0;
        if (argv[1] && argv[2]) {
            res->exit_code = 1;
            len = out_put(out, cap, len, "date: extra operand\n");
        } else if (!date_format_ok(fmt)) {
            res->exit_code = 1;
            len = out_put(out, cap, len, "date: a conversion C99 strftime does not have\n");
        } else if (localtime_r(&now, &tm) && (n = strftime(buf, sizeof(buf), fmt, &tm)) > 0) {
            len = out_put(out, cap, len, buf);
            len = out_put(out, cap, len, "\n");
        } else if (*fmt) {
            res->exit_code = 1;
            len = out_put(out, cap, len, "date: the format gave no output\n");
        } else {
            len = out_put(out, cap, len, "\n");   /* date + prints an empty line */
        }
    } else {
        return 0;
    }
    res->stdout_len = len;
    return 1;
}

#if !defined(_WIN32)
/* Trusted directories to resolve an allow-listed command name against,
 * instead of the process's own (possibly attacker-influenced) $PATH --
 * closes the "PATH hijacking" known gap: execvp() searches $PATH, so a
 * malicious "ls" placed in a directory earlier in PATH than the real one
 * would otherwise win. Fixed, never sourced from the environment: these
 * are the standard POSIX-utility locations on every Linux distro (whether
 * or not /bin is itself a symlink to /usr/bin) and macOS -- every
 * allow-listed command is always in one of them. (2026-09-19: see
 * docs/ai/mistakes.md for the differential run that flagged this gap.) */
static const char *trusted_bin_dirs[] = { "/bin", "/usr/bin", NULL };

/* Resolves `cmd_name` to an absolute, executable path inside
 * trusted_bin_dirs. Returns 1 and NUL-terminates `out` on success, 0 if no
 * trusted directory has an executable file by that name. */
static int resolve_trusted_path(const char *cmd_name, char *out, size_t out_size) {
    for (int i = 0; trusted_bin_dirs[i]; i++) {
        int n = snprintf(out, out_size, "%s/%s", trusted_bin_dirs[i], cmd_name);
        if (n < 0 || (size_t)n >= out_size) continue;
        if (access(out, X_OK) == 0) return 1;
    }
    return 0;
}

/* True if `arg` is a relative path with no ".." traversal segment anywhere
 * in it -- confines file-reading commands to the current working
 * directory's subtree. Rejects absolute paths (leading '/') and home-dir
 * shortcuts (leading '~'). A ".." must be its own path segment (bounded by
 * '/' or string start/end) to match -- "foo..bar" or "..." are not
 * traversal and are left alone. */
static int path_arg_is_safe(const char *arg) {
    if (!arg || !arg[0]) return 1;
    if (arg[0] == '/' || arg[0] == '~') return 0;
    size_t len = strlen(arg);
    for (size_t i = 0; i < len; i++) {
        if (arg[i] != '.') continue;
        int start_ok = (i == 0) || (arg[i - 1] == '/');
        if (!start_ok) continue;
        if (i + 1 < len && arg[i + 1] == '.') {
            int end_ok = (i + 2 == len) || (arg[i + 2] == '/');
            if (end_ok) return 0; /* found a ".." path segment */
        }
    }
    return 1;
}

/* True if `arg` (an already lexically-safe relative path) does not escape
 * the CWD subtree via a symlink. path_arg_is_safe() only rejects literal
 * ".." segments and absolute/home paths -- a plain relative name that is
 * itself a symlink pointing outside the CWD (e.g. "escape" -> "/etc/passwd")
 * passes that check but still reads arbitrary host files. Resolves both
 * sides with realpath() (which also collapses any symlinks in the CWD
 * itself, so the comparison is canonical-to-canonical) and requires the
 * resolved path to be the CWD itself or a real descendant of it. If `arg`
 * doesn't exist (ENOENT), realpath() fails and this defers to the lexical
 * check alone -- cat/ls on a nonexistent relative path is already handled
 * (and rejected, harmlessly, by the command itself) without a filesystem
 * probe here. (2026-09-18: closes the "symlink escape" known gap flagged
 * in the test plan -- was previously accepted as unfixed.) */
static int path_escapes_cwd_via_symlink(const char *arg) {
    char resolved[PATH_MAX];
    char cwd[PATH_MAX];
    if (!realpath(arg, resolved)) return 0;      /* doesn't exist -- not this check's problem */
    if (!getcwd(cwd, sizeof(cwd))) return 0;      /* can't determine CWD -- don't false-block */
    size_t cwd_len = strlen(cwd);
    if (strncmp(resolved, cwd, cwd_len) != 0) return 1;         /* escaped */
    if (resolved[cwd_len] != '\0' && resolved[cwd_len] != '/') return 1; /* e.g. cwd="/a/b", resolved="/a/bc" */
    return 0;
}

/* A cat or ls path argument that stays inside the working directory. */
static int path_arg_allowed(const char *arg) {
    return path_arg_is_safe(arg) && !path_escapes_cwd_via_symlink(arg);
}
#endif /* !_WIN32 */

#if defined(_WIN32)
/* Whether one path segment (its length n) is a DOS device name: CON, PRN,
 * AUX, NUL, COM0-9, LPT0-9 (also with the superscript digits), CONIN$ or
 * CONOUT$, in any case, alone or before an extension, trailing dots or
 * spaces ("nul.txt", "CON " and "com1.log" all open the device). */
static int win_device_segment(const char *seg, size_t n) {
    static const char *const names[] = { "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", NULL };
    size_t base = 0;
    while (base < n && seg[base] != '.' && seg[base] != ' ') base++;
    for (int i = 0; names[i]; i++)
        if (strlen(names[i]) == base && _strnicmp(seg, names[i], base) == 0) return 1;
    if (base >= 4 && (_strnicmp(seg, "COM", 3) == 0 || _strnicmp(seg, "LPT", 3) == 0)) {
        const unsigned char *d = (const unsigned char *)seg + 3;
        if (base == 4 && d[0] >= '0' && d[0] <= '9') return 1;
        /* U+00B9, U+00B2, U+00B3 in UTF-8: C2 B9, C2 B2, C2 B3. */
        if (base == 5 && d[0] == 0xC2 && (d[1] == 0xB9 || d[1] == 0xB2 || d[1] == 0xB3)) return 1;
    }
    return 0;
}

/* The lexical half of the Windows path rule: a relative path inside the
 * working directory. Refuses a drive ("C:", "C:x"), a root or UNC path
 * (a leading '/' or '\', "\\?\" and "\\.\" included), '~', a ':' anywhere
 * (a drive or an alternate data stream, "file:stream"), the characters no
 * Windows name may hold (* ? < > | and the double quote), a ".." segment
 * between either separator, a segment ending in a space, and a device name
 * in any segment. */
static int win_path_lexically_safe(const char *arg) {
    if (!arg[0]) return 1;
    if (arg[0] == '/' || arg[0] == '\\' || arg[0] == '~' || strpbrk(arg, ":*?<>|\"")) return 0;
    const char *seg = arg;
    for (const char *p = arg;; p++) {
        if (*p == '/' || *p == '\\' || *p == '\0') {
            size_t n = (size_t)(p - seg);
            if (n == 2 && seg[0] == '.' && seg[1] == '.') return 0;
            if (n > 0 && seg[n - 1] == ' ') return 0;   /* Win32 drops it: ".. " is ".." */
            if (n > 0 && win_device_segment(seg, n)) return 0;
            if (*p == '\0') break;
            seg = p + 1;
        }
    }
    return 1;
}

/* The final path of an open handle (symlinks and junctions resolved), or
 * 0 when it cannot be had. */
static int win_final_path(HANDLE h, wchar_t *out, DWORD cap) {
    DWORD n = GetFinalPathNameByHandleW(h, out, cap, FILE_NAME_NORMALIZED);
    return n > 0 && n < cap;
}

/* Whether arg, opened, resolves outside the working directory (a symlink
 * or junction pointing out). A path that does not exist is the command's
 * error, not an escape, as on POSIX. */
static int win_path_escapes(const char *arg) {
    wchar_t warg[4096], cwd[4096], target[4096];
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, arg, -1, warg, 4096) <= 0) return 1;
    HANDLE hc = CreateFileW(L".", 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                            OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    if (hc == INVALID_HANDLE_VALUE) return 1;
    int ok = win_final_path(hc, cwd, 4096);
    CloseHandle(hc);
    if (!ok) return 1;
    HANDLE ht = CreateFileW(warg, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                            OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    if (ht == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        return !(e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND);
    }
    ok = win_final_path(ht, target, 4096);
    CloseHandle(ht);
    if (!ok) return 1;
    size_t n = wcslen(cwd);
    if (_wcsnicmp(target, cwd, n) != 0) return 1;
    return target[n] != L'\0' && target[n] != L'\\';
}

/* A cat or ls path argument that stays inside the working directory. */
static int path_arg_allowed(const char *arg) {
    return win_path_lexically_safe(arg) && !win_path_escapes(arg);
}
#endif

int exec_policy_allows_args(char *const argv[]) {
    if (!argv || !argv[0]) return 0;
    if (!exec_policy_allows(argv[0])) return 0;

    if (strcmp(argv[0], "cat") == 0 || strcmp(argv[0], "ls") == 0) {
        for (int i = 1; argv[i]; i++) {
            /* Flags (leading '-') aren't paths; everything else is treated
             * as a path candidate and must stay within the CWD subtree. */
            if (argv[i][0] == '-') continue;
            if (!path_arg_allowed(argv[i])) return 0;
        }
    } else if (strcmp(argv[0], "date") == 0) {
        /* `date` with no args, or a `+FORMAT` string, is read-only. Every
         * other form (notably -s/--set, which changes the system clock)
         * is rejected outright -- this allow-listed "diagnostic" command
         * has no business mutating host state. */
        for (int i = 1; argv[i]; i++) {
            if (argv[i][0] != '+') return 0;
        }
    }
    return 1;
}

#if !defined(_WIN32)

ExecResult execute_command(char *const argv[], int timeout_sec, char *out_buf, size_t out_buf_size) {
    ExecResult res = { .exit_code = -1, .timed_out = 0, .stdout_len = 0 };
    if (!argv || !argv[0]) return res;
    if (!exec_policy_allows_args(argv)) {
        res.exit_code = 127; /* policy denied */
        return res;
    }
    if (run_builtin(argv, out_buf, out_buf_size, &res)) return res;

    /* Resolved before fork: the child of a multithreaded process may only
     * call async-signal-safe functions (snprintf/access are not). */
    char resolved[PATH_MAX];
    int have_path = resolve_trusted_path(argv[0], resolved, sizeof(resolved));

    int pipefd[2];
    if (pipe(pipefd) != 0) {
        return res;
    }

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]); close(pipefd[1]);
        return res;
    }

    if (pid == 0) {
        /* child */
        dup2(pipefd[1], STDOUT_FILENO);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[0]); close(pipefd[1]);

        /* Defense-in-depth resource caps, independent of the parent's own
         * timeout/SIGKILL loop below (which is cooperative and could be
         * delayed by scheduler pressure): a hard CPU-time kill via SIGXCPU,
         * and a bounded address space. The allow-listed commands (echo, ls,
         * cat, pwd, uname, date, id) never legitimately need more than
         * this. Best-effort -- if setrlimit itself fails, still proceed to
         * exec rather than silently hang the agent turn.
         *
         * RLIMIT_CPU is reliably enforced on both Linux and macOS (verified
         * via tests/test_cmd_exec_rlimits.c on both, including a real
         * macOS CI runner). RLIMIT_AS is NOT: on macOS/Darwin, the XNU
         * kernel does not enforce RLIMIT_AS the way Linux does -- a child's
         * address space can grow past this cap with no effect (confirmed
         * 2026-09-21 via the same test failing specifically, and only, on
         * a real macOS runner; see docs/ai/mistakes.md). Still set here
         * (harmless, and does bound things on Linux/most other POSIX
         * targets), but on macOS deployments the parent's timeout/SIGKILL
         * loop is the ONLY real backstop against a memory-hungry child --
         * a genuine, currently-unmitigated platform gap, not fixed here
         * (a real per-platform memory watchdog, e.g. polling task_info()
         * on Darwin, is a real architectural addition, not a small one). */
        struct rlimit cpu_limit;
        cpu_limit.rlim_cur = (rlim_t)(timeout_sec > 0 ? timeout_sec + 2 : 30);
        cpu_limit.rlim_max = cpu_limit.rlim_cur;
        setrlimit(RLIMIT_CPU, &cpu_limit);

        struct rlimit as_limit;
        as_limit.rlim_cur = (rlim_t)256 * 1024 * 1024; /* 256 MiB */
        as_limit.rlim_max = as_limit.rlim_cur;
        setrlimit(RLIMIT_AS, &as_limit);

        if (have_path) execv(resolved, argv);
        /* Not found in a trusted directory, or exec itself failed --
         * never fall back to execvp()'s $PATH search here. */
        _exit(127);
    }

    /* parent */
    close(pipefd[1]);

    /* Set non-blocking read */
    int flags = fcntl(pipefd[0], F_GETFL, 0);
    fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    size_t total_read = 0;
    int status = 0;
    time_t start = time(NULL);

    while (1) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(pipefd[0], &rfds);
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 100000; /* 100ms polling */
        int rv = select(pipefd[0] + 1, &rfds, NULL, NULL, &tv);
        if (rv > 0 && FD_ISSET(pipefd[0], &rfds)) {
            ssize_t r = read(pipefd[0], (out_buf ? out_buf + total_read : NULL), (out_buf_size > total_read ? out_buf_size - total_read - 1 : 0));
            if (r > 0) {
                total_read += (size_t)r;
                if (total_read >= out_buf_size - 1) break;
                continue;
            } else if (r == 0) {
                /* EOF: the pipe's write end closed (dup'd stdout+stderr),
                 * which happens at/around child exit but is not itself
                 * proof the child has been reaped yet -- do a blocking
                 * waitpid here rather than leaving `status` at its default
                 * 0 (which WIFEXITED/WEXITSTATUS decode as "exited
                 * normally with code 0", silently misreporting any real
                 * nonzero exit code as success; found via the TS-3.1
                 * adversarial corpus, 2026-09-18 -- see mistakes.md). */
                waitpid(pid, &status, 0);
                break;
            }
        }
        pid_t wp = waitpid(pid, &status, WNOHANG);
        if (wp == pid) break;
        if (timeout_sec > 0 && (time(NULL) - start) >= timeout_sec) {
            /* timeout */
            kill(pid, SIGKILL);
            waitpid(pid, &status, 0);
            res.timed_out = 1;
            break;
        }
    }

    close(pipefd[0]);
    if (out_buf && out_buf_size > 0) out_buf[total_read < out_buf_size ? total_read : out_buf_size - 1] = '\0';
    res.stdout_len = total_read;
    if (!res.timed_out) {
        if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
    }
    return res;
}
#endif /* !_WIN32 */

#if defined(_WIN32)
/* The Windows twins of the POSIX names that run a program: the tool from
 * the system directory, and whether its path arguments pass on. */
typedef struct {
    const char    *name;
    const wchar_t *tool;
    const wchar_t *fixed;   /* arguments before the paths */
    int            paths;   /* ls and cat: the path arguments pass on, flags are dropped */
} WinTool;

static const WinTool win_tools[] = {
    { "ls",    L"tree.com",     L" /F /A", 1 },
    { "cat",   L"more.com",     L"",       1 },
    { "id",    L"whoami.exe",   L"",       0 },
    { "uname", L"hostname.exe", L"",       0 },
    { NULL, NULL, NULL, 0 },
};

/* Appends one argument to a command line, quoted as the Microsoft C
 * runtime parses it back (backslashes doubled before a quote). The policy
 * has refused anything with a path meaning; the quoting keeps a space or
 * a quote in a name one argument. Returns 0, or -1 when cap is short. */
static int win_quote_arg(wchar_t *line, size_t cap, const char *arg) {
    wchar_t w[1024];
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, arg, -1, w, 1024) <= 0) return -1;
    size_t n = wcslen(line);
    if (n + 4 >= cap) return -1;
    line[n++] = L' ';
    line[n++] = L'"';
    for (const wchar_t *p = w;; p++) {
        size_t bs = 0;
        while (*p == L'\\') { bs++; p++; }
        size_t times = (*p == L'"' || *p == L'\0') ? 2 * bs + (*p == L'"') : bs;
        if (n + times + 3 >= cap) return -1;
        for (size_t k = 0; k < times; k++) line[n++] = L'\\';
        if (*p == L'\0') break;
        line[n++] = *p;
    }
    line[n++] = L'"';
    line[n] = L'\0';
    return 0;
}

/* The job a sandboxed command runs in: killed with its job handle (also
 * on timeout), one process (no grandchildren), the CPU time and the
 * memory the POSIX child's RLIMIT_CPU and RLIMIT_AS allow, no unhandled
 * exception dialog. NULL on failure. */
static HANDLE win_sandbox_job(int timeout_sec) {
    HANDLE job = CreateJobObjectW(NULL, NULL);
    if (!job) return NULL;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li;
    memset(&li, 0, sizeof(li));
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE |
                                          JOB_OBJECT_LIMIT_ACTIVE_PROCESS |
                                          JOB_OBJECT_LIMIT_PROCESS_TIME |
                                          JOB_OBJECT_LIMIT_PROCESS_MEMORY |
                                          JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;
    li.BasicLimitInformation.ActiveProcessLimit = 1;
    /* 100 ns units, user time, as RLIMIT_CPU: timeout + 2 s, or 30 s. */
    li.BasicLimitInformation.PerProcessUserTimeLimit.QuadPart =
        (LONGLONG)(timeout_sec > 0 ? timeout_sec + 2 : 30) * 10000000LL;
    li.ProcessMemoryLimit = (SIZE_T)256 * 1024 * 1024;   /* committed memory, as RLIMIT_AS */
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof(li))) {
        CloseHandle(job);
        return NULL;
    }
    return job;
}

/* This process's token with every privilege but SeChangeNotify removed
 * (CreateRestrictedToken DISABLE_MAX_PRIVILEGE), for the child: it reads
 * what the user can, and cannot use a privilege the server holds. */
static HANDLE win_sandbox_token(void) {
    HANDLE mine = NULL, restricted = NULL;
    if (!OpenProcessToken(GetCurrentProcess(),
                          TOKEN_DUPLICATE | TOKEN_ASSIGN_PRIMARY | TOKEN_QUERY, &mine))
        return NULL;
    if (!CreateRestrictedToken(mine, DISABLE_MAX_PRIVILEGE, 0, NULL, 0, NULL, 0, NULL, &restricted))
        restricted = NULL;
    CloseHandle(mine);
    return restricted;
}

/* Starts `cmd` (program and line) suspended under `token` with stdout and
 * stderr on `out_w`, the only handle it inherits, and no console window;
 * puts it in `job`, then lets it run. Returns its process handle, or NULL. */
static HANDLE win_sandbox_start(const wchar_t *program, wchar_t *line, HANDLE token, HANDLE job,
                                HANDLE out_w) {
    SIZE_T attr_size = 0;
    (void)InitializeProcThreadAttributeList(NULL, 1, 0, &attr_size);
    LPPROC_THREAD_ATTRIBUTE_LIST attrs = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attr_size);
    if (!attrs) return NULL;
    HANDLE proc = NULL;
    if (InitializeProcThreadAttributeList(attrs, 1, 0, &attr_size)) {
        HANDLE inherit[1] = { out_w };
        STARTUPINFOEXW si;
        PROCESS_INFORMATION pi;
        memset(&si, 0, sizeof(si));
        memset(&pi, 0, sizeof(pi));
        si.StartupInfo.cb = sizeof(si);
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput = NULL;   /* more.com reads its file argument, not stdin */
        si.StartupInfo.hStdOutput = out_w;
        si.StartupInfo.hStdError = out_w;
        si.lpAttributeList = attrs;
        const DWORD flags = CREATE_SUSPENDED | CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT;
        if (UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit,
                                      sizeof(inherit), NULL, NULL) &&
            CreateProcessAsUserW(token, program, line, NULL, NULL, TRUE, flags, NULL, NULL,
                                 &si.StartupInfo, &pi)) {
            if (AssignProcessToJobObject(job, pi.hProcess) && ResumeThread(pi.hThread) != (DWORD)-1)
                proc = pi.hProcess;
            else {
                TerminateProcess(pi.hProcess, 127);
                CloseHandle(pi.hProcess);
            }
            CloseHandle(pi.hThread);
        }
        DeleteProcThreadAttributeList(attrs);
    }
    free(attrs);
    return proc;
}

/* Reads the child's output until EOF or the time limit (0 or less: none),
 * keeping what fits in out (the rest is read and dropped, so the child
 * never blocks on a full pipe and its exit code stands); kills the job at
 * the limit. Fills res. */
static void win_sandbox_collect(HANDLE proc, HANDLE job, HANDLE out_r, int timeout_sec,
                                char *out, size_t cap, ExecResult *res) {
    const ULONGLONG start = GetTickCount64();
    size_t total = 0;
    char drop[4096];
    for (;;) {
        DWORD avail = 0, got = 0;
        /* A broken pipe is EOF: the child is gone. */
        if (!PeekNamedPipe(out_r, NULL, 0, NULL, &avail, NULL)) break;
        if (avail > 0) {
            const size_t room = out && cap > 1 && total < cap - 1 ? cap - 1 - total : 0;
            char *dst = room ? out + total : drop;
            DWORD want = (DWORD)(room ? room : sizeof(drop));
            if (want > avail) want = avail;
            if (!ReadFile(out_r, dst, want, &got, NULL)) break;
            if (room) total += got;
            continue;
        }
        if (timeout_sec > 0 && GetTickCount64() - start >= (ULONGLONG)timeout_sec * 1000) {
            TerminateJobObject(job, 137);
            res->timed_out = 1;
            break;
        }
        (void)WaitForSingleObject(proc, 20);
    }
    (void)WaitForSingleObject(proc, 5000);
    if (out && cap) out[total < cap ? total : cap - 1] = '\0';
    res->stdout_len = total;
    DWORD code = 0;
    if (!res->timed_out && GetExitCodeProcess(proc, &code) && code != STILL_ACTIVE)
        res->exit_code = (int)code;
}

ExecResult cmd_exec_sandbox_run(const wchar_t *program, const wchar_t *args, int timeout_sec,
                                char *out_buf, size_t out_buf_size) {
    ExecResult res = { .exit_code = -1, .timed_out = 0, .stdout_len = 0 };
    if (out_buf && out_buf_size) out_buf[0] = '\0';
    wchar_t line[8192];
    if (_snwprintf(line, 8192, L"\"%ls\"%ls", program, args) < 0) return res;
    SECURITY_ATTRIBUTES sa = { sizeof(sa), NULL, TRUE };
    HANDLE out_r = NULL, out_w = NULL;
    if (!CreatePipe(&out_r, &out_w, &sa, 0)) return res;
    (void)SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
    HANDLE job = win_sandbox_job(timeout_sec);
    HANDLE token = win_sandbox_token();
    HANDLE proc = job && token ? win_sandbox_start(program, line, token, job, out_w) : NULL;
    CloseHandle(out_w);   /* the child holds the write end now: EOF when it ends */
    if (proc) {
        win_sandbox_collect(proc, job, out_r, timeout_sec, out_buf, out_buf_size, &res);
        CloseHandle(proc);
    }
    CloseHandle(out_r);
    if (token) CloseHandle(token);
    if (job) CloseHandle(job);   /* KILL_ON_JOB_CLOSE ends anything left */
    return res;
}

ExecResult execute_command(char *const argv[], int timeout_sec, char *out_buf,
                           size_t out_buf_size) {
    ExecResult res = { .exit_code = -1, .timed_out = 0, .stdout_len = 0 };
    if (!argv || !argv[0]) return res;
    if (!exec_policy_allows_args(argv)) {
        res.exit_code = 127; /* policy denied */
        return res;
    }
    if (run_builtin(argv, out_buf, out_buf_size, &res)) return res;
    const WinTool *t = win_tools;
    while (t->name && strcmp(t->name, argv[0]) != 0) t++;
    /* GetSystemDirectoryW, not %SystemRoot%: the environment can name any
     * directory. */
    wchar_t program[MAX_PATH], args[4096];
    UINT n = GetSystemDirectoryW(program, MAX_PATH);
    if (!t->name || n == 0 || n + wcslen(t->tool) + 2 > MAX_PATH) return res;
    wcscat(program, L"\\");
    wcscat(program, t->tool);
    wcscpy(args, t->fixed);
    for (int i = 1; t->paths && argv[i]; i++) {
        if (argv[i][0] == '-') continue;   /* POSIX flags have no twin */
        if (win_quote_arg(args, 4096, argv[i]) != 0) {
            res.exit_code = 127;
            return res;
        }
    }
    return cmd_exec_sandbox_run(program, args, timeout_sec, out_buf, out_buf_size);
}
#endif /* _WIN32 */
