#ifndef AGENT_CMD_EXEC_H
#define AGENT_CMD_EXEC_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int exit_code;
    int timed_out; /* 0/1 */
    size_t stdout_len;
} ExecResult;

/* Quick allow-list check for a command name (argv[0]) only -- does NOT
 * validate arguments. Kept for backward compatibility with existing callers/
 * tests; execute_command() itself always additionally calls
 * exec_policy_allows_args() below, which is the real gate. */
int exec_policy_allows(const char *cmd_name);

/*
 * Full policy check: command name AND its arguments. The name-only allow-
 * list (exec_policy_allows) is not enough on its own -- `cat`/`ls` can read
 * *any* file the process has permission to read (.env files, SSH keys,
 * /etc/shadow, anything else on the host), and a deployment with
 * DAVROS_AGENT_AUTO_APPROVE=1 set gets zero human review of that
 * before it runs. This additionally confines `cat`/`ls` path arguments to
 * relative paths with no ".." traversal (i.e. the current working
 * directory's subtree only, no absolute paths, no escaping upward) and
 * restricts `date` to its read-only forms (no args, or a `+FORMAT` string
 * only -- blocks `-s`/`--set` and other state-mutating flags).
 * Returns 1 if the whole command (name + every argument) is allowed.
 */
int exec_policy_allows_args(char *const argv[]);

/* Execute argv[] with a timeout (seconds). stdout (and stderr) are captured into out_buf.
 * Returns an ExecResult describing the run.
 *
 * echo, pwd and date answer inside davros on every platform, with no child
 * process: echo joins its arguments with spaces (it takes no options), pwd
 * prints the working directory the commands run in, and date prints the
 * local time as POSIX date does in the C locale, or by its +FORMAT, whose
 * conversions must be C99 strftime's. The others run as a program in a
 * sandbox: on POSIX from /bin or /usr/bin; on Windows the same names run
 * fixed tools from the system directory, with ls's and cat's path
 * arguments (their POSIX flags are dropped): ls runs tree.com /F /A (a
 * recursive listing), cat runs more.com, id runs whoami.exe and uname runs
 * hostname.exe. */
ExecResult execute_command(char *const argv[], int timeout_sec, char *out_buf, size_t out_buf_size);

#if defined(_WIN32)
/* The Windows sandbox execute_command runs a program in, for it and its
 * tests: `program` (an absolute path) with the command line `args` after
 * it (each argument already quoted, with a leading space), under a
 * restricted token in a job object, stdout and stderr on one pipe. */
ExecResult cmd_exec_sandbox_run(const wchar_t *program, const wchar_t *args, int timeout_sec,
                                char *out_buf, size_t out_buf_size);
#endif

#ifdef __cplusplus
}
#endif

#endif /* AGENT_CMD_EXEC_H */
