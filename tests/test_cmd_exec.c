#include "test_harness.h"
#include "agent/cmd_exec.h"
#include <string.h>
#if defined(_WIN32)
#include <direct.h>   /* getcwd */
#include <windows.h>
#else
#include <unistd.h>
#endif

static void test_policy_allows_basic(void) {
    TEST_ASSERT(exec_policy_allows("ls"), "ls is allowed");
}

static void test_policy_blocks_rm(void) {
    TEST_ASSERT(!exec_policy_allows("rm"), "rm is blocked");
}

static void test_exec_echo(void) {
    char *argv[] = {"echo", "hello", NULL};
    char out[256] = {0};
    ExecResult r = execute_command(argv, 2, out, sizeof(out));
    TEST_ASSERT(r.exit_code == 0, "echo exited 0");
    TEST_ASSERT(strstr(out, "hello") != NULL, "echo output seen");
}

/* echo, pwd and date answer the same on every platform (in davros). */
static void test_builtins(void) {
    char *echo[] = {"echo", "a  b", "c", NULL};
    char *pwd[] = {"pwd", NULL};
    char *date_y[] = {"date", "+%Y", NULL};
    char *date_bad[] = {"date", "+%Q", NULL};
    char out[256];
    ExecResult r = execute_command(echo, 2, out, sizeof(out));
    TEST_ASSERT(r.exit_code == 0 && strcmp(out, "a  b c\n") == 0, "echo joins its arguments");
    r = execute_command(pwd, 2, out, sizeof(out));
    char cwd[4096];
    TEST_ASSERT(r.exit_code == 0 && strlen(out) > 1 && out[strlen(out) - 1] == '\n',
                "pwd prints a line");
    out[strlen(out) - 1] = '\0';
    TEST_ASSERT(getcwd(cwd, sizeof(cwd)) && strcmp(out, cwd) == 0,
                "pwd prints the working directory");
    r = execute_command(date_y, 2, out, sizeof(out));
    TEST_ASSERT(r.exit_code == 0 && strlen(out) == 5 && out[0] == '2', "date +%Y prints the year");
    r = execute_command(date_bad, 2, out, sizeof(out));
    TEST_ASSERT(r.exit_code == 1, "date with a conversion C99 lacks fails, without a crash");
    char tiny[4];
    r = execute_command(echo, 2, tiny, sizeof(tiny));
    TEST_ASSERT(r.stdout_len == 3 && strcmp(tiny, "a  ") == 0, "echo's output is capped");
}

static void test_blocked_command(void) {
    char *argv[] = {"rm", "-rf", "/tmp/nonexistent", NULL};
    char out[256] = {0};
    ExecResult r = execute_command(argv, 1, out, sizeof(out));
    TEST_ASSERT(r.exit_code == 127, "blocked command returns 127 (policy)");
}

/* ── Hardening: argument-level policy (exec_policy_allows_args) ─────────── */

#if !defined(_WIN32)
static void test_args_policy_allows_relative_cat_ls(void) {
    char *cat_argv[] = {"cat", "README.md", NULL};
    char *ls_argv[]  = {"ls", "-la", "src", NULL};
    TEST_ASSERT(exec_policy_allows_args(cat_argv), "cat on a relative path is allowed");
    TEST_ASSERT(exec_policy_allows_args(ls_argv),  "ls -la on a relative path is allowed");
}

static void test_args_policy_blocks_absolute_path(void) {
    char *cat_etc[]  = {"cat", "/etc/shadow", NULL};
    char *ls_home[]  = {"ls", "/root", NULL};
    char *cat_tilde[] = {"cat", "~/.ssh/id_rsa", NULL};
    TEST_ASSERT(!exec_policy_allows_args(cat_etc),   "cat on an absolute path is blocked");
    TEST_ASSERT(!exec_policy_allows_args(ls_home),   "ls on an absolute path is blocked");
    TEST_ASSERT(!exec_policy_allows_args(cat_tilde), "cat on a ~-relative path is blocked");
}

static void test_args_policy_blocks_dotdot_traversal(void) {
    char *up_one[]   = {"cat", "../secrets.env", NULL};
    char *nested[]   = {"cat", "a/b/../../secrets.env", NULL};
    char *bare[]     = {"ls", "..", NULL};
    TEST_ASSERT(!exec_policy_allows_args(up_one), "cat ../x traversal is blocked");
    TEST_ASSERT(!exec_policy_allows_args(nested), "cat a/b/../../x traversal is blocked");
    TEST_ASSERT(!exec_policy_allows_args(bare),   "ls .. traversal is blocked");
}

static void test_args_policy_allows_dots_that_are_not_traversal(void) {
    /* "..." and "foo..bar" contain the substring ".." but are not a ".."
     * path segment (not bounded by '/' or start/end) -- must not be
     * confused with real traversal. */
    char *ellipsis[] = {"cat", "...", NULL};
    char *dotdotword[] = {"cat", "foo..bar.txt", NULL};
    char *hidden[]     = {"ls", ".hidden", NULL};
    TEST_ASSERT(exec_policy_allows_args(ellipsis),   "'...' is not traversal");
    TEST_ASSERT(exec_policy_allows_args(dotdotword), "'foo..bar.txt' is not traversal");
    TEST_ASSERT(exec_policy_allows_args(hidden),     "'.hidden' (single dot) is not traversal");
}

static void test_args_policy_date_readonly_only(void) {
    char *plain[]   = {"date", NULL};
    char *fmt[]     = {"date", "+%Y-%m-%d", NULL};
    char *set_short[] = {"date", "-s", "12:00", NULL};
    char *set_long[]  = {"date", "--set=12:00", NULL};
    TEST_ASSERT(exec_policy_allows_args(plain), "bare 'date' is allowed");
    TEST_ASSERT(exec_policy_allows_args(fmt),   "'date +FORMAT' is allowed");
    TEST_ASSERT(!exec_policy_allows_args(set_short), "'date -s' (clock-setting) is blocked");
    TEST_ASSERT(!exec_policy_allows_args(set_long),  "'date --set=' (clock-setting) is blocked");
}

static void test_args_policy_other_commands_unrestricted_by_path_rule(void) {
    /* echo/pwd/uname/id don't take meaningful path arguments -- the
     * path-confinement rule is specific to cat/ls and must not accidentally
     * block unrelated allow-listed commands. */
    char *echo_argv[] = {"echo", "/etc/shadow", NULL}; /* just text to echo, not a file read */
    TEST_ASSERT(exec_policy_allows_args(echo_argv), "echo is not subject to the path-confinement rule");
}

static void test_exec_blocks_path_traversal_end_to_end(void) {
    /* Confirms execute_command() itself (not just the policy function in
     * isolation) enforces the new argument-level check. */
    char *argv[] = {"cat", "/etc/hostname", NULL};
    char out[256] = {0};
    ExecResult r = execute_command(argv, 1, out, sizeof(out));
    TEST_ASSERT(r.exit_code == 127, "execute_command rejects cat on an absolute path");
}
#endif

#if defined(_WIN32)
/* Windows path arguments: refused before anything runs (exit 127). */
static void test_windows_paths_refused(void) {
    static char *const bad[] = {
        "C:\\Windows\\win.ini", "C:win.ini", "\\Windows", "/Windows", "\\\\server\\share",
        "\\\\?\\C:\\x", "\\\\.\\PhysicalDrive0", "..\\x", "a\\..\\..\\x", "a/../../x",
        "..", ".. ", "README.md:stream", "README.md::$DATA", "NUL", "con", "aux.txt", "COM1",
        "lpt9.log", "x\\CONOUT$", "nul ", "a*", "~\\x", NULL,
    };
    for (int i = 0; bad[i]; i++) {
        char *argv[] = {"cat", bad[i], NULL};
        char out[64] = "", msg[128];
        ExecResult r = execute_command(argv, 2, out, sizeof(out));
        snprintf(msg, sizeof(msg), "cat '%s' is refused (127), no output", bad[i]);
        TEST_ASSERT(!exec_policy_allows_args(argv) && r.exit_code == 127 && out[0] == '\0', msg);
    }
    char *ok[] = {"cat", "README.md", NULL};
    char *ok2[] = {"ls", "-la", "tests\\windows", NULL};
    char *word[] = {"cat", "connect.txt", NULL};
    TEST_ASSERT(exec_policy_allows_args(ok), "cat README.md is allowed");
    TEST_ASSERT(exec_policy_allows_args(ok2), "ls -la of a relative directory is allowed");
    TEST_ASSERT(exec_policy_allows_args(word), "a name that starts with a device name is not one");
}

/* The four that run a program: each name runs its system tool. */
static void test_windows_tools(void) {
    char out[8192];
    char *cat[] = {"cat", "README.md", NULL};
    ExecResult r = execute_command(cat, 5, out, sizeof(out));
    TEST_ASSERT(r.exit_code == 0 && strncmp(out, "# davros", 8) == 0, "cat README.md prints it");
    char *ls[] = {"ls", "-l", "include", NULL};
    r = execute_command(ls, 5, out, sizeof(out));
    TEST_ASSERT(r.exit_code == 0 && strstr(out, "cmd_exec.h"), "ls include lists its files");
    char *id[] = {"id", NULL};
    r = execute_command(id, 5, out, sizeof(out));
    TEST_ASSERT(r.exit_code == 0 && strchr(out, '\\'), "id prints domain\\user (whoami)");
    char *un[] = {"uname", NULL};
    r = execute_command(un, 5, out, sizeof(out));
    TEST_ASSERT(r.exit_code == 0 && r.stdout_len > 1, "uname prints the host name");
    char *missing[] = {"cat", "no-such-file.txt", NULL};
    r = execute_command(missing, 5, out, sizeof(out));
    TEST_ASSERT(r.exit_code != 0 && !r.timed_out, "cat of a missing file fails");
    char small[16];
    r = execute_command(cat, 5, small, sizeof(small));
    TEST_ASSERT(r.stdout_len == 15 && small[15] == '\0' && r.exit_code == 0,
                "output past the cap is dropped, the command's exit code kept");
}

/* %SystemRoot% names no tool: with it pointing at a directory whose
 * System32\more.com is a copy of whoami.exe, cat still prints the file. */
static void test_windows_systemroot_ignored(void) {
    char sys[MAX_PATH], from[MAX_PATH + 16], old[1024] = "";
    const char *fake = "test_cmd_exec_fake_root";
    (void)_mkdir(fake);
    (void)_mkdir("test_cmd_exec_fake_root\\System32");
    GetSystemDirectoryA(sys, MAX_PATH);
    snprintf(from, sizeof(from), "%s\\whoami.exe", sys);
    if (!CopyFileA(from, "test_cmd_exec_fake_root\\System32\\more.com", FALSE)) {
        printf("  SKIP: cannot copy whoami.exe for the SystemRoot check\n");
        return;
    }
    DWORD had = GetEnvironmentVariableA("SystemRoot", old, sizeof(old));
    char full[MAX_PATH];
    _fullpath(full, fake, MAX_PATH);
    SetEnvironmentVariableA("SystemRoot", full);
    char *cat[] = {"cat", "README.md", NULL};
    char out[256];
    ExecResult r = execute_command(cat, 5, out, sizeof(out));
    SetEnvironmentVariableA("SystemRoot", had ? old : NULL);
    TEST_ASSERT(r.exit_code == 0 && strncmp(out, "# davros", 8) == 0,
                "cat runs the system's more.com, not one %SystemRoot% names");
    DeleteFileA("test_cmd_exec_fake_root\\System32\\more.com");
    RemoveDirectoryA("test_cmd_exec_fake_root\\System32");
    RemoveDirectoryA(fake);
}

/* A junction inside the working directory that points out of it: the name
 * passes the lexical rule, its final path does not. */
static void test_windows_junction_escape(void) {
    char sys[MAX_PATH], cmd[MAX_PATH + 64];
    GetWindowsDirectoryA(sys, MAX_PATH);
    (void)RemoveDirectoryA("test_cmd_exec_junction");
    snprintf(cmd, sizeof(cmd), "mklink /J test_cmd_exec_junction \"%s\" > NUL", sys);
    if (system(cmd) != 0) {
        printf("  SKIP: mklink /J failed\n");
        return;
    }
    char *cat[] = {"cat", "test_cmd_exec_junction\\win.ini", NULL};
    char *ls[] = {"ls", "test_cmd_exec_junction", NULL};
    char out[256] = "";
    ExecResult r = execute_command(cat, 5, out, sizeof(out));
    TEST_ASSERT(r.exit_code == 127 && out[0] == '\0', "cat through a junction out is refused");
    r = execute_command(ls, 5, out, sizeof(out));
    TEST_ASSERT(r.exit_code == 127, "ls of a junction out is refused");
    (void)RemoveDirectoryA("test_cmd_exec_junction");
}

int main(void) {
    RUN_TEST(test_policy_allows_basic);
    RUN_TEST(test_policy_blocks_rm);
    RUN_TEST(test_exec_echo);
    RUN_TEST(test_builtins);
    RUN_TEST(test_blocked_command);
    RUN_TEST(test_windows_paths_refused);
    RUN_TEST(test_windows_tools);
    RUN_TEST(test_windows_systemroot_ignored);
    RUN_TEST(test_windows_junction_escape);
    TEST_SUMMARY();
}
#else
int main(void) {
    RUN_TEST(test_policy_allows_basic);
    RUN_TEST(test_policy_blocks_rm);
    RUN_TEST(test_exec_echo);
    RUN_TEST(test_builtins);
    RUN_TEST(test_blocked_command);
    RUN_TEST(test_args_policy_allows_relative_cat_ls);
    RUN_TEST(test_args_policy_blocks_absolute_path);
    RUN_TEST(test_args_policy_blocks_dotdot_traversal);
    RUN_TEST(test_args_policy_allows_dots_that_are_not_traversal);
    RUN_TEST(test_args_policy_date_readonly_only);
    RUN_TEST(test_args_policy_other_commands_unrestricted_by_path_rule);
    RUN_TEST(test_exec_blocks_path_traversal_end_to_end);
    TEST_SUMMARY();
}
#endif
