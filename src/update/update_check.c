/* _DEFAULT_SOURCE for posix_spawn_file_actions_addclosefrom_np under
 * strict -std=c99 on glibc; defined before any system header. */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "update/update_check.h"
#include "update/semver.h"
#include "api/json_fields.h"
#include "core/platform.h"
#include "runtime/file_io.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if TN_WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#if TN_POSIX
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
/* glibc 2.34 to 2.36 (Ubuntu 22.04's 2.35) declare this only under
 * _GNU_SOURCE, and _GNU_SOURCE turns on glibc's C23 _Generic forms of
 * strchr and strstr, which -std=c99 -Wpedantic rejects: declare it here. */
#if defined(__GLIBC__) && __GLIBC__ == 2 && __GLIBC_MINOR__ >= 34 && __GLIBC_MINOR__ < 37
extern int posix_spawn_file_actions_addclosefrom_np(posix_spawn_file_actions_t *, int);
#endif
#endif

/* Upstream repository; packagers/forks override at build time
 * (make DAVROS_UPDATE_REPO=owner/name) or at run time (--update-repo). */
#ifndef DAVROS_UPDATE_REPO
#define DAVROS_UPDATE_REPO gregburd/davros
#endif
#define UPD_STR2(x) #x
#define UPD_STR(x) UPD_STR2(x)

static void copy_str(char *dst, size_t n, const char *src) {
    if (!dst || n == 0) return;
    snprintf(dst, n, "%s", src ? src : "");
}

void update_options_default(UpdateOptions *o) {
    memset(o, 0, sizeof(*o));
    o->enabled = 1;
    copy_str(o->repo, sizeof(o->repo), UPD_STR(DAVROS_UPDATE_REPO));
    copy_str(o->api_base, sizeof(o->api_base), UPDATE_DEFAULT_API_BASE);
    o->interval_hours = UPDATE_DEFAULT_INTERVAL_H;
    o->channel = UPDATE_CHANNEL_AUTO;
    o->timeout_s = UPDATE_DEFAULT_TIMEOUT_S;
    o->force_min_interval_s = 60;
}

int update_repo_valid(const char *repo) {
    if (!repo || !*repo || strlen(repo) >= 128) return 0;
    int slash = 0;
    for (const char *p = repo; *p; p++) {
        if (*p == '/') { if (p == repo || !p[1] || ++slash > 1) return 0; continue; }
        if (!isalnum((unsigned char)*p) && *p != '.' && *p != '_' && *p != '-') return 0;
    }
    return slash == 1 && strstr(repo, "..") == NULL;
}

int update_api_base_valid(const char *base) {
    if (!base || strncmp(base, "https://", 8) != 0 || strlen(base) >= 128 || !base[8]) return 0;
    for (const char *p = base; *p; p++)
        if (isspace((unsigned char)*p) || *p == '"' || *p == '\'' || *p == '\\' || (unsigned char)*p < 0x20)
            return 0;
    return 1;
}

const char *update_env_opt_out(void) {
    static const char *vars[] = { "DAVROS_NO_UPDATE_CHECK", "DO_NOT_TRACK", "CI" };
    for (size_t i = 0; i < sizeof(vars) / sizeof(vars[0]); i++) {
        const char *v = getenv(vars[i]);
        if (v && *v && strcmp(v, "0") != 0 && strcmp(v, "false") != 0) return vars[i];
    }
    return NULL;
}

const char *update_status_name(int s) {
    switch (s) {
    case UPDATE_STATUS_DISABLED:   return "disabled";
    case UPDATE_STATUS_UP_TO_DATE: return "up_to_date";
    case UPDATE_STATUS_AVAILABLE:  return "available";
    case UPDATE_STATUS_ERROR:      return "error";
    default:                       return "unknown";
    }
}

const char *update_channel_name(int c) {
    return c == UPDATE_CHANNEL_STABLE ? "stable" : c == UPDATE_CHANNEL_PRERELEASE ? "prerelease" : "auto";
}

int update_channel_parse(const char *s) {
    if (!s) return -1;
    if (strcmp(s, "auto") == 0) return UPDATE_CHANNEL_AUTO;
    if (strcmp(s, "stable") == 0) return UPDATE_CHANNEL_STABLE;
    if (strcmp(s, "prerelease") == 0 || strcmp(s, "pre") == 0) return UPDATE_CHANNEL_PRERELEASE;
    return -1;
}

static int include_prereleases(int channel, const char *current) {
    if (channel == UPDATE_CHANNEL_STABLE) return 0;
    if (channel == UPDATE_CHANNEL_PRERELEASE) return 1;
    SemVer c;
    if (semver_parse(current, &c) != 0) return 1;
    return c.major == 0 || c.pre[0] != '\0';
}

void update_compute_status(UpdateInfo *out, const char *current) {
    copy_str(out->current, sizeof(out->current), current);
    SemVer cur, lat;
    if (!out->latest[0] || semver_parse(out->latest, &lat) != 0) {
        out->status = out->error[0] ? UPDATE_STATUS_ERROR : UPDATE_STATUS_UNKNOWN;
        return;
    }
    if (semver_parse(current, &cur) != 0) { out->status = UPDATE_STATUS_UNKNOWN; return; }
    int c = semver_cmp(&lat, &cur);
    /* A build N commits past tag X is newer than X itself. */
    if (c == 0 && cur.commits_ahead > 0) c = -1;
    out->status = c > 0 ? UPDATE_STATUS_AVAILABLE : UPDATE_STATUS_UP_TO_DATE;
}

/* Next top-level element of a JSON array as [*s, *s + *len). Returns 0 at end. */
static int next_element(const char **p, const char **s, size_t *len) {
    const char *q = *p;
    while (*q && (isspace((unsigned char)*q) || *q == ',')) q++;
    if (!*q || *q == ']') { *p = q; return 0; }
    const char *start = q;
    int depth = 0, in_str = 0;
    for (; *q; q++) {
        if (in_str) {
            if (*q == '\\') { if (q[1]) q++; continue; }
            if (*q == '"') in_str = 0;
            continue;
        }
        if (*q == '"') in_str = 1;
        else if (*q == '{' || *q == '[') depth++;
        else if (*q == '}' || *q == ']') {
            if (depth == 0) break;           /* closing bracket of the array */
            if (--depth == 0) { q++; break; }
        } else if (*q == ',' && depth == 0) break;
    }
    *s = start;
    *len = (size_t)(q - start);
    *p = q;
    return *len > 0;
}

int update_pick_latest(const char *json, const char *current, int channel, UpdateInfo *out) {
    if (!json || !out) return -1;
    const char *p = json;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != '[') return -1;
    p++;
    int want_pre = include_prereleases(channel, current);
    SemVer best;
    int have = 0;
    out->latest[0] = out->url[0] = out->published[0] = '\0';
    out->latest_prerelease = 0;
    const char *el;
    size_t n;
    while (next_element(&p, &el, &n)) {
        char *obj = (char *)malloc(n + 1);
        if (!obj) break;
        memcpy(obj, el, n);
        obj[n] = '\0';
        int draft = 0, pre = 0;
        json_field_bool(obj, "draft", &draft);
        json_field_bool(obj, "prerelease", &pre);
        char *tag = json_field_string(obj, "tag_name");
        SemVer v;
        if (tag && !draft && semver_parse(tag, &v) == 0 && (want_pre || (!pre && !v.pre[0]))) {
            if (!have || semver_cmp(&v, &best) > 0) {
                best = v;
                have = 1;
                char *url = json_field_string(obj, "html_url");
                char *pub = json_field_string(obj, "published_at");
                copy_str(out->latest, sizeof(out->latest), tag);
                /* Only https release pages are surfaced as links. */
                copy_str(out->url, sizeof(out->url), url && strncmp(url, "https://", 8) == 0 ? url : "");
                copy_str(out->published, sizeof(out->published), pub);
                out->latest_prerelease = pre || v.pre[0];
                free(url);
                free(pub);
            }
        }
        free(tag);
        free(obj);
    }
    out->channel = channel;
    update_compute_status(out, current);
    return 0;
}

/* ---- cache --------------------------------------------------------------- */

int update_cache_path(const UpdateOptions *o, char *buf, size_t n) {
    if (o && o->cache_path[0]) { copy_str(buf, n, o->cache_path); return 0; }
    const char *d = getenv("DAVROS_CACHE_DIR");
    if (d && *d) { snprintf(buf, n, "%s/update-check", d); return 0; }
    d = getenv("XDG_CACHE_HOME");
    if (d && *d) { snprintf(buf, n, "%s/davros/update-check", d); return 0; }
    d = getenv("HOME");
    if (d && *d) { snprintf(buf, n, "%s/.cache/davros/update-check", d); return 0; }
#if defined(_WIN32)
    d = getenv("LOCALAPPDATA");
    if (d && *d) { snprintf(buf, n, "%s/davros/cache/update-check", d); return 0; }
#endif
    return -1;
}

int update_cache_load(const char *path, UpdateInfo *out) {
    FILE *f = path ? fopen(path, "r") : NULL;
    if (!f) return -1;
    char line[512];
    int ok = 0;
    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = '\0';
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = '\0';
        const char *k = line, *v = eq + 1;
        if (strcmp(k, "checked_at") == 0)      { out->checked_at = strtoll(v, NULL, 10); ok = 1; }
        else if (strcmp(k, "latest") == 0)     copy_str(out->latest, sizeof(out->latest), v);
        else if (strcmp(k, "url") == 0)        copy_str(out->url, sizeof(out->url), strncmp(v, "https://", 8) == 0 ? v : "");
        else if (strcmp(k, "published") == 0)  copy_str(out->published, sizeof(out->published), v);
        else if (strcmp(k, "prerelease") == 0) out->latest_prerelease = atoi(v) != 0;
        else if (strcmp(k, "channel") == 0)    out->channel = atoi(v);
        else if (strcmp(k, "repo") == 0)       copy_str(out->repo, sizeof(out->repo), v);
        else if (strcmp(k, "error") == 0)      copy_str(out->error, sizeof(out->error), v);
    }
    fclose(f);
    return ok ? 0 : -1;
}

static void sanitize_line(char *dst, size_t n, const char *src) {
    size_t i = 0;
    for (; src && *src && i + 1 < n; src++)
        dst[i++] = (*src == '\n' || *src == '\r') ? ' ' : *src;
    dst[i] = '\0';
}

int update_cache_save(const char *path, const UpdateInfo *in) {
    if (!path || !in) return -1;
    char latest[64], url[256], pub[32], err[96], repo[128], text[1024];
    sanitize_line(latest, sizeof(latest), in->latest);
    sanitize_line(url, sizeof(url), in->url);
    sanitize_line(pub, sizeof(pub), in->published);
    sanitize_line(err, sizeof(err), in->error);
    sanitize_line(repo, sizeof(repo), in->repo);
    int n = snprintf(text, sizeof(text),
                     "checked_at=%lld\nlatest=%s\nurl=%s\npublished=%s\nprerelease=%d\nchannel=%d\nrepo=%s\nerror=%s\n",
                     in->checked_at, latest, url, pub, in->latest_prerelease, in->channel, repo, err);
    if (n < 0 || (size_t)n >= sizeof(text)) return -1;
    davros_mkdir_parents(path);
    /* A temp file of its own renamed over path, so the CLI and a server can
     * save the cache at once and a reader never sees a torn file (see
     * davros_config_save, 2026-11-12). */
    return davros_file_replace(path, text, (size_t)n);
}

/* ---- transport ----------------------------------------------------------- */

#if TN_POSIX
static int curl_fetch(const char *url, int timeout_s, const char *ua, char **body) {
    *body = NULL;
    int fds[2];
    if (pipe(fds) != 0) return -1;
    char tmo[16];
    snprintf(tmo, sizeof(tmo), "%d", timeout_s > 0 ? timeout_s : UPDATE_DEFAULT_TIMEOUT_S);
    char maxsz[24];
    snprintf(maxsz, sizeof(maxsz), "%u", UPDATE_MAX_BODY);
    /* posix_spawnp, not fork+exec: the server is multithreaded, and spawn
     * gives the child a clean start without running anything async-unsafe. */
    posix_spawn_file_actions_t fa;
    if (posix_spawn_file_actions_init(&fa) != 0) { close(fds[0]); close(fds[1]); return -1; }
    posix_spawn_file_actions_addopen(&fa, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, fds[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&fa, fds[0]);
    posix_spawn_file_actions_addclose(&fa, fds[1]);
    /* The child keeps stdin, stdout and stderr only. libxtc's files are
     * close-on-exec (2026.12.03), but a descriptor another thread opens
     * without O_CLOEXEC (a driver, a library) would leak into curl.
     * shortcut: glibc 2.34+ only; elsewhere curl inherits such a
     * descriptor until FreeBSD 13's closefrom_np is wired in, with a test
     * run there. */
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
    posix_spawn_file_actions_addclosefrom_np(&fa, 3);
#endif
    /* argv goes straight to the program — no shell, so nothing in url/ua is interpreted. */
    char *const argv[] = {
        "curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
        "--max-time", tmo, "--max-filesize", maxsz,
        "-H", "Accept: application/vnd.github+json",
        "-H", "X-GitHub-Api-Version: 2022-11-28",
        "-A", (char *)ua, (char *)url, NULL
    };
    pid_t pid;
    int rc = posix_spawnp(&pid, "curl", &fa, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    if (rc != 0) { close(fds[0]); close(fds[1]); return -1; }
    close(fds[1]);
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap + 1);
    int over = 0;
    for (;;) {
        if (!buf) break;
        if (len == cap) {
            if (cap >= UPDATE_MAX_BODY) { over = 1; break; }
            size_t nc = cap * 2 > UPDATE_MAX_BODY ? UPDATE_MAX_BODY : cap * 2;
            char *nb = (char *)realloc(buf, nc + 1);
            if (!nb) { free(buf); buf = NULL; break; }
            buf = nb;
            cap = nc;
        }
        ssize_t r = read(fds[0], buf + len, cap - len);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        len += (size_t)r;
    }
    close(fds[0]);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    if (!buf || over || !WIFEXITED(st) || WEXITSTATUS(st) != 0 || len == 0) {
        free(buf);
        return -1;
    }
    buf[len] = '\0';
    *body = buf;
    return 0;
}
#elif TN_WIN32
/* One argument, quoted for CreateProcess's command-line parser (the CRT's
 * rules: backslashes before a quote double, the quote is escaped). Returns
 * 0, or -1 when it does not fit. */
static int append_arg(char *cmd, size_t cap, size_t *len, const char *arg) {
    size_t n = *len;
    if (n && n + 1 < cap) cmd[n++] = ' ';
    if (n + 1 >= cap) return -1;
    cmd[n++] = '"';
    for (const char *p = arg; *p; p++) {
        size_t bs = 0;
        while (p[bs] == '\\') bs++;
        size_t reps = (p[bs] == '"' || p[bs] == '\0') ? 2 * bs : bs;
        if (n + reps + 3 >= cap) return -1;
        for (size_t i = 0; i < reps; i++) cmd[n++] = '\\';
        p += bs;
        if (*p == '\0') break;
        if (*p == '"') cmd[n++] = '\\';
        cmd[n++] = *p;
    }
    if (n + 2 >= cap) return -1;
    cmd[n++] = '"';
    cmd[n] = '\0';
    *len = n;
    return 0;
}

/* Starts exe with stdin and stderr on nul and stdout on out, and no other
 * handle.  bInheritHandles alone hands the child every inheritable handle;
 * the server's sockets are inheritable on Windows, so curl.exe would hold the
 * listen socket open (and accept on it) after the server died.  The handle
 * list limits inheritance to the two it names.  Returns TRUE with *pi set. */
static BOOL spawn_with_handles(const char *exe, char *cmd, HANDLE nul, HANDLE out,
                               PROCESS_INFORMATION *pi) {
    HANDLE inherit[2] = { nul, out };
    SIZE_T asz = 0;
    (void)InitializeProcThreadAttributeList(NULL, 1, 0, &asz);
    LPPROC_THREAD_ATTRIBUTE_LIST attrs = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(asz);
    if (!attrs) return FALSE;
    if (!InitializeProcThreadAttributeList(attrs, 1, 0, &asz)) {
        free(attrs);
        return FALSE;
    }
    BOOL ok = UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit,
                                        sizeof(inherit), NULL, NULL);
    if (ok) {
        STARTUPINFOEXA si;
        memset(&si, 0, sizeof(si));
        si.StartupInfo.cb = sizeof(si);
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput = nul;
        si.StartupInfo.hStdOutput = out;
        si.StartupInfo.hStdError = nul;
        si.lpAttributeList = attrs;
        ok = CreateProcessA(exe, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT,
                            NULL, NULL, &si.StartupInfo, pi);
    }
    DeleteProcThreadAttributeList(attrs);
    free(attrs);
    return ok;
}

/* Windows 10 and later ship curl.exe in System32: the same arguments as the
 * POSIX path, run with CreateProcess (no shell), its stdout on a pipe. */
static int curl_fetch(const char *url, int timeout_s, const char *ua, char **body) {
    *body = NULL;
    char tmo[16], maxsz[24], sys32[MAX_PATH], exe[MAX_PATH + 16];
    snprintf(tmo, sizeof(tmo), "%d", timeout_s > 0 ? timeout_s : UPDATE_DEFAULT_TIMEOUT_S);
    snprintf(maxsz, sizeof(maxsz), "%u", UPDATE_MAX_BODY);
    UINT sl = GetSystemDirectoryA(sys32, sizeof(sys32));
    if (sl == 0 || sl >= sizeof(sys32)) return -1;
    snprintf(exe, sizeof(exe), "%s\\curl.exe", sys32);
    const char *argv[] = {
        "curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
        "--max-time", tmo, "--max-filesize", maxsz,
        "-H", "Accept: application/vnd.github+json",
        "-H", "X-GitHub-Api-Version: 2022-11-28",
        "-A", ua, url, NULL
    };
    char cmd[4096];
    size_t clen = 0;
    cmd[0] = '\0';
    for (int i = 0; argv[i]; i++)
        if (append_arg(cmd, sizeof(cmd), &clen, argv[i]) != 0) return -1;
    SECURITY_ATTRIBUTES sa = { sizeof(sa), NULL, TRUE };
    HANDLE rd = NULL, wr = NULL;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return -1;
    (void)SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileA("NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                             OPEN_EXISTING, 0, NULL);
    PROCESS_INFORMATION pi;
    BOOL ok = nul != INVALID_HANDLE_VALUE && spawn_with_handles(exe, cmd, nul, wr, &pi);
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) { CloseHandle(rd); return -1; }
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap + 1);
    int over = 0;
    for (;;) {
        if (!buf) break;
        if (len == cap) {
            if (cap >= UPDATE_MAX_BODY) { over = 1; break; }
            size_t nc = cap * 2 > UPDATE_MAX_BODY ? UPDATE_MAX_BODY : cap * 2;
            char *nb = (char *)realloc(buf, nc + 1);
            if (!nb) { free(buf); buf = NULL; break; }
            buf = nb;
            cap = nc;
        }
        DWORD got = 0;
        if (!ReadFile(rd, buf + len, (DWORD)(cap - len), &got, NULL) || got == 0) break;
        len += got;
    }
    CloseHandle(rd);
    DWORD code = 1;
    (void)WaitForSingleObject(pi.hProcess, INFINITE);
    (void)GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    if (!buf || over || code != 0 || len == 0) {
        free(buf);
        return -1;
    }
    buf[len] = '\0';
    *body = buf;
    return 0;
}
#else
static int curl_fetch(const char *url, int timeout_s, const char *ua, char **body) {
    (void)url; (void)timeout_s; (void)ua;
    *body = NULL;
    return -1;
}
#endif

static UpdateFetchFn g_fetch = curl_fetch;
void update_set_fetcher(UpdateFetchFn fn) { g_fetch = fn ? fn : curl_fetch; }

/* ---- synchronous check ----------------------------------------------------- */

int update_info_fresh(const UpdateOptions *o, const UpdateInfo *c, long long now) {
    if (c->checked_at <= 0 || c->channel != o->channel || strcmp(c->repo, o->repo) != 0) return 0;
    long long age = now - c->checked_at;
    if (age < 0) return 0; /* clock went backwards: re-check */
    long long ttl = c->error[0] ? UPDATE_ERROR_RETRY_S : (long long)o->interval_hours * 3600;
    return age < ttl;
}

int update_check(const UpdateOptions *o, const char *current, int force, UpdateInfo *out) {
    memset(out, 0, sizeof(*out));
    copy_str(out->current, sizeof(out->current), current);
    if (!o) return -1;
    out->channel = o->channel;
    copy_str(out->repo, sizeof(out->repo), o->repo);
    if (!force && (!o->enabled || o->interval_hours <= 0 || update_env_opt_out())) {
        out->status = UPDATE_STATUS_DISABLED;
        return 0;
    }
    if (!update_repo_valid(o->repo) || !update_api_base_valid(o->api_base)) {
        copy_str(out->error, sizeof(out->error), "invalid --update-repo / --update-api");
        out->status = UPDATE_STATUS_ERROR;
        return -1;
    }
    char path[512];
    int have_path = update_cache_path(o, path, sizeof(path)) == 0;
    long long now = (long long)time(NULL);
    UpdateInfo cached;
    memset(&cached, 0, sizeof(cached));
    if (have_path && update_cache_load(path, &cached) == 0 && !force && update_info_fresh(o, &cached, now)) {
        *out = cached;
        out->from_cache = 1;
        update_compute_status(out, current);
        return 0;
    }
    char url[320], ua[96];
    snprintf(url, sizeof(url), "%s/repos/%s/releases?per_page=20", o->api_base, o->repo);
    snprintf(ua, sizeof(ua), "davros/%s", current && *current ? current : "unknown");
    char *body = NULL;
    out->checked_at = now;
    if (g_fetch(url, o->timeout_s, ua, &body) != 0 || !body ||
        update_pick_latest(body, current, o->channel, out) != 0) {
        /* Keep the last good answer so a flaky network doesn't hide a known update. */
        if (cached.latest[0] && cached.channel == o->channel && strcmp(cached.repo, o->repo) == 0) {
            copy_str(out->latest, sizeof(out->latest), cached.latest);
            copy_str(out->url, sizeof(out->url), cached.url);
            copy_str(out->published, sizeof(out->published), cached.published);
            out->latest_prerelease = cached.latest_prerelease;
        }
        copy_str(out->error, sizeof(out->error), body ? "unexpected response" : "network check failed");
        update_compute_status(out, current);
        if (!out->latest[0]) out->status = UPDATE_STATUS_ERROR;
    }
    free(body);
    copy_str(out->repo, sizeof(out->repo), o->repo);
    out->channel = o->channel;
    if (have_path) update_cache_save(path, out);
    return 0;
}

int update_checks_disabled(const UpdateOptions *o) {
    return !o->enabled || o->interval_hours <= 0 || update_env_opt_out();
}

void update_info_initial(const UpdateOptions *o, const char *current, UpdateInfo *out) {
    memset(out, 0, sizeof(*out));
    copy_str(out->current, sizeof(out->current), current);
    out->channel = o->channel;
    copy_str(out->repo, sizeof(out->repo), o->repo);
    out->status = update_checks_disabled(o) ? UPDATE_STATUS_DISABLED : UPDATE_STATUS_UNKNOWN;
    if (out->status == UPDATE_STATUS_DISABLED) return;
    /* Show the last cached answer immediately (no network). */
    char path[512];
    UpdateInfo c;
    memset(&c, 0, sizeof(c));
    if (update_cache_path(o, path, sizeof(path)) == 0 && update_cache_load(path, &c) == 0 &&
        c.channel == o->channel && strcmp(c.repo, o->repo) == 0) {
        *out = c;
        out->from_cache = 1;
        update_compute_status(out, current);
    }
}

int update_should_start(const UpdateOptions *o, const UpdateInfo *info, int force, long long now) {
    if (update_checks_disabled(o)) return 0;   /* the operator's opt-out also wins over a UI "check now" */
    if (force) return info->checked_at <= 0 || now - info->checked_at >= o->force_min_interval_s;
    return !update_info_fresh(o, info, now);
}

void update_format_notice(const UpdateInfo *in, char *buf, size_t n) {
    if (!buf || n == 0) return;
    buf[0] = '\0';
    if (!in || in->status != UPDATE_STATUS_AVAILABLE) return;
    snprintf(buf, n,
             ">_ update available: %s -> %s%s%s%s\n"
             "   verify with SHA256SUMS from the release; silence with --no-update-check or DAVROS_NO_UPDATE_CHECK=1\n",
             in->current, in->latest, in->latest_prerelease ? " (pre-release)" : "",
             in->url[0] ? "  " : "", in->url);
}
