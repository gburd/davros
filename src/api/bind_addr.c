/*
 * api/bind_addr.c — see api/bind_addr.h.
 */
#include "api/bind_addr.h"

#include <stdio.h>
#include <string.h>

/* 1 when s is a dotted-quad IPv4 address in 127.0.0.0/8, each part in
 * plain decimal. A part with a leading zero is octal to inet_aton and to
 * most resolvers ("0127.0.0.1" is 87.0.0.1), so it is not judged loopback
 * here, where the resolver's answer is missing. */
static int ipv4_loopback(const char *s) {
    unsigned a, b, c, d;
    char tail;
    if (sscanf(s, "%u.%u.%u.%u%c", &a, &b, &c, &d, &tail) != 4 || a != 127 || b > 255 ||
        c > 255 || d > 255)
        return 0;
    for (const char *p = s; *p; p++)   /* no part may start with 0 and go on */
        if ((p == s || p[-1] == '.') && p[0] == '0' && p[1] >= '0' && p[1] <= '9') return 0;
    return 1;
}

/* 1 when s is ::1 in any of its spellings (::1, 0:0:0:0:0:0:0:1, ...):
 * every group but the last is zero and the last is 1. */
static int ipv6_loopback(const char *s) {
    const char *last = strrchr(s, ':');
    if (!last) return 0;
    for (const char *p = s; p < last; p++)
        if (*p != ':' && *p != '0') return 0;
    const char *q = last + 1;
    while (*q == '0') q++;
    return strcmp(q, "1") == 0;
}

int bind_addr_parse(const char *s, BindAddr *out) {
    memset(out, 0, sizeof(*out));
    if (!s || !*s) s = "127.0.0.1";
    size_t n = strlen(s);
    if (s[0] == '[') {
        /* "[addr]": an IPv6 address, as in a URL. */
        if (n < 3 || s[n - 1] != ']') return -1;
        s++;
        n -= 2;
    } else if (strchr(s, ']')) {
        return -1;
    }
    if (n >= sizeof(out->host)) return -1;
    memcpy(out->host, s, n);
    out->host[n] = '\0';
    out->ipv6 = strchr(out->host, ':') != NULL;
    out->loopback = out->ipv6 ? ipv6_loopback(out->host)
                              : ipv4_loopback(out->host) || strcmp(out->host, "localhost") == 0;
    return 0;
}

void bind_addr_url_host(const BindAddr *a, char *buf, size_t cap) {
    snprintf(buf, cap, a->ipv6 ? "[%s]" : "%s", a->host);
}
