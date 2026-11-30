#ifndef DAVROS_API_BIND_ADDR_H
#define DAVROS_API_BIND_ADDR_H

/*
 * api/bind_addr — the server's --host (ROADMAP 3.20, 2026-11-29).
 *
 * --host takes an IPv4 address ("127.0.0.1", "0.0.0.0", "192.168.1.5"), an
 * IPv6 one, bare or in brackets ("::1", "[::]", "fe80::1%eth0"), or a name
 * the resolver knows ("localhost"). bind_addr_parse picks the socket family
 * from the address's form (a name: IPv4, as llama.cpp's default) and says
 * whether only this host can reach the socket. The server resolves the
 * host and parses the numeric address it got again, so its loopback test
 * is on the address it binds, not on the text. Off loopback the server
 * refuses to start without --api-key: every route but /health, /ready and
 * /load would be open to the network, generation and stored /v1/responses
 * conversations included. Standalone: libc only.
 */

#include <stddef.h>

typedef struct {
    char host[256];      /* as xtc_net_listen takes it: no brackets */
    int  ipv6;           /* bind an AF_INET6 socket (IPV6_V6ONLY, as libxtc sets it) */
    int  loopback;       /* 127.0.0.0/8, ::1 or "localhost": unreachable from other hosts */
} BindAddr;

/* Parses s (NULL or "": 127.0.0.1). Returns 0, or -1 when s is not an
 * address or name (empty brackets, too long, a ']' without '[', ...). */
int bind_addr_parse(const char *s, BindAddr *out);

/* "host" or "[host]" for an IPv6 address, as a URL needs it, into buf. */
void bind_addr_url_host(const BindAddr *a, char *buf, size_t cap);

#endif /* DAVROS_API_BIND_ADDR_H */
