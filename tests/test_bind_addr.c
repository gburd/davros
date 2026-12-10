/*
 * tests/test_bind_addr.c — --host parsing (api/bind_addr.h): the socket
 * family, whether the address is loopback (the server refuses to bind
 * off loopback without --api-key), and the URL form.
 */
#include "test_harness.h"
#include "api/bind_addr.h"

static void check(const char *in, int ok, const char *host, int ipv6, int loopback) {
    BindAddr a;
    char what[128];
    int rc = bind_addr_parse(in, &a);
    snprintf(what, sizeof(what), "\"%s\" parses %s", in ? in : "(null)", ok ? "" : "as an error");
    TEST_ASSERT_EQ(rc == 0, ok, what);
    if (!ok || rc != 0) return;
    snprintf(what, sizeof(what), "\"%s\": host, family, loopback", in ? in : "(null)");
    TEST_ASSERT(strcmp(a.host, host) == 0 && a.ipv6 == ipv6 && a.loopback == loopback, what);
}

static void parse_cases(void) {
    check(NULL, 1, "127.0.0.1", 0, 1);
    check("", 1, "127.0.0.1", 0, 1);
    check("127.0.0.1", 1, "127.0.0.1", 0, 1);
    check("127.1.2.3", 1, "127.1.2.3", 0, 1);
    check("localhost", 1, "localhost", 0, 1);
    check("0.0.0.0", 1, "0.0.0.0", 0, 0);
    check("192.168.1.5", 1, "192.168.1.5", 0, 0);
    check("128.0.0.1", 1, "128.0.0.1", 0, 0);
    /* A leading zero is octal to a resolver (87.0.0.1), and Winsock's may
     * not answer at all: judged by the text, it is not loopback. */
    check("0127.0.0.1", 1, "0127.0.0.1", 0, 0);
    check("127.0.0.01", 1, "127.0.0.01", 0, 0);
    check("127.0.0.0", 1, "127.0.0.0", 0, 1);
    check("::1", 1, "::1", 1, 1);
    check("[::1]", 1, "::1", 1, 1);
    check("0:0:0:0:0:0:0:1", 1, "0:0:0:0:0:0:0:1", 1, 1);
    check("::", 1, "::", 1, 0);
    check("[::]", 1, "::", 1, 0);
    check("::10", 1, "::10", 1, 0);
    check("fe80::1%eth0", 1, "fe80::1%eth0", 1, 0);
    check("[]", 0, "", 0, 0);
    check("[::1", 0, "", 0, 0);
    check("::1]", 0, "", 0, 0);
}

static void url_form(void) {
    BindAddr a;
    char buf[64];
    (void)bind_addr_parse("::1", &a);
    bind_addr_url_host(&a, buf, sizeof(buf));
    TEST_ASSERT(strcmp(buf, "[::1]") == 0, "IPv6 in brackets");
    (void)bind_addr_parse("0.0.0.0", &a);
    bind_addr_url_host(&a, buf, sizeof(buf));
    TEST_ASSERT(strcmp(buf, "0.0.0.0") == 0, "IPv4 as it is");
}

int main(void) {
    printf("=== --host addresses (api/bind_addr) ===\n");
    RUN_TEST(parse_cases);
    RUN_TEST(url_form);
    TEST_SUMMARY();
}
