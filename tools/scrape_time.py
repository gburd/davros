#!/usr/bin/env python3
"""Times N sequential GET /metrics scrapes against a running server.

usage: scrape_time.py PORT [N=200]
Prints mean and p50/p99 milliseconds per scrape and the page size.
"""
import statistics, sys, time, urllib.request

port = int(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
url = f"http://127.0.0.1:{port}/metrics"
for _ in range(10):                      # warm-up
    urllib.request.urlopen(url, timeout=10).read()
ms = []
size = 0
for _ in range(n):
    t0 = time.perf_counter()
    body = urllib.request.urlopen(url, timeout=10).read()
    ms.append((time.perf_counter() - t0) * 1e3)
    size = len(body)
ms.sort()
print(f"scrapes={n} mean_ms={statistics.mean(ms):.3f} p50_ms={ms[n // 2]:.3f} "
      f"p99_ms={ms[int(n * 0.99) - 1]:.3f} bytes={size}")
