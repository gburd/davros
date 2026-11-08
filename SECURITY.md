# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| Latest release | ✅ Yes — fixes ship as a new release |
| Latest `master` | ✅ Yes |
| Older releases / commits | ❌ No — please update to the latest release (pre-1.0: no backports) |

Published releases are never modified; a fix always arrives as a new version, and affected
releases get a notice in their release notes (see `docs/RELEASING.md` § Maintaining published
releases).

## Reporting a Vulnerability

**Please do NOT open a public issue for security vulnerabilities.**

Email **greg@burd.me** with a subject line starting `[davros security]`.

Include:
- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

We will acknowledge your report within 72 hours and aim to release a fix within 14 days for critical issues.

## Scope

Security issues relevant to this project include:

- **Command injection** via the agentic `<exec>` tool interceptor (allow-list bypass)
- **Path traversal** in model file loading or mmap paths
- **Buffer overflows** in tokenizer, weight loading, or GGUF parsing
- **Memory safety** issues (use-after-free, out-of-bounds reads/writes)
- **Integer overflows** in size calculations or offset arithmetic

## Known Security Design Decisions

- The `<exec>` agentic tool is **allow-listed** to: `echo`, `ls`, `cat`, `pwd`, `uname`, `date`, `id`. All other commands are refused. See [`WALKTHROUGH_PHASE14.md`](docs/phases/WALKTHROUGH_PHASE14.md) for design rationale.
- Model files are loaded via `mmap` with `PROT_READ` — weights are never written to.
- The engine makes no network requests at runtime except the opt-out update check (`--no-update-check`), which asks the release API for the latest version.

## Security Audit

A prior independent security audit is documented in [`SECURITY_FINDINGS.md`](docs/reports/SECURITY_FINDINGS.md) and [`INDEPENDENT_CODE_AUDIT_REPORT.md`](docs/reports/INDEPENDENT_CODE_AUDIT_REPORT.md).
