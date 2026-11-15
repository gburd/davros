# AGENTS.md — davros (Antigravity / portability adapter)

> Portability mirror of `gemini/GEMINI.md`; keep the two synchronized on durable repo-wide rules.
> **Read first, every session** (`docs/ai/session-start-checklist.md`):
> `docs/ai/project-overview.md`, `docs/ai/engineering-rules.md`, `docs/ai/mistakes.md`,
> `docs/ai/decision-log.md`, `docs/ai/tool-sync-policy.md`.
> `docs/ai/**` is the **canonical source of truth**; this file is a thin adapter.
> Scoped rules: `.agents/rules/{core,docs,tests,config,api}.md`. Workflows: `.agents/workflows/*.md`.
> **All of these are dynamic — update them proactively, without being asked.**

## Durable rules (summary — full text in `docs/ai/engineering-rules.md`)
- Extreme modularity; reuse existing patterns (`simd_dispatch`, GGUF reader, `tn_aligned_*`,
  `tn_size_mul*`, `tn_get_free_ram`) before adding abstractions.
- No hardcoding: model shape/tokens/quant from GGUF metadata; behavior via CLI/config.
- `memset` structs before partial init; overflow-checked size math; trap absurd allocations
  deterministically (never rely on `calloc` returning NULL — macOS over-commits).
- Cross-platform SIMD (x86 AVX2..VNNI / ARM NEON / scalar) must all compile; `TN_HAS_*` gates.
- Definition of done: `make release/test/debug` green for **gcc and clang**, golden output
  correct, no kernel perf regression (A/B), docs+adapters synced, user-facing changes logged
  under `[Unreleased]` in `CHANGELOG.md` per `docs/ai/changelog-guidance.md`, installer +
  `davros config` schema updated for any new/changed setting (DoD #6), small commit checkpoints.
- Public repo: never commit secrets. Keep ASan/UBSan green.
- Published releases are immutable — fixes ship as a new version; old notes only gain a dated
  notice. See `docs/RELEASING.md` § Maintaining published releases.
- README reviewed before every major commit (DoD #7): user-facing change → fix what it made
  stale in `README.md` in the same commit. Reader-facing docs say only what the reader needs:
  no "real"/"honest", no investigation narrative (link the report) — see `engineering-rules.md` DoD #7.
- No AI signature or attribution (commit trailers, code comments, etc.) unless the user
  explicitly asks for it that time — see `docs/ai/commit-log-guidance.md`.
- Third-party skill plugins **superpowers** and **mattpocock-skills** are used (per-tool install commands in `docs/ai/tool-sync-policy.md`); repo rules override them — see `docs/ai/tool-sync-policy.md` § Third-party skill plugins.

## Build / run (verified)
Run these on the dev host (EC2 melody or a tailnet machine), not on werk:
`/scratch/davros/aws/ec2run.sh <worktree> '<cmd>'` (see `docs/ai/engineering-rules.md`).
```bash
make release CC=gcc && make test CC=gcc && make debug CC=gcc   # repeat CC=clang
./davros --model models/<m>.gguf --prompt "..." --max-tokens 16 --temperature 0 --threads 4
```

<!-- gitnexus:start -->
# GitNexus MCP

This project is indexed by GitNexus as **davros** — a CPU-first LLM inference engine in C/C++ with BitNet/DeepSeek ternary weight support, MoE routing, MLA attention, and an HTTP API layer.

> **Index not yet built.** Run `npx gitnexus analyze` in the project root to generate the live knowledge graph (`.gitnexus/`), populate symbol counts, and enable all MCP tools below.

## Skills

| Skill | When to use |
|-------|-------------|
| `gitnexus-exploring` | Understanding architecture, tracing execution flows |
| `gitnexus-debugging` | Tracing bugs, finding callers, diagnosing failures |
| `gitnexus-impact-analysis` | Blast-radius before changing code |
| `gitnexus-refactoring` | Safe renames, extractions, restructuring |

Skills live at `.claude/skills/gitnexus/*/SKILL.md`.

## MCP Tools (available after `npx gitnexus mcp`)

| Tool | Description |
|------|-------------|
| `gitnexus_query` | Semantic search → execution flows + symbols |
| `gitnexus_context` | 360° view of a symbol (callers, callees, processes) |
| `gitnexus_impact` | Upstream/downstream blast radius |
| `gitnexus_detect_changes` | Map git-diff to affected execution flows |
| `gitnexus_rename` | Multi-file symbol rename with dry-run preview |
| `gitnexus_cypher` | Raw Cypher queries against the knowledge graph |

## Resources

| Resource | What you get |
|----------|-------------|
| `gitnexus://repos` | All indexed repos |
| `gitnexus://repo/davros/context` | Stats + staleness check |
| `gitnexus://repo/davros/clusters` | Functional areas with cohesion scores |
| `gitnexus://repo/davros/processes` | All execution flows |
| `gitnexus://repo/davros/process/{name}` | Step-by-step execution trace |

## Graph Schema

```
(Symbol)-[:CodeRelation {type: 'CALLS' | 'IMPORTS' | 'IMPLEMENTS' | 'EXTENDS'}]->(Symbol)
(Symbol)-[:BelongsTo]->(Cluster)
(Symbol)-[:PartOf {step}]->(Process)
```

## Quick Start

```bash
# Build the index (first time or after significant changes)
npx gitnexus analyze

# Start MCP server (add to .mcp.json for persistent access)
npx gitnexus mcp
```
<!-- gitnexus:end -->

## Project Overview
**davros** is a from-scratch LLM inference engine in C (a fork of Project Zero) for BitNet
b1.58 ternary, MoE/MLA and dense GGUF models, with an OpenAI-compatible HTTP API, built on libxtc.
The aim: the most capable, fastest and most resource-efficient engine of those compared, running
each model across every CPU, GPU and NPU on the host, with libxtc's concurrency model throughout.
The order of work is **`docs/ROADMAP.md`**.
Full architecture, directory map, terminology, and build/test/run details are canonical in
**`docs/ai/project-overview.md`** — keep that file (not this section) authoritative.
