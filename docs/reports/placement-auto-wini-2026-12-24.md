# --placement auto on wini: CPU, Arc and NPU, 2026-12-24

P0 item 5 asks whether `--placement auto` on a Lunar Lake laptop uses the CPU, the integrated GPU
and the NPU together wherever a mix of them beats every device alone, and never serves below the
best device alone. On this host, for these three models, no mix of the devices davros allows beats
the Arc alone. Before the fix below, auto picked a mix (data mode) for SmolLM2-135M that served up
to 32% below the Arc alone; with the fix it picks the Arc alone there, and it already did for the
two larger models.

| | |
|---|---|
| Host | wini: Windows 11 Home, Intel Core Ultra 7 258V (4 P-cores, 4 LP E-cores), 31.5 GB LPDDR5X on package, Intel Arc 140V (Vulkan, driver 32.0.101.8991), Intel AI Boost NPU (OpenVINO 2026.4.1) |
| Power | High performance scheme, on AC (battery 95-98%, not charging), sleep on AC never, processor state 100% on AC; Modern Standby (S0 low power idle) is the only sleep state; davros opts its process out of power throttling, and so does the client |
| davros | master 6506b1809 for the survey and as the "master" arm of the fix's A/B; the fix (`wip/w9-npu5`, on master 4083aaa22); MSVC Release with the OpenVINO and Vulkan modules |
| Models | SmolLM2-135M-Instruct Q8_0, SmolLM2-1.7B-Instruct Q8_0, Qwen3-0.6B Q8_0 |
| Serving | `--threads 8 --parallel 16 --ctx-size 512`, each arm's default `--parallel-batch`, greedy, 32 tokens out, prompts of 16 to 400 tokens (11 lengths), c1, c4 and c16, every run under the host's benchmark lock with nothing else of ours running |

## Each device alone, and the mixes

Arms, one server each, in rotated order per round, 3 rounds (median, with the range over rounds):

- CPU: `--device cpu`;
- NPU: `--device openvino` (the NPU takes prompt chunks, the CPU decodes; auto turns the NPU off
  when it is slower, row 5-48);
- Arc: `--device vulkan --placement single`;
- data: `--device vulkan --placement data` (the Arc and the CPU each hold the model and serve
  their own requests: the only mix of two devices davros allows with the Arc);
- auto: `--device vulkan` (placement auto), twice as an A/A pair.

`--device vulkan,openvino` (the Arc and the NPU together) is refused: "on Lunar Lake the NPU
beside the Arc was measured to lose" (the
[contention report](npu-arc-contention-wini-2026-12-10.md)).
The NPU refuses Qwen3-0.6B ("a head width other than dim / heads is not in the graph").

Output tokens a second:

| SmolLM2-135M | c1 | c4 | c16 |
|---|---|---|---|
| CPU | 131 (131-132) | 207 (198-207) | 191 (187-191) |
| NPU | 209 (195-210) | 405 (401-426) | 553 (549-566) |
| Arc | **301** (292-303) | **651** (410-655) | **906** (894-912) |
| data | 218 (179-256) | 533 (412-622) | 907 (755-930) |
| auto, before the fix (chose data) | 212 (180-295) / 197 (165-250) | 593 (568-601) / 607 (606-654) | 904 (891-913) / 902 (888-939) |

| SmolLM2-1.7B | c1 | c4 | c16 |
|---|---|---|---|
| CPU | 12.8 (12.6-12.9) | 18.5 (18.4-18.8) | 16.5 (16.5-16.7) |
| NPU | 27.1 (26.3-27.2) | 49.3 (49.2-49.3) | 60.7 (60.1-60.9) |
| Arc | **57.5** (53.2-58.2) | **108.6** (107.5-117.3) | **139.2** (136.5-139.4) |
| data | 56.2 (51.4-57.1) | 105.4 (102.4-108.2) | 131.7 (129.2-134.2) |
| auto (chose the Arc alone) | 56.4 / 52.2 | 108.0 / 97.9 | 126.1 / 139.7 |

| Qwen3-0.6B | c1 | c4 | c16 |
|---|---|---|---|
| CPU | 35.0 (34.6-37.5) | 53.1 (52.5-55.4) | 47.9 (47.3-50.3) |
| NPU | refused | refused | refused |
| Arc | **125.8** (115.4-130.0) | 199.5 (195.0-245.2) | **325.7** (324.3-327.0) |
| data | 89.9 (87.2-127.3) | 225.1 (189.6-244.8) | 316.3 (305.2-319.1) |
| auto (chose the Arc alone) | 123.5 / 124.3 | 233.3 / 205.8 | 321.7 / 324.1 |

The Arc alone is the best device for every model at every level. At c4 the rounds spread widely
for every arm alike (Qwen3-0.6B's Arc 195-245, auto's 198-246), so the c4 medians order the arms
by noise; at c1 and c16 the A/A pairs agree within 8%. Data mode never beats the Arc alone by
more than that spread; it loses badly at c1 on SmolLM2-135M and Qwen3-0.6B. The NPU mixes lose
too: its own arm (NPU prompts beside CPU decode) is 0.4-0.6x the Arc, and with the Arc it was
measured to lose in December (the contention report: each slows the other 5-46% through the
shared memory and power budget, and the built mix served 0.68-1.06x the Arc alone).

## The bug: auto chose data where data serves slower

For SmolLM2-135M auto's startup probe read data mode 36% faster than the Arc alone at 16 requests
(decode steps: the Arc 2.7 ms at 1 row and 9.4 ms at 16, the CPU 2.7 and 10.3, slowed 1.05-1.30x
by each other), over the 13% bar, and auto took data on 16 of 18 fresh starts. Served, data was
32% below the Arc alone at one request, 7% below at four and a tie at sixteen. Two more runs
ruled out the obvious suspects:

- A decode-heavy mix (prompts of 16-32 tokens, 256 out), the case the decode probe models: at c16
  the Arc alone 1382-1428 tok/s, data 1109-1359, auto (data) 1271-1389. Data never beat the Arc.
- The probe's 0.5 s window for "both at once": over 0.5, 1, 2, 3 and 5 s, three starts each, the
  drags read GPU x1.07-1.63 and CPU x1.13-1.42. The 3 and 5 s windows read a little more drag
  (CPU x1.20-1.42, GPU x1.26-1.57) than the 0.5 s one (CPU x1.17-1.42, GPU x1.10-1.40), and the
  starts of one window spread as widely as the windows differ. With the 5 s drags the decode
  estimate falls to +6% to +21%, over the bar in one start of three: a longer window would make
  the choice noisier, not right, and the served data at 5 s (two rounds, decode-heavy, c16 1390
  and 1499) still only matched the Arc alone.

The cause is prompts. Data mode serves each request on one device, prompt and decode, and the
CPU reads this model's prompt rows at 0.69 ms each (TTFT against prompt length at c1) against
the Arc's 0.05 ms: a 400-token prompt routed to the CPU waits about 280 ms where the Arc takes
20. The route trace of a served run showed the fourth concurrent request waking the CPU's route,
and every CPU-routed request paying that rate, while the CPU's steps slowed the Arc's 1.2-1.8x.
The probe timed decode steps only, so it never saw the prompt cost.

## The fix

When the decode rounds choose data, the probe now also times one prompt step of up to 64 rows
of one sequence on each device, alone and with both at once, and keeps data only when the two
prompt rates together, each slowed by its measured drag, beat the device alone by the same 13%
bar. A request's time on a device is its prompt rows at that device's prompt rate plus its
tokens at its decode rate, so data's gain over a device lies close to or between its
decode-only and prompt-only gains whatever the mix of prompt and output lengths; a server does
not know the mix at start, so data must win both. (In a model of random device pairs that pass
both tests at 13%, data kept at least 11.9% at every mix.) The prompt steps' drags are measured,
not taken from decode: with the decode drags (GPU x1.01 in one start) one of ten starts passed;
with the prompt steps' own drags (GPU x1.16-1.35, CPU x1.23-1.41) none did.

SmolLM2-135M, fresh probes (`--placement-reprobe`), every start of these runs:

| | data | the Arc alone | prompt test, data over the Arc |
|---|---|---|---|
| master | 16 | 2 (decode +10.5% and +12.2%, under the bar) | (not run) |
| fix | 0 | 13 (2 already on decode) | -9.7% to -0.4% (needs +13%) |

Served, the same rounds and rotation as above (A: master's auto, which chose data in all three
rounds; B: the fix's auto, the Arc alone in all three; S: the Arc alone):

| SmolLM2-135M, tok/s (median, range) | c1 | c4 | c16 |
|---|---|---|---|
| master auto | 281 (222-283) | 632 (424-686) | 934 (629-973) |
| fix auto | **314** (301-317) | **674** (427-701) | **1003** (987-1019) |
| Arc alone | 300 (291-311) | 639 (420-670) | 999 (973-1019) |

The fix's auto serves like the Arc alone at every level; master's falls below it in the rounds
where its CPU route took requests (c1 round 0, c16 round 2). SmolLM2-1.7B and Qwen3-0.6B: auto
chose the Arc alone before the fix and still does; served within the A/A of the Arc alone (1.7B
c16 130.9 against 132.7, Qwen3-0.6B c16 311.8 against 325.3, ranges overlapping).

### Where data mode wins today

On arnold (Intel UHD 630 beside an i7-8850H, Linux, a shared host at load 18-39), three fresh
probes per model at `--parallel 16`: master chose data on 7 of 9 starts, the fix on 6 of 9. Every
start of the fix that passed the decode test passed the prompt test, by +92% to +337% over the
CPU alone (the UHD reads prompts 1.05-3.4x faster than that CPU); the one difference (Qwen3-0.6B,
a start that read data +10.6% on decode, under the bar) fell before the prompt test. The fix takes
no data pick away there. The CPU-only c7i has no GPU, so auto never probes data there.

### Steadier?

The ROADMAP's open item (3.18, 2026-11-21) is a decision that moves with probe noise. On wini's
SmolLM2-135M master's decision moved between data and the Arc (16 of 18 data); the fix's did not
move in thirteen starts, because the prompt test reads data -10% to 0% over the Arc against a 13%
bar (with the decode probe's drags instead of measured ones it read -10% to +15%, and one start
in ten passed). Where both devices
are close on decode and prompts alike the decision can still flip on noise; the fix does not
change the decode test's spread (arnold's Qwen3-0.6B read +10.6% to +37% over three starts).

## The answer

On wini, for SmolLM2-135M, SmolLM2-1.7B and Qwen3-0.6B, no mix of the CPU, the Arc and the NPU
beats the Arc alone: data mode (the Arc and the CPU) ties it at best and loses at light load, the
NPU's arm reaches 0.4-0.6x of it, and the Arc and the NPU together lose to the Arc alone through
contention and are refused. With the fix, `--placement auto` picks the Arc alone for all three,
within the A/A of the best single device at c1, c4 and c16.

Not covered: data mode's admission (pick_route) still weighs decode rates alone when it wakes an
idle route, so a server run with `--placement data` on such a host still pays the CPU's prompt
rate for the requests it routes there (proposed row). Models larger than 1.7B were not run here
(the Arc's 16 GB share and the NPU's graph RAM bound them; the brief asked for the largest that
fits up to Qwen3-0.6B's class).
