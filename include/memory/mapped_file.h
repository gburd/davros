#ifndef TN_MAPPED_FILE_H
#define TN_MAPPED_FILE_H

#include "core/error.h"
#include <stddef.h>

typedef struct {
    void  *data;    /* pointer to mapped region */
    size_t size;    /* file size in bytes */
#ifdef _WIN32
    void  *handle;  /* Windows HANDLE (pointer-sized, avoids truncation on x64) */
#else
    int    fd;      /* POSIX file descriptor */
#endif
} MappedFile;

/**
 * Memory-map a file read-only. Uses mmap (POSIX) or MapViewOfFile (Windows).
 * On success, mf->data and mf->size are set.
 */
TernaryError mapped_file_open(MappedFile *mf, const char *path);

/**
 * Drop the resident pages of a sub-range of a read-only mapping whose bytes
 * have been converted into an engine-owned buffer (I2_S repack, embedding
 * conversion). The mapping stays valid — a later read refaults from the file —
 * so this only lowers RSS (the file is mapped with MAP_POPULATE). Partial pages
 * at either end are kept. Linux, FreeBSD, illumos and Windows (where the
 * pages leave the working set and stay in the system's file cache);
 * elsewhere (macOS) the pages stay until the system trims them, and the
 * call only keeps a later mapped_file_read_in from reading the range in.
 */
void mapped_file_release(const void *p, size_t n);

/** Whether mapped_file_release gives the pages back here (the list above). */
int mapped_file_release_drops(void);

#if defined(_WIN32)
/** The prefetch requests mapped_file_read_in() has made: one for each run
 * of chunks that were not released, 256 MiB at most (tests). */
long long mapped_file_prefetch_calls(void);
#endif

/**
 * The unit in which the OS reads a populated mapping's pages back after an
 * eviction, and so holds them resident: 2 MiB on Linux, where
 * mapped_file_open asks for huge pages (MADV_HUGEPAGE) and the page cache
 * reads such a mapping in 2 MiB folios whatever the THP setting; the page
 * size elsewhere. A tensor read each token keeps that much of the file
 * resident around each of its ends (row 5-177: Gemma 4 31B's 3.9 GiB read
 * set held 4.2 GiB).
 */
size_t mapped_file_granule(void);

/**
 * The offset in its file of byte p of a mapping mapped_file_open made, or -1
 * when p is in none (or the platform keeps no table of them: only Linux
 * does). The OS aligns its read granule to file offsets, not addresses.
 */
long long mapped_file_offset(const void *p);

/**
 * Ask the OS to start reading [p, p + n) of a mapping in now (MoE experts
 * picked by the router, before the FFN touches them). A hint: it may do
 * nothing, and the bytes read the same either way.
 *
 * A no-op while mapped_file_hints_wanted() says no: the madvise costs about
 * 120 us of kernel time per MoE layer even when every page is resident.
 */
void mapped_file_willneed(const void *p, size_t n);

/**
 * Whether the mapped files are kept in memory and fit there: 1 once every
 * mapping opened so far is one the process reads in whole (Linux: at open;
 * elsewhere: mapped_file_read_in, which start-up calls once it has sized
 * what it sizes from the free memory; mapped_file_set_populate)
 * and the open mappings were at most 90% of the memory the process could
 * take at the first open (xtc_mem_avail; DAVROS_TEST_FREE_RAM, in bytes,
 * stands in for it). 0 before any mapping, and from the first mapping that
 * failed either test, or the first mapped_file_fault_check that saw pages
 * read from disk, on: that answer holds for the rest of the process. The
 * loader asks this before it turns file pages into copies of its own (the
 * Q8_0 16-row form, the Q4_K x8 experts). Any thread.
 */
int mapped_file_resident(void);

/**
 * Whether mapped_file_willneed asks the OS for anything: no while the
 * mapped files are resident (mapped_file_resident()) and read in, where the
 * call would cost kernel time in every MoE layer for pages already in
 * memory. Yes while a mapping still waits for mapped_file_read_in. Any
 * thread.
 */
int mapped_file_hints_wanted(void);

/**
 * Reads in the mappings that fit and were opened with populate on, where
 * the open could not (no MAP_POPULATE: FreeBSD, illumos, macOS, Windows):
 * a byte of each page, except what mapped_file_release gave back since.
 * NB: call it only after the last start-up step that sizes something from
 * the free memory (the KV cache, the server's pools, a placement): on those
 * systems the free count stops counting a file's pages once they are read.
 * Without the call the pages come in at their first use and the per-layer
 * hints stay on. Nothing to do on Linux. Any thread; calls may repeat or
 * overlap (a mapping one call is reading is left to that call), and a
 * mapping may be closed meanwhile: its close waits until the read has
 * stopped, at most a megabyte later.
 */
#if defined(__linux__)
static inline void mapped_file_read_in(void) {}
#else
void mapped_file_read_in(void);
#endif

/**
 * The bytes mapped_file_read_in() has still to read: the mappings left for
 * it, less the 64 KiB chunks mapped_file_release gave back since. Windows's
 * and illumos's free counts hold these bytes until they are read, so the KV
 * sizer leaves them out of its room (kv_strategy.c). A mapping a read-in is
 * reading counts whole until that read ends. 0 on Linux, where the open
 * reads the file in.
 */
#if defined(__linux__)
static inline long long mapped_file_pending_bytes(void) { return 0; }
#else
long long mapped_file_pending_bytes(void);
#endif

/**
 * Of the bytes mapped_file_read_in() has still to read
 * (mapped_file_pending_bytes), those that are in nobody's memory: the
 * read-in will take that many free pages. FreeBSD only (0 elsewhere): a
 * mapping's pages in memory are read from kern.proc.vmmap the first time
 * this is asked after its open (30 ms for a 7.7 GiB file in memory) and
 * that answer is kept until the read-in has run. -1 when the kernel gives
 * no answer for a waiting mapping.
 */
#if defined(__linux__)
static inline long long mapped_file_absent_bytes(void) { return 0; }
#else
long long mapped_file_absent_bytes(void);
#endif

/**
 * The bytes of the open mapped files that are in this process's memory and
 * in no part of FreeBSD's free count: the pages a file had in memory when
 * it was opened, which the open made active so that the page daemon does
 * not free them under start-up's writes. tn_get_host_free_ram() and
 * kv_mapped_cap() add them back. They leave when their range is released
 * (mapped_file_release) or the mapping closed. 0 for a file opened with
 * populate off or one that does not fit. FreeBSD only: no other platform
 * compiles a call.
 */
#if defined(__FreeBSD__)
long long mapped_file_held_bytes(void);
#endif

/**
 * Counts the held bytes (mapped_file_held_bytes) of the mappings already
 * read in again and makes their pages active: the page daemon makes an idle
 * server's pages inactive in time, and the free count then has them twice.
 * NB: call it once for a model, before anything is sized for it from the
 * free memory (src_model_open does), and on no request's path: it walks
 * every model in memory (0.2 s for 7.7 GiB) and holds up opens and closes
 * meanwhile. FreeBSD only; nothing to do elsewhere. Any thread.
 */
#if defined(__FreeBSD__)
void mapped_file_recount_held(void);
#else
static inline void mapped_file_recount_held(void) {}
#endif

/**
 * Call once per forward pass (the MoE FFN does, at its first MoE layer).
 * While hints are off, 64 or more major page faults (getrusage ru_majflt:
 * pages read from disk) in each of two passes in a row turn them on for
 * good and log it once: memory taken after load evicts the model's pages
 * pass after pass, where a one-time burst (pages evicted while a GPU part
 * loaded, read back once) does not. Faults in any file count (a
 * --kv-disk-dir page read back too): a false alarm costs only the hints.
 * The first call only takes the count. Any thread; a no-op once hints are
 * on, and on Windows. On illumos it can never fire for a model on ZFS,
 * whose faults the system does not count: there, as on Windows, a resident
 * model that is evicted later stays without hints.
 */
void mapped_file_fault_check(void);

/**
 * Keeps the bytes of [p, p + n) of a read-only mapping in RAM for good: the
 * whole pages around the range are copied into anonymous memory moved over
 * the mapping at the same address (Linux mremap), so the kernel can no
 * longer drop them under memory pressure and fault them back from the file.
 * Pointers into the range stay valid. NB: mapped_file_release must not be
 * called on the range afterwards (it would zero the pages). Returns 1 when
 * the pages were moved, 0 when the platform cannot or it failed (the range
 * stays mapped from the file, with the same bytes).
 */
int mapped_file_make_resident(const void *p, size_t n);

/**
 * Whether later mapped_file_open calls mark the whole file to be read in
 * (the default: Linux by MAP_POPULATE at open whatever the file's size;
 * FreeBSD, illumos, macOS and Windows by mapped_file_read_in, for a file
 * that fits in 90% of the room) or leave each page to its first
 * touch. A mapping opened with it off keeps mapped_file_willneed asking for
 * the rest of the process. --expert-stream turns it off around the streamed
 * model's load and back on after it: that model's routed experts are read
 * into the expert cache, not through the mapping, and a model larger than
 * RAM must not be read in whole. Process-wide: no other thread may open a
 * file meanwhile.
 */
void mapped_file_set_populate(int on);

/**
 * Unmap and close the file. Safe to call on a zeroed MappedFile.
 */
void mapped_file_close(MappedFile *mf);

#endif /* TN_MAPPED_FILE_H */
