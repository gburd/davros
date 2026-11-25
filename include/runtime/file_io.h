#ifndef DAVROS_RUNTIME_FILE_IO_H
#define DAVROS_RUNTIME_FILE_IO_H

/*
 * runtime/file_io — whole-file reads and atomic replaces through libxtc
 * (xtc_fs for the namespace, xtc_aio for the data; ROADMAP 2.12).
 *
 * On a proc each read, write and sync parks the fiber (natively on an
 * io_uring loop, through the blocking pool on epoll) and the loop runs
 * other procs meanwhile; off a loop the calls run inline. Not for files
 * larger than the caller's cap: the whole file is read into memory.
 */

#include <stddef.h>

/* Reads path into a malloc'd, NUL-terminated *out (*len bytes, the NUL
 * not counted; len may be NULL). Returns 0; 1 when path does not exist
 * (*out NULL); -1 for a directory, a file over max_bytes, a read error or
 * a file that changed size while it was read. */
int davros_file_read(const char *path, size_t max_bytes, char **out, size_t *len);

/* Same, from an open fd (the caller closes it). Returns 0 or -1. */
int davros_file_read_fd(int fd, size_t max_bytes, char **out, size_t *len);

/* Replaces path with data[0..len): a temp file of its own beside it
 * (mkstemp, mode 0600), written and fdatasync'ed, then renamed over path,
 * and path's directory fsync'ed (POSIX), so a reader sees the old file or
 * the new one whole, a crash leaves one of them, and after a power loss
 * the rename holds. Returns 0, or -1 with the temp file removed. */
int davros_file_replace(const char *path, const void *data, size_t len);

/* Creates path's missing parent directories, mode 0700 on POSIX (they may
 * hold an API key); '/' and, on Windows, '\\' separate the parts. Errors
 * are ignored: a later open of path reports a directory that could not be
 * made. */
void davros_mkdir_parents(const char *path);

/* Makes a rename into path's directory durable (fsyncs path's parent
 * directory; POSIX only, a no-op elsewhere). 0, or -1 when the directory
 * could not be opened or synced; callers treat -1 as weaker durability,
 * not as a failed write. */
int davros_sync_parent(const char *path);

#endif /* DAVROS_RUNTIME_FILE_IO_H */
