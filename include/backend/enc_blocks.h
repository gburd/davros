#ifndef DAVROS_BACKEND_ENC_BLOCKS_H
#define DAVROS_BACKEND_ENC_BLOCKS_H

/*
 * backend/enc_blocks: the query blocks of a device encoder step's attention
 * (row 3-54), header-only because modules link nothing of davros. A block
 * is up to qb rows of one sequence, starting at the sequence's first row or
 * qb rows after the previous block, as the CPU's enc_scratch() cuts them.
 * A row's blocks, and so the key tiles its online softmax walks, are then
 * the same whatever other sequences share the step: a reply equals the
 * request alone. A block that spans two sequences (the earlier per-step
 * cut, row i at block i / qb) walks the union of their key ranges, and
 * its rows' sums depend on where their sequence starts in the step.
 */

/* Writes the first row of each block of the n rows (each row's sequence
 * ending at hi[r], as DvEncStep has it) to blk, at most n entries, and
 * returns their count, or -1 when a row's hi is not in (r, n]. */
static inline int dv_enc_blocks(const int *hi, int n, int qb, int *blk) {
    int nb = 0;
    for (int r = 0; r < n; nb++) {
        if (hi[r] <= r || hi[r] > n) return -1;
        blk[nb] = r;
        r = hi[r] - r < qb ? hi[r] : r + qb;
    }
    return nb;
}

#endif
