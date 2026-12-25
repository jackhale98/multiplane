// Multifrontal sparse LU for finite element systems, for WebAssembly. MIT licence, part of Multiplane.
// Small and self-contained: 128-bit SIMD kernels, optional threads on shared memory, no libc.
//
//   order(n, ptr, ind, x, y, late, perm)   nested dissection from node positions; `late` marks unknowns without a diagonal
//   analyse(n, ptr, ind, perm)   pattern and fill-reducing order (new -> old) of a CSR matrix with a symmetric pattern
//   factor(val)                  scale, factorise. Pivots are chosen inside each front; hopeless ones are nudged
//   solve(val, b, x, tol, max)   GMRES on the given values with the last factors as preconditioner; returns iterations
//
// Independent branches of the elimination tree go to different threads. Near the root, where few large fronts are left,
// all threads share the dense work of one front.
#include <stdint.h>
typedef double f64; typedef int32_t i32; typedef int64_t i64; typedef uint32_t u32;
typedef double v2 __attribute__((vector_size(16), aligned(8)));
#define EXPORT __attribute__((visibility("default")))
#define MAXT 16
#define NB 32
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
static inline f64 absd(f64 a) { return __builtin_fabs(a); }
static inline v2 splat(f64 a) { return (v2){a, a}; }
static inline v2 ld(const f64 *p) { return *(const v2 *)p; }
static inline void st(f64 *p, v2 v) { *(v2 *)p = v; }
#define MADD(a, b, c) ((a) * (b) + (c))
#define NMADD(a, b, c) ((c) - (a) * (b))

// ---------------------------------------------------------------- memory: one arena, reset by analyse()
#ifdef __wasm__
extern unsigned char __heap_base; static uintptr_t top;
static int oom;
static void *grab(i64 bytes) {
  uintptr_t p = (top + 63) & ~(uintptr_t)63; i64 end = (i64)p + bytes; if (bytes < 0 || end > 0xfff00000LL) { oom = 1; return 0; }
  i64 have = (i64)__builtin_wasm_memory_size(0) << 16; if (end > have) { i64 need = (end - have + 65535) >> 16, more = MAX(need, 256); if (__builtin_wasm_memory_grow(0, more) == (unsigned long)-1 && __builtin_wasm_memory_grow(0, need) == (unsigned long)-1) { oom = 1; return 0; } }
  top = (uintptr_t)end; return (void *)p;
}
#else
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
static char *pool0; static i64 top; static int oom;
static void *grab(i64 bytes) { if (!pool0) pool0 = mmap(0, 1LL << 36, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); top = (top + 63) & ~63LL; void *p = pool0 + top; top += bytes; return p; }
#endif
static inline void zero(f64 *p, i64 n) { i64 i = 0; v2 z = splat(0); for (; i + 4 <= n; i += 4) { st(p + i, z); st(p + i + 2, z); } for (; i < n; i++) p[i] = 0; }
static inline void copy(f64 *d, const f64 *s, i64 n) { i64 i = 0; for (; i + 4 <= n; i += 4) { v2 a = ld(s + i), b = ld(s + i + 2); st(d + i, a); st(d + i + 2, b); } for (; i < n; i++) d[i] = s[i]; }
#define NEW(T, n) ((T *)grab((i64)(n) * (i64)sizeof(T)))

// ---------------------------------------------------------------- threads: fork, join, shared counter
typedef void (*job_t)(i32 tid);
static i32 nthreads = 1, active = 1; static volatile i32 gen, left; static job_t volatile work; static volatile i32 ticket;
#ifdef THREADS
static inline i32 take(volatile i32 *p, i32 d) { return __atomic_fetch_add(p, d, __ATOMIC_SEQ_CST); }
#ifdef __wasm__
static void nap(volatile i32 *p, i32 v) { __builtin_wasm_memory_atomic_wait32((int *)p, v, -1); }
static void wake(volatile i32 *p) { __builtin_wasm_memory_atomic_notify((int *)p, 0x7fffffff); }
#else
#include <pthread.h>
#include <sched.h>
static void nap(volatile i32 *p, i32 v) { (void)p; (void)v; sched_yield(); }
static void wake(volatile i32 *p) { (void)p; }
#endif
EXPORT i32 turn(void) { return gen; }
EXPORT void helper(i32 tid, i32 seen) {      // seen: turn() when this helper was called in, so it can't join work that is already over
  for (;;) { i32 g, spin = 0; while ((g = __atomic_load_n(&gen, __ATOMIC_SEQ_CST)) == seen) if (++spin > 20000) nap(&gen, seen); seen = g; if (tid < active) work(tid); if (take(&left, -1) == 1) wake(&left); }
}
static void par(job_t f) {
  if (active == 1) { f(0); return; } work = f; __atomic_store_n(&left, nthreads - 1, __ATOMIC_SEQ_CST); take(&gen, 1); wake(&gen); f(0);
  i32 spin = 0, l; while ((l = __atomic_load_n(&left, __ATOMIC_SEQ_CST)) > 0) if (++spin > 20000) nap(&left, l);
}
#else
static inline i32 take(volatile i32 *p, i32 d) { i32 v = *p; *p = v + d; return v; }
static void par(job_t f) { f(0); }
#endif
EXPORT void threads(i32 have, i32 use) { nthreads = MAX(1, MIN(have, MAXT)); active = MAX(1, MIN(use, nthreads)); }

// ---------------------------------------------------------------- dense kernels
// C (4 x 4, column major) -= A B, with A packed four rows and B four columns at a time
static inline void kernel(i32 k, const f64 *a, const f64 *b, f64 *c, i32 ldc) {
  v2 z = splat(0), c00 = z, c10 = z, c01 = z, c11 = z, c02 = z, c12 = z, c03 = z, c13 = z;
  for (i32 p = 0; p < k; p++, a += 4, b += 4) { v2 x = ld(a), y = ld(a + 2), s; s = splat(b[0]); c00 = MADD(x, s, c00); c10 = MADD(y, s, c10); s = splat(b[1]); c01 = MADD(x, s, c01); c11 = MADD(y, s, c11); s = splat(b[2]); c02 = MADD(x, s, c02); c12 = MADD(y, s, c12); s = splat(b[3]); c03 = MADD(x, s, c03); c13 = MADD(y, s, c13); }
  st(c, ld(c) - c00); st(c + 2, ld(c + 2) - c10); c += ldc; st(c, ld(c) - c01); st(c + 2, ld(c + 2) - c11); c += ldc; st(c, ld(c) - c02); st(c + 2, ld(c + 2) - c12); c += ldc; st(c, ld(c) - c03); st(c + 2, ld(c + 2) - c13);
}
static void pack(i32 m, i32 k, const f64 *a, i32 lda, f64 *p) { for (i32 i = 0; i < m; i += 4) { i32 h = MIN(4, m - i); for (i32 j = 0; j < k; j++, p += 4) { const f64 *q = a + i + (i64)j * lda; for (i32 r = 0; r < 4; r++) p[r] = r < h ? q[r] : 0; } } }

// LU of the first npiv columns and rows of an m x m front. Rows may only be swapped among the pivot rows.
static struct { f64 *f; i32 m, j, w, npiv, *piv; f64 *pk; } D;      // the front that threads share
static i64 nudged;
static i32 panel(f64 *f, i32 m, i32 j0, i32 w, i32 npiv, i32 *piv) {
  i32 bad = 0; for (i32 j = j0; j < j0 + w; j++) {
    f64 *c = f + (i64)j * m; i32 at = j; f64 best = absd(c[j]), d = best; for (i32 i = j + 1; i < npiv; i++) if (absd(c[i]) > best) { best = absd(c[i]); at = i; } if (d >= .05 * best && d > 0) at = j; piv[j] = at;
    if (at != j) for (i32 q = j0; q < j0 + w; q++) { f64 *r = f + (i64)q * m, t = r[j]; r[j] = r[at]; r[at] = t; }
    if (!(absd(c[j]) > 1e-9)) { c[j] = c[j] > 0 ? 1e-8 : -1e-8; bad++; } f64 inv = 1 / c[j]; for (i32 i = j + 1; i < m; i++) c[i] *= inv;
    for (i32 q = j + 1; q < j0 + w; q++) { f64 *r = f + (i64)q * m, t = r[j]; if (t == 0) continue; v2 s = splat(t); i32 i = j + 1; for (; i + 4 <= m; i += 4) { st(r + i, NMADD(ld(c + i), s, ld(r + i))); st(r + i + 2, NMADD(ld(c + i + 2), s, ld(r + i + 2))); } for (; i < m; i++) r[i] -= t * c[i]; }
  } return bad;
}
static void trail(f64 *f, i32 m, i32 j0, i32 w, const i32 *piv, const f64 *pk, i32 from, i32 to) {     // swap, solve and update columns from..to
  f64 b[NB * 4 + 4]; i32 below = m - j0 - w; for (i32 q = from; q < to; q += 4) {
    i32 h = MIN(4, to - q); for (i32 e = 0; e < h; e++) { f64 *c = f + (i64)(q + e) * m; for (i32 j = j0; j < j0 + w; j++) if (piv[j] != j) { f64 t = c[j]; c[j] = c[piv[j]]; c[piv[j]] = t; } }
    for (i32 i = 0; i < w; i++) for (i32 e = 0; e < 4; e++) b[4 * i + e] = e < h ? f[j0 + i + (i64)(q + e) * m] : 0;
    for (i32 i = 0; i < w; i++) { v2 x = ld(b + 4 * i), y = ld(b + 4 * i + 2); const f64 *l = f + j0 + (i64)(j0 + i) * m; for (i32 r = i + 1; r < w; r++) { v2 s = splat(l[r]); st(b + 4 * r, NMADD(s, x, ld(b + 4 * r))); st(b + 4 * r + 2, NMADD(s, y, ld(b + 4 * r + 2))); } }
    for (i32 e = 0; e < h; e++) for (i32 i = 0; i < w; i++) f[j0 + i + (i64)(q + e) * m] = b[4 * i + e];
    f64 *c = f + j0 + w + (i64)q * m; const f64 *a = pk; i32 i = 0; if (h == 4) for (; i + 4 <= below; i += 4, a += 4 * w) kernel(w, a, b, c + i, m);
    for (; i < below; i += 4, a += 4 * w) { f64 t[16]; for (i32 r = 0; r < 16; r++) t[r] = 0; kernel(w, a, b, t, 4); i32 v = MIN(4, below - i); for (i32 e = 0; e < h; e++) for (i32 r = 0; r < v; r++) c[i + r + (i64)e * m] += t[r + 4 * e]; }
  }
}
#define CHUNK 16
static void trail_job(i32 tid) { (void)tid; i32 s = D.j + D.w, n = D.m - s; for (;;) { i32 c = take(&ticket, CHUNK); if (c >= n) return; trail(D.f, D.m, D.j, D.w, D.piv, D.pk, s + c, s + MIN(n, c + CHUNK)); } }
static i32 dense(f64 *f, i32 m, i32 npiv, i32 *piv, f64 *pk, i32 share) {
  i32 bad = 0; for (i32 j = 0; j < npiv; j += NB) {
    i32 w = MIN(NB, npiv - j); bad += panel(f, m, j, w, npiv, piv); for (i32 q = 0; q < j; q++) { f64 *c = f + (i64)q * m; for (i32 r = j; r < j + w; r++) if (piv[r] != r) { f64 t = c[r]; c[r] = c[piv[r]]; c[piv[r]] = t; } }
    i32 s = j + w; if (s >= m) break; pack(m - s, w, f + s + (i64)j * m, m, pk);
    if (share && (i64)(m - s) * (m - s) * w > 60000) { D.f = f; D.m = m; D.j = j; D.w = w; D.piv = piv; D.pk = pk; ticket = 0; par(trail_job); } else trail(f, m, j, w, piv, pk, s, m);
  } return bad;
}

// ---------------------------------------------------------------- ordering
// Nested dissection. Every cut tries four directions and all positions near the middle, takes the one that severs the
// fewest unknowns, then keeps only a smallest set of unknowns that touches every severed link (Koenig's theorem).
#define BINS 128
static i32 *oS, *oB, *oP, *oI, *mL, *mR, *vis, visn;
static i32 grow(i32 v) {      // augmenting path from v on the left side
  for (i32 e = oP[v]; e < oP[v + 1]; e++) { i32 u = oI[e]; if (oS[u] != 2 || vis[u] == visn) continue; vis[u] = visn; if (mR[u] < 0 || grow(mR[u])) { mR[u] = v; mL[v] = u; return 1; } } return 0;
}
static void reach(i32 v) { for (i32 e = oP[v]; e < oP[v + 1]; e++) { i32 u = oI[e]; if (oS[u] != 2 || vis[u] == visn) continue; vis[u] = visn; i32 w = mR[u]; if (w >= 0 && vis[w] != visn) { vis[w] = visn; reach(w); } } }
EXPORT i32 order(i32 n, const i32 *ptr, const i32 *ind, const f64 *x, const f64 *y, const unsigned char *late, i32 *perm) {
  oP = (i32 *)ptr; oI = (i32 *)ind; oS = NEW(i32, n); oB = NEW(i32, n); mL = NEW(i32, n); mR = NEW(i32, n); vis = NEW(i32, n); i32 *a = NEW(i32, n), *t = NEW(i32, n), (*st0)[2] = grab(sizeof(i32) * 2 * 4096); if (oom) return -1; visn = 0;
  for (i32 i = 0; i < n; i++) { a[i] = i; oS[i] = 0; mL[i] = mR[i] = -1; vis[i] = 0; } i32 k = 0; st0[k][0] = 0; st0[k++][1] = n;
  while (k) {
    i32 lo = st0[--k][0], hi = st0[k][1], m = hi - lo; if (m <= 48) { i32 w = 0; for (i32 f = 0; f < 2; f++) for (i32 i = lo; i < hi; i++) if (!!late[a[i]] == f) t[w++] = a[i]; for (i32 i = 0; i < m; i++) perm[lo + i] = t[i]; continue; }
    f64 x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300; for (i32 i = lo; i < hi; i++) { i32 v = a[i]; oS[v] = 1; x0 = MIN(x0, x[v]); x1 = MAX(x1, x[v]); y0 = MIN(y0, y[v]); y1 = MAX(y1, y[v]); } f64 sz = MAX(x1 - x0, y1 - y0); if (!(sz > 0)) sz = 1;
    f64 best = 1e300, bo = 0, bs = 0; i32 bd = 0, bc = 0, bl = 0; static const f64 dir[4][2] = {{1, 0}, {0, 1}, {.7071, .7071}, {.7071, -.7071}};
    for (i32 d = 0; d < 4; d++) {
      f64 p0 = 1e300, p1 = -1e300; for (i32 i = lo; i < hi; i++) { f64 q = x[a[i]] * dir[d][0] + y[a[i]] * dir[d][1]; p0 = MIN(p0, q); p1 = MAX(p1, q); } if (!(p1 - p0 > 1e-9 * sz)) continue;
      // equal-count bins: a fine histogram gives cut positions that follow the mesh density
      static i32 h[4096], cl[BINS + 2], cr[BINS + 2], cn[BINS + 2]; for (i32 i = 0; i < 4096; i++) h[i] = 0; f64 sc = 4095.99 / (p1 - p0); for (i32 i = lo; i < hi; i++) h[(i32)((x[a[i]] * dir[d][0] + y[a[i]] * dir[d][1] - p0) * sc)]++;
      { i32 c = 0; for (i32 i = 0; i < 4096; i++) { i32 q = h[i]; h[i] = (i32)((i64)(c + q / 2) * BINS / m); if (h[i] >= BINS) h[i] = BINS - 1; c += q; } } for (i32 i = 0; i < BINS + 2; i++) cl[i] = cr[i] = cn[i] = 0;
      for (i32 i = lo; i < hi; i++) { i32 v = a[i]; oB[v] = h[(i32)((x[v] * dir[d][0] + y[v] * dir[d][1] - p0) * sc)]; cn[oB[v] + 1]++; }
      for (i32 i = lo; i < hi; i++) { i32 v = a[i], b = oB[v], l = b, g = b; for (i32 e = ptr[v]; e < ptr[v + 1]; e++) { i32 u = ind[e]; if (oS[u] != 1) continue; i32 c = oB[u]; if (c < l) l = c; if (c > g) g = c; } if (l < b) { cr[l + 1]++; cr[b + 1]--; } if (g > b) { cl[b + 1]++; cl[g + 1]--; } }
      i32 r = 0, l = 0, c = 0; for (i32 b = 1; b < BINS; b++) { c += cn[b]; r += cr[b]; l += cl[b]; f64 q = (f64)c / m; if (q < .3 || q > .7) continue; f64 u = 2 * q - 1, z = (MIN(r, l) + 2) * (1 + 1.5 * u * u); if (z < best) { best = z; bd = d; bc = b; bo = p0; bs = sc; bl = c; } }
      if (bd == d && best < 1e299) for (i32 i = lo; i < hi; i++) mL[a[i]] = oB[a[i]];      // keep the winning bins; mL is free until the matching
    } (void)bo; (void)bs; (void)bl;
    if (best > 1e299) { for (i32 i = lo; i < hi; i++) { perm[i] = a[i]; oS[a[i]] = 0; mL[a[i]] = -1; } continue; }
    for (i32 i = lo; i < hi; i++) oB[a[i]] = mL[a[i]] >= bc ? 2 : 1; for (i32 i = lo; i < hi; i++) { i32 v = a[i]; oS[v] = oB[v]; mL[v] = mR[v] = -1; }
    i32 q = 0; for (i32 i = lo; i < hi; i++) { i32 v = a[i]; if (oS[v] != 1) continue; for (i32 e = ptr[v]; e < ptr[v + 1]; e++) if (oS[ind[e]] == 2) { t[q++] = v; break; } }
    for (i32 i = 0; i < q; i++) for (i32 e = ptr[t[i]]; e < ptr[t[i] + 1]; e++) { i32 u = ind[e]; if (oS[u] == 2 && mR[u] < 0) { mR[u] = t[i]; mL[t[i]] = u; break; } } for (i32 i = 0; i < q; i++) if (mL[t[i]] < 0) { visn++; grow(t[i]); }
    visn++; for (i32 i = 0; i < q; i++) if (mL[t[i]] < 0 && vis[t[i]] != visn) { vis[t[i]] = visn; reach(t[i]); }      // cover: left ones not reached, right ones reached
    i32 c1 = 0, c2 = 0, c3 = 0; for (i32 i = 0; i < q; i++) if (vis[t[i]] != visn) oB[t[i]] = 3; for (i32 i = lo; i < hi; i++) if (oS[a[i]] == 2 && vis[a[i]] == visn && mR[a[i]] >= 0) oB[a[i]] = 3; for (i32 i = lo; i < hi; i++) { i32 b = oB[a[i]]; c1 += b == 1; c2 += b == 2; c3 += b == 3; }
    { i32 p1 = 0, p2 = c1, p3 = c1 + c2; for (i32 i = lo; i < hi; i++) { i32 v = a[i], b = oB[v]; t[b == 1 ? p1++ : b == 2 ? p2++ : p3++] = v; } } for (i32 i = 0; i < m; i++) { a[lo + i] = t[i]; oS[t[i]] = 0; mL[t[i]] = mR[t[i]] = -1; } for (i32 i = hi - c3; i < hi; i++) perm[i] = a[i];
    if (k + 2 > 4095) return -1; if (c2) { st0[k][0] = lo + c1; st0[k++][1] = lo + c1 + c2; } if (c1) { st0[k][0] = lo; st0[k++][1] = lo + c1; }
  } return 0;
}

// ---------------------------------------------------------------- symbolic
static i32 N, NS, *Ptr, *Ind, *Perm, *Inv;           // Perm: new -> old
static i32 *First, *Rows, *Par, *Child, *Next; static i64 *RowP, *Lp;      // per front: first pivot, rows, tree, where its factors live
static i32 *Piv, *Ap, *Ai, *Ax;      // the matrix entries gathered by pivot column: global row or column, and where the value sits
static f64 *Lx, *Dr, *Dc, *W1, *W2, *V; static i32 VM; static f64 Flops; static i64 Fill;
static i32 *Sub, NSub, *TopL, NTop; static f64 **Cb; static f64 *Arena[MAXT], *TopA; static i64 ArenaN, TopN; static i32 *Map[MAXT]; static f64 *Pk[MAXT]; static char *InTop;
#define NPIV(s) (First[(s) + 1] - First[s])
#define NROW(s) ((i32)(RowP[(s) + 1] - RowP[s]))
static void sort(i32 *a, i32 n) {      // shell sort: lists are short
  static const i32 gap[] = {1750, 701, 301, 132, 57, 23, 10, 4, 1}; for (i32 g = 0; g < 9; g++) for (i32 h = gap[g], i = h; i < n; i++) { i32 t = a[i], j = i; for (; j >= h && a[j - h] > t; j -= h) a[j] = a[j - h]; a[j] = t; }
}
static void lower(i32 **pp, i32 **pi) {      // for every row, the columns before it (symmetric pattern, in the current order)
  i32 *p = NEW(i32, N + 2), *q; if (oom) return; for (i32 i = 0; i <= N + 1; i++) p[i] = 0; for (i32 o = 0; o < N; o++) for (i32 k = Ptr[o]; k < Ptr[o + 1]; k++) { i32 a = Inv[o], b = Inv[Ind[k]]; if (a != b) p[MAX(a, b) + 2]++; }
  for (i32 i = 0; i <= N; i++) p[i + 1] += p[i]; q = NEW(i32, p[N + 1] + 1); if (oom) return; for (i32 o = 0; o < N; o++) for (i32 k = Ptr[o]; k < Ptr[o + 1]; k++) { i32 a = Inv[o], b = Inv[Ind[k]]; if (a != b) q[p[MAX(a, b) + 1]++] = MIN(a, b); } *pp = p; *pi = q;
}
static void postorder(i32 n, const i32 *par, i32 *head, i32 *next, i32 *out) {      // head/next: child lists, kept in the given order
  i32 *stack = NEW(i32, n + 1), k = 0; if (oom) return; for (i32 r = 0; r < n; r++) if (par[r] < 0) { i32 t = 0; stack[t++] = r; while (t) { i32 v = stack[t - 1], c = head[v]; if (c >= 0) { head[v] = next[c]; stack[t++] = c; } else { out[k++] = v; t--; } } }
}
EXPORT i32 mirror(i32 n, const i32 *ptr, const i32 *ind, i32 *twin) {      // where the mirror image of every entry sits; -1 if the pattern is not symmetric
  i32 *next = NEW(i32, n); if (oom) return -1; for (i32 i = 0; i < n; i++) next[i] = ptr[i];
  for (i32 i = 0; i < n; i++) for (i32 e = ptr[i]; e < ptr[i + 1]; e++) { i32 j = ind[e], t = next[j]++; if (t >= ptr[j + 1] || ind[t] != i) return -1; twin[e] = t; } return 0;
}
EXPORT i32 analyse(i32 n, const i32 *ptr, const i32 *ind, const i32 *perm) {
  N = n; Ptr = (i32 *)ptr; Ind = (i32 *)ind; oom = 0; Perm = NEW(i32, n); Inv = NEW(i32, n); i32 *par = NEW(i32, n), *anc = NEW(i32, n), *cnt = NEW(i32, n), *mark = NEW(i32, n), *head = NEW(i32, n), *next = NEW(i32, n), *ord = NEW(i32, n), *p, *q; if (oom) return -1;
  for (i32 i = 0; i < n; i++) { Perm[i] = perm[i]; Inv[perm[i]] = i; } lower(&p, &q); if (oom) return -1;
  for (i32 i = 0; i < n; i++) { par[i] = anc[i] = -1; for (i32 k = p[i]; k < p[i + 1]; k++) { i32 j = q[k]; while (j != -1 && j < i) { i32 a = anc[j]; anc[j] = i; if (a == -1) { par[j] = i; break; } j = a; } } }
  for (i32 i = 0; i < n; i++) { cnt[i] = 1; mark[i] = -1; } for (i32 i = 0; i < n; i++) { mark[i] = i; for (i32 k = p[i]; k < p[i + 1]; k++) for (i32 j = q[k]; mark[j] != i; j = par[j]) { cnt[j]++; mark[j] = i; } }
  // join columns into fronts: chains with the same structure first, then small or nearly full children into their parents
  i32 *own = NEW(i32, n), *np = NEW(i32, n), *nr = NEW(i32, n), *fp = NEW(i32, n), *kids = NEW(i32, n); if (oom) return -1; for (i32 i = 0; i < n; i++) { kids[i] = 0; head[i] = -1; } for (i32 i = 0; i < n; i++) if (par[i] >= 0) kids[par[i]]++;
  for (i32 i = n - 1; i >= 0; i--) if (par[i] >= 0) { next[i] = head[par[i]]; head[par[i]] = i; } postorder(n, par, head, next, ord); if (oom) return -1;
  i32 ns = 0; for (i32 k = 0; k < n; k++) { i32 v = ord[k], u = k ? ord[k - 1] : -1; if (u >= 0 && par[u] == v && kids[v] == 1 && cnt[u] == cnt[v] + 1) { own[v] = own[u]; np[own[v]]++; } else { own[v] = ns; np[ns] = 1; nr[ns] = cnt[v]; ns++; } }
  for (i32 s = 0; s < ns; s++) fp[s] = -1; for (i32 i = 0; i < n; i++) if (par[i] >= 0 && own[par[i]] != own[i]) fp[own[i]] = own[par[i]];
  i32 *into = NEW(i32, ns), *h2 = NEW(i32, ns), *n2 = NEW(i32, ns); if (oom) return -1; for (i32 s = 0; s < ns; s++) { into[s] = s; h2[s] = -1; } for (i32 s = 0; s < ns; s++) if (fp[s] >= 0) { n2[s] = h2[fp[s]]; h2[fp[s]] = s; }
  i64 *zer = NEW(i64, ns); if (oom) return -1; for (i32 s = 0; s < ns; s++) zer[s] = 0;
  for (i32 s = 0; s < ns; s++) for (i32 more = 1; more;) {      // children come before parents, so theirs are final. Take the child that adds the fewest zeros
    more = 0; i32 at = -1, pre = -1, bp = -1; f64 bz = 1e30; for (i32 c = h2[s], b = -1; c >= 0; b = c, c = n2[c]) { i64 z = (i64)np[c] * (np[c] + nr[s] - nr[c]) + zer[c] + zer[s], tot = (i64)(np[c] + np[s]) * (np[c] + nr[s]); f64 r = (f64)z / (f64)tot; i32 w = np[c] + np[s]; if ((w <= 12 ? r < .6 : w <= 32 ? r < .25 : r < .06) && r < bz) { bz = r; at = c; bp = b; } } pre = bp;
    if (at >= 0) { zer[s] += zer[at] + (i64)np[at] * (np[at] + nr[s] - nr[at]); nr[s] += np[at]; np[s] += np[at]; into[at] = s; if (pre >= 0) n2[pre] = n2[at]; else h2[s] = n2[at]; for (i32 c = h2[at]; c >= 0;) { i32 e = n2[c]; fp[c] = s; n2[c] = h2[s]; h2[s] = c; c = e; } more = 1; }
  }
  // order children so that the biggest memory peak comes first, then number fronts and pivots
  i64 *peak = NEW(i64, ns), *cb = NEW(i64, ns); i32 *o2 = NEW(i32, ns), *tp = NEW(i32, ns); if (oom) return -1;
  for (i32 s = 0; s < ns; s++) { if (into[s] != s) { tp[s] = -2; continue; } tp[s] = fp[s]; cb[s] = (i64)(nr[s] - np[s]) * (nr[s] - np[s]);
    for (i32 so = 0; !so;) { so = 1; for (i32 c = h2[s], b = -1; c >= 0 && n2[c] >= 0; ) { i32 d = n2[c]; if (peak[c] - cb[c] < peak[d] - cb[d]) { n2[c] = n2[d]; n2[d] = c; if (b >= 0) n2[b] = d; else h2[s] = d; b = d; so = 0; } else { b = c; c = d; } } }
    i64 cur = 0, pk = 0; for (i32 c = h2[s]; c >= 0; c = n2[c]) { pk = MAX(pk, cur + peak[c]); cur += cb[c]; } peak[s] = MAX(pk, cur + (i64)nr[s] * nr[s]); }
  i32 *st0 = NEW(i32, ns + 1), k = 0; if (oom) return -1; for (i32 r = 0; r < ns; r++) if (tp[r] == -1) { i32 t = 0; st0[t++] = r; while (t) { i32 v = st0[t - 1], c = h2[v]; if (c >= 0) { h2[v] = n2[c]; st0[t++] = c; } else { o2[k++] = v; t--; } } }
  NS = k; First = NEW(i32, NS + 1); Par = NEW(i32, NS); i32 *num = NEW(i32, ns); RowP = NEW(i64, NS + 1); Lp = NEW(i64, NS + 1); if (oom) return -1; First[0] = 0; RowP[0] = 0; for (i32 s = 0; s < NS; s++) { num[o2[s]] = s; First[s + 1] = First[s] + np[o2[s]]; RowP[s + 1] = RowP[s] + nr[o2[s]]; }
  for (i32 s = 0; s < NS; s++) Par[s] = tp[o2[s]] < 0 ? -1 : num[tp[o2[s]]]; i32 *fill = NEW(i32, NS), *old = NEW(i32, n); if (oom) return -1; for (i32 s = 0; s < NS; s++) fill[s] = First[s];
  for (i32 e = 0; e < n; e++) { i32 v = ord[e], s = own[v]; while (into[s] != s) s = into[s]; old[fill[num[s]]++] = Perm[v]; } for (i32 i = 0; i < n; i++) { Perm[i] = old[i]; Inv[old[i]] = i; }
  // rows of every front: its pivots, then everything its matrix entries and children reach
  Rows = NEW(i32, RowP[NS]); Child = NEW(i32, NS); Next = NEW(i32, NS); if (oom) return -1; for (i32 s = 0; s < NS; s++) Child[s] = -1; for (i32 s = NS - 1; s >= 0; s--) if (Par[s] >= 0) { Next[s] = Child[Par[s]]; Child[Par[s]] = s; } for (i32 i = 0; i < n; i++) mark[i] = -1;
  Flops = Fill = 0; Lp[0] = 0; i32 *of = NEW(i32, n); if (oom) return -1; for (i32 s = 0; s < NS; s++) {
    for (i32 i = First[s]; i < First[s + 1]; i++) of[i] = s; i32 *r = Rows + RowP[s], c = NPIV(s), cap = NROW(s); for (i32 i = 0; i < c; i++) { r[i] = First[s] + i; mark[r[i]] = s; }
    for (i32 j = First[s]; j < First[s + 1]; j++) for (i32 e = Ptr[Perm[j]]; e < Ptr[Perm[j] + 1]; e++) { i32 i = Inv[Ind[e]]; if (i > j && mark[i] != s) { mark[i] = s; if (c >= cap) return -2; r[c++] = i; } }
    for (i32 d = Child[s]; d >= 0; d = Next[d]) for (i64 e = RowP[d] + NPIV(d); e < RowP[d + 1]; e++) if (mark[Rows[e]] != s) { mark[Rows[e]] = s; if (c >= cap) return -2; r[c++] = Rows[e]; } if (c != cap) return -3; sort(r + NPIV(s), c - NPIV(s));
    i64 m = cap, w = NPIV(s); Lp[s + 1] = Lp[s] + w * (2 * m - w); Fill += w * (2 * m - w); for (i64 i = 0; i < w; i++) { f64 z = (f64)(m - i - 1); Flops += z + 2 * z * z; }
  }
  // matrix entries by front: each lands in the front that eliminates the earlier of its row and column
  Ap = NEW(i32, NS + 1); if (oom) return -1; for (i32 s = 0; s <= NS; s++) Ap[s] = 0; for (i32 o = 0; o < n; o++) for (i32 e = Ptr[o]; e < Ptr[o + 1]; e++) Ap[of[MIN(Inv[o], Inv[Ind[e]])] + 1]++; for (i32 s = 0; s < NS; s++) Ap[s + 1] += Ap[s];
  Ai = NEW(i32, 2 * (i64)Ptr[n]); Ax = NEW(i32, Ptr[n]); if (oom) return -1; for (i32 s = 0; s < NS; s++) fill[s] = Ap[s]; for (i32 o = 0; o < n; o++) for (i32 e = Ptr[o]; e < Ptr[o + 1]; e++) { i32 a = Inv[o], b = Inv[Ind[e]], x = fill[of[MIN(a, b)]]++; Ai[2 * x] = a; Ai[2 * x + 1] = b; Ax[x] = e; }
  // split the tree: independent branches for the threads, the rest near the root shared by all
  i64 *wk = NEW(i64, NS); InTop = NEW(char, NS); Sub = NEW(i32, NS); TopL = NEW(i32, NS); Cb = NEW(f64 *, NS); if (oom) return -1; for (i32 s = 0; s < NS; s++) { i64 m = NROW(s), w = NPIV(s); wk[s] = 2 * w * m * m + 400; for (i32 c = Child[s]; c >= 0; c = Next[c]) wk[s] += wk[c]; InTop[s] = 0; Cb[s] = 0; }
  NSub = 0; i64 tot = 0; for (i32 s = 0; s < NS; s++) if (Par[s] < 0) { Sub[NSub++] = s; tot += wk[s]; } if (nthreads > 1) for (;;) { i32 b = 0; for (i32 i = 1; i < NSub; i++) if (wk[Sub[i]] > wk[Sub[b]]) b = i; i32 s = Sub[b]; if (wk[s] * nthreads * 4 <= tot || Child[s] < 0 || NSub > 40 * nthreads) break; InTop[s] = 1; Sub[b] = Sub[--NSub]; for (i32 c = Child[s]; c >= 0; c = Next[c]) Sub[NSub++] = c; } else { for (i32 s = 0; s < NS; s++) InTop[s] = 1; NSub = 0; }
  for (i32 i = 1; i < NSub; i++) { i32 t = Sub[i], j = i; for (; j > 0 && wk[Sub[j - 1]] < wk[t]; j--) Sub[j] = Sub[j - 1]; Sub[j] = t; } NTop = 0; for (i32 s = 0; s < NS; s++) if (InTop[s]) TopL[NTop++] = s;
  i64 *pk2 = peak; ArenaN = TopN = 0; i32 big = 0; for (i32 s = 0; s < NS; s++) { i64 cur = 0, pk = 0, m = NROW(s); big = MAX(big, NROW(s)); for (i32 c = Child[s]; c >= 0; c = Next[c]) { if (InTop[s] && !InTop[c]) continue; i64 z = NROW(c) - NPIV(c); pk = MAX(pk, cur + pk2[c]); cur += z * z; } pk2[s] = MAX(pk, cur + m * m); if (InTop[s]) { if (Par[s] < 0) TopN = MAX(TopN, pk2[s]); } }
  for (i32 i = 0; i < NSub; i++) ArenaN = MAX(ArenaN, pk2[Sub[i]]); Piv = NEW(i32, n); Lx = NEW(f64, Lp[NS]); Dr = NEW(f64, n); Dc = NEW(f64, n); W1 = NEW(f64, n); W2 = NEW(f64, n); VM = 40; V = NEW(f64, (i64)(VM + 1) * n); TopA = NEW(f64, TopN + 8); if (oom) return -1;
  for (i32 t = 0; t < nthreads; t++) { Map[t] = NEW(i32, n); Pk[t] = NEW(f64, (i64)(big + 8) * NB); Arena[t] = NSub ? NEW(f64, ArenaN + 8) : 0; if (oom) return -1; } for (i32 i = 0; i < NSub; i++) { i64 z = NROW(Sub[i]) - NPIV(Sub[i]); Cb[Sub[i]] = NEW(f64, z * z + 1); if (oom) return -1; }
  return NS;
}

// ---------------------------------------------------------------- numeric
static const f64 *Val; static struct { f64 *f; i32 m, s; const i32 *map; const f64 *cb; i32 c; } G; static i32 badt[MAXT * 16];
static void add_child(f64 *f, i32 m, const i32 *map, const f64 *cb, i32 c, i32 from, i32 to) { i32 k = NPIV(c), z = NROW(c) - k; const i32 *r = Rows + RowP[c] + k; for (i32 j = from; j < to; j++) { f64 *d = f + (i64)map[r[j]] * m; const f64 *q = cb + (i64)j * z; for (i32 i = 0; i < z; i++) d[map[r[i]]] += q[i]; } }
static void add_job(i32 tid) { (void)tid; i32 z = NROW(G.c) - NPIV(G.c); for (;;) { i32 a = take(&ticket, 24); if (a >= z) return; add_child(G.f, G.m, G.map, G.cb, G.c, a, MIN(z, a + 24)); } }
static void front(i32 s, f64 *f, i32 tid, i32 share, f64 *cbto) {
  i32 m = NROW(s), w = NPIV(s), *map = Map[tid]; const i32 *r = Rows + RowP[s]; zero(f, (i64)m * m); for (i32 i = 0; i < m; i++) map[r[i]] = i;
  for (i32 e = Ap[s]; e < Ap[s + 1]; e++) { i32 a = Ai[2 * e], b = Ai[2 * e + 1]; f[map[a] + (i64)map[b] * m] += Val[Ax[e]] * Dr[Perm[a]] * Dc[Perm[b]]; }
  for (i32 c = Child[s]; c >= 0; c = Next[c]) { i32 z = NROW(c) - NPIV(c); if (share && active > 1 && z > 150) { G.f = f; G.m = m; G.map = map; G.cb = Cb[c]; G.c = c; ticket = 0; par(add_job); } else add_child(f, m, map, Cb[c], c, 0, z); }
  badt[tid * 16] += dense(f, m, w, Piv + First[s], Pk[tid], share && active > 1); f64 *l = Lx + Lp[s]; copy(l, f, (i64)m * w); l += (i64)m * w; for (i32 j = w; j < m; j++, l += w) copy(l, f + (i64)j * m, w);
  i32 z = m - w; for (i32 j = 0; j < z; j++) copy(cbto + (i64)j * z, f + w + (i64)(w + j) * m, z); Cb[s] = cbto;      // cbto never lies above the front, so copying forwards is safe
}
static void branch(i32 root, i32 tid) {      // a whole branch, children before parents, on this thread's own stack
  i32 lo = root; while (Child[lo] >= 0) lo = Child[lo]; f64 *base = Arena[tid], *sp = base;
  for (i32 s = lo; s <= root; s++) { f64 *at = Child[s] >= 0 ? Cb[Child[s]] : sp; i64 z = NROW(s) - NPIV(s); front(s, sp, tid, 0, s == root ? Cb[root] : at); if (s != root) sp = at + z * z; }
}
static void sub_job(i32 tid) { for (;;) { i32 i = take(&ticket, 1); if (i >= NSub) return; branch(Sub[i], tid); } }
EXPORT i32 factor(const f64 *val) {
  Val = val; for (i32 i = 0; i < N; i++) Dr[i] = Dc[i] = 1;
  for (i32 it = 0; it < 3; it++) { for (i32 i = 0; i < N; i++) W1[i] = W2[i] = 0; for (i32 i = 0; i < N; i++) for (i32 e = Ptr[i]; e < Ptr[i + 1]; e++) { i32 j = Ind[e]; f64 v = absd(val[e]) * Dr[i] * Dc[j]; if (!(v < 1e300)) return -4; if (v > W1[i]) W1[i] = v; if (v > W2[j]) W2[j] = v; } for (i32 i = 0; i < N; i++) { if (W1[i] > 0) Dr[i] /= __builtin_sqrt(W1[i]); if (W2[i] > 0) Dc[i] /= __builtin_sqrt(W2[i]); } }
  for (i32 t = 0; t < MAXT; t++) badt[t * 16] = 0; if (NSub) { ticket = 0; par(sub_job); }
  f64 *sp = TopA; for (i32 k = 0; k < NTop; k++) { i32 s = TopL[k]; f64 *at = sp; for (i32 c = Child[s]; c >= 0; c = Next[c]) if (InTop[c]) { at = Cb[c]; break; } i64 z = NROW(s) - NPIV(s); front(s, sp, 0, 1, at); sp = at + z * z; }
  nudged = 0; for (i32 t = 0; t < MAXT; t++) nudged += badt[t * 16]; return (i32)nudged;
}
static void precond(const f64 *b, f64 *x) {      // x = (LU)^-1 b, both in the matrix's own order and scaled
  f64 *y = W1; for (i32 i = 0; i < N; i++) y[i] = b[Perm[i]];
  for (i32 s = 0; s < NS; s++) { i32 m = NROW(s), w = NPIV(s), p = First[s]; const i32 *r = Rows + RowP[s]; const f64 *l = Lx + Lp[s]; f64 *q = y + p; for (i32 j = 0; j < w; j++) { i32 a = Piv[p + j]; if (a != j) { f64 t = q[j]; q[j] = q[a]; q[a] = t; } }
    for (i32 j = 0; j < w; j++) { f64 t = q[j]; const f64 *c = l + (i64)j * m; for (i32 i = j + 1; i < w; i++) q[i] -= t * c[i]; for (i32 i = w; i < m; i++) y[r[i]] -= t * c[i]; } }
  for (i32 s = NS - 1; s >= 0; s--) { i32 m = NROW(s), w = NPIV(s); const i32 *r = Rows + RowP[s]; const f64 *l = Lx + Lp[s], *u = l + (i64)m * w; f64 *q = y + First[s]; for (i32 j = w; j < m; j++, u += w) { f64 t = y[r[j]]; if (t != 0) for (i32 i = 0; i < w; i++) q[i] -= t * u[i]; }
    for (i32 j = w - 1; j >= 0; j--) { const f64 *c = l + (i64)j * m; f64 t = q[j] /= c[j]; for (i32 i = 0; i < j; i++) q[i] -= t * c[i]; } }
  for (i32 i = 0; i < N; i++) x[Perm[i]] = y[i];
}
static void mult(const f64 *val, const f64 *x, f64 *y) { f64 *z = W1; for (i32 i = 0; i < N; i++) z[i] = x[i] * Dc[i]; for (i32 i = 0; i < N; i++) { f64 s = 0; for (i32 e = Ptr[i]; e < Ptr[i + 1]; e++) s += val[e] * z[Ind[e]]; y[i] = s * Dr[i]; } }
static f64 dot(const f64 *a, const f64 *b) { v2 s = splat(0), t = s; i32 i = 0; for (; i + 4 <= N; i += 4) { s = MADD(ld(a + i), ld(b + i), s); t = MADD(ld(a + i + 2), ld(b + i + 2), t); } s += t; f64 r = s[0] + s[1]; for (; i < N; i++) r += a[i] * b[i]; return r; }
static void axpy(f64 t, const f64 *a, f64 *b) { v2 s = splat(t); i32 i = 0; for (; i + 2 <= N; i += 2) st(b + i, MADD(ld(a + i), s, ld(b + i))); for (; i < N; i++) b[i] += t * a[i]; }
static f64 Res; static i32 Its;
EXPORT i32 solve(const f64 *val, const f64 *b, f64 *x, f64 tol, i32 maxit) {
  static f64 H[42][42], cs[42], sn[42], g[43], y[42]; f64 *r = W2; Its = 0; Res = __builtin_inf(); for (i32 i = 0; i < N; i++) { x[i] = 0; r[i] = b[i] * Dr[i]; } f64 bn = __builtin_sqrt(dot(r, r)), rn = bn; if (!(bn < 1e300)) return -1; if (bn == 0) { Res = 0; return 0; } maxit = MIN(maxit, VM);
  for (i32 outer = 0; outer < 3; outer++) {      // restart: the residual is recomputed from the true matrix, so the reported one is honest
    if (outer) { mult(val, x, r); for (i32 i = 0; i < N; i++) r[i] = b[i] * Dr[i] - r[i]; f64 now = __builtin_sqrt(dot(r, r)); Res = now / bn; if (!(now > tol * bn)) return Its; if (!(now < .5 * rn) || Its >= maxit) return Res < 1e-7 && Its < maxit ? Its : -1; rn = now; }
    for (i32 i = 0; i < N; i++) V[i] = r[i] / rn; g[0] = rn; i32 k = 0; for (; k < maxit - Its && k < 40;) {
      f64 *v = V + (i64)k * N, *w = v + N; precond(v, W2); mult(val, W2, w); for (i32 i = 0; i <= k; i++) { H[i][k] = dot(w, V + (i64)i * N); axpy(-H[i][k], V + (i64)i * N, w); } f64 h = __builtin_sqrt(dot(w, w)); if (!(h < 1e300)) return -1; if (h > 0) for (i32 i = 0; i < N; i++) w[i] /= h;
      for (i32 i = 0; i < k; i++) { f64 t = cs[i] * H[i][k] + sn[i] * H[i + 1][k]; H[i + 1][k] = -sn[i] * H[i][k] + cs[i] * H[i + 1][k]; H[i][k] = t; } if (k < 41) H[k + 1][k] = h; f64 d = __builtin_sqrt(H[k][k] * H[k][k] + h * h); if (d == 0) return -1; cs[k] = H[k][k] / d; sn[k] = h / d; H[k][k] = d; H[k + 1][k] = 0; g[k + 1] = -sn[k] * g[k]; g[k] *= cs[k]; k++; if (absd(g[k]) <= .5 * tol * bn || h == 0) break; }
    Its += k; for (i32 i = k - 1; i >= 0; i--) { f64 t = g[i]; for (i32 j = i + 1; j < k; j++) t -= H[i][j] * y[j]; y[i] = t / H[i][i]; } for (i32 i = 0; i < N; i++) r[i] = 0; for (i32 i = 0; i < k; i++) axpy(y[i], V + (i64)i * N, r); precond(r, V); for (i32 i = 0; i < N; i++) x[i] += V[i];
  } mult(val, x, r); for (i32 i = 0; i < N; i++) r[i] = b[i] * Dr[i] - r[i]; Res = __builtin_sqrt(dot(r, r)) / bn; return Res <= MAX(tol, 1e-7) ? Its : -1;
}
EXPORT void unscale(f64 *x) { for (i32 i = 0; i < N; i++) x[i] *= Dc[i]; }
EXPORT f64 info(i32 k) { return k == 0 ? (f64)Fill : k == 1 ? (f64)Flops : k == 2 ? Res : k == 3 ? (f64)NS : k == 4 ? (f64)NSub : k == 5 ? (f64)NTop : (f64)oom; }
EXPORT void *room(i32 bytes) { return grab(bytes); }
EXPORT void reset(void) {
#ifdef __wasm__
  if (!top) top = (uintptr_t)&__heap_base;
  static uintptr_t mark0; if (!mark0) mark0 = top; top = mark0;
#else
  top = 0;
#endif
}
EXPORT void *stack(i32 bytes) {      // a helper thread's own stack, taken once before the first reset
#ifdef __wasm__
  if (!top) top = (uintptr_t)&__heap_base;
#endif
  char *p = grab(bytes); return p + bytes;
}
