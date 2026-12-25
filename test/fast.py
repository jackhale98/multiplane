"""Runs the tests with the compiled solver, as the app does.

  clang -O3 -march=native -DTHREADS -shared -fPIC native/mf.c -o /tmp/mf.so -lpthread
  MF=/tmp/mf.so MF_THREADS=4 python test/validate.py
"""
import ctypes as C, os, threading, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"))
import numpy as np, engine

class Native:
    def __init__(self, path, threads=1):
        L = self.L = C.CDLL(path); P = C.c_void_p; L.info.restype = C.c_double
        L.order.argtypes = [C.c_int] + [P] * 6; L.analyse.argtypes = L.mirror.argtypes = [C.c_int] + [P] * 3; L.factor.argtypes = L.unscale.argtypes = [P]; L.solve.argtypes = [P] * 3 + [C.c_double, C.c_int]
        L.threads(threads, threads); self.calls = self.failed = 0
        for t in range(1, threads): threading.Thread(target=L.helper, args=(t, 0), daemon=True).start()
    def mirror(self, n, *a): self.L.reset(); return self.L.mirror(n, *(k.ctypes.data for k in a))
    def pattern(self, n, *a):
        self.L.reset(); self.keep = [x.copy() for x in a]; ptr, ind, x, y, late = (k.ctypes.data for k in self.keep); perm = np.empty(n, np.int32)
        return -1 if self.L.order(n, ptr, ind, x, y, late, perm.ctypes.data) < 0 else self.L.analyse(n, ptr, ind, perm.ctypes.data)
    def solve(self, v, b, x):
        self.v = v; pv, pb, px = (a.ctypes.data for a in (v, b, x)); self.calls += 1      # v, b and x must outlive the call
        if self.L.factor(pv) < 0: self.failed += 1; return -1
        k = self.L.solve(pv, pb, px, 1e-13, 30); self.L.unscale(px); self.failed += k < 0; return -1 if k < 0 else self.L.info(2)
    def again(self, b, x):
        pb, px = b.ctypes.data, x.ctypes.data; self.calls += 1
        if self.L.solve(self.v.ctypes.data, pb, px, 1e-10, 30) < 0: self.failed += 1; return -1
        self.L.unscale(px); return self.L.info(2)
    def fill(self): return self.L.info(0)

if os.environ.get("MF"): engine.FAST = Native(os.environ["MF"], int(os.environ.get("MF_THREADS", "1")))
