"""Sparse LU with KLU (SuiteSparse): one symbolic analysis, then refactorization."""
import ctypes as ct, os
import numpy as np
_L = ct.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "native", "libklushim.so"))
_p = ct.c_void_p
_L.ks_new.restype = _p; _L.ks_new.argtypes = [ct.c_int, _p, _p]
_L.ks_factor.argtypes = [_p, _p]; _L.ks_solve.argtypes = [_p, _p, ct.c_int]
_L.ks_free.argtypes = [_p]; _L.ks_lnz.argtypes = [_p]


class KLU:
    def __init__(self, n, indptr, indices):
        self.n = n
        ap, ai = np.ascontiguousarray(indptr, np.int32), np.ascontiguousarray(indices, np.int32)
        self.h = _L.ks_new(n, ap.ctypes.data, ai.ctypes.data)

    def factor(self, data):
        if not _L.ks_factor(self.h, data.ctypes.data):
            raise np.linalg.LinAlgError("singular")

    def solve(self, B):
        """B: (n,) or (nrhs, n) row-per-rhs; overwritten."""
        _L.ks_solve(self.h, B.ctypes.data, 1 if B.ndim == 1 else B.shape[0])
        return B

    def lnz(self):
        return _L.ks_lnz(self.h)

    def __del__(self):
        try:
            _L.ks_free(self.h)
        except Exception:
            pass
