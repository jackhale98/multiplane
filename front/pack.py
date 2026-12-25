"""One file for the pictures on the front page: a short JSON header, then numbers squeezed into 1 or 2 bytes each. js/front.js reads it."""
import json, numpy as np

def pack(path, meta, arrays, bits=None):
    """arrays: name -> numpy array. Whole numbers go in as they are, the rest as steps between its lowest and highest value."""
    head, body, at = {}, [], 0
    for k, a in arrays.items():
        a = np.asarray(a); b = (bits or {}).get(k, 16)
        if a.dtype.kind in "iu": q = a.astype(np.uint16); lo, step, b = 0.0, 1.0, 16
        else: lo, hi = float(np.nanmin(a)), float(np.nanmax(a)); step = (hi - lo) / (2 ** b - 1) or 1.0; q = np.round((np.nan_to_num(a, nan=lo) - lo) / step).astype(np.uint16 if b == 16 else np.uint8)
        raw = q.reshape(-1).astype("<u2" if b == 16 else "u1").tobytes(); raw += b"\0" * (-len(raw) % 4); head[k] = [b, at, int(q.size), lo, step]; body.append(raw); at += len(raw)
    h = json.dumps(dict(meta, _=head), separators=(",", ":")).encode(); h += b" " * (-(len(h) + 4) % 4)
    with open(path, "wb") as f: f.write(len(h).to_bytes(4, "little") + h + b"".join(body))
    return 4 + len(h) + at

def weld(x, y, tri=6, tol=1e-6):
    """The solver gives every triangle its own nodes. Shares the ones in the same place: (place of each node in the short list, its x, its y)."""
    s = 1 / (max(np.ptp(x), np.ptp(y)) * tol); key = np.stack([np.round((x - x.min()) * s), np.round((y - y.min()) * s)], 1).astype(np.int64)
    _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True); return back.reshape(-1), x[first], y[first]

def share(back, n, v):      # the mean of a value over the triangles that meet at a node
    v = np.asarray(v, float); ok = np.isfinite(v); return np.bincount(back[ok], v[ok], n) / np.maximum(np.bincount(back[ok], minlength=n), 1)
