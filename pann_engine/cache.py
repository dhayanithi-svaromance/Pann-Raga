"""
On-disk fingerprint cache.

CREPE pitch tracking is the only expensive step; everything downstream is cheap
vector math. So we cache the *song fingerprint* (post feature-extraction) keyed
by file path + mtime + size + feature version + backend. Change any of those
and the entry is recomputed; otherwise it loads instantly.

Pickle is used deliberately: a fingerprint mixes numpy arrays, Python sets, and
Counter objects with tuple keys, which pickle round-trips faithfully. This is a
local, trusted cache only.
"""
import os
import pickle
import hashlib

from . import config as C


def _cache_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(here)
    d = os.path.join(project_root, C.CACHE_DIRNAME)
    os.makedirs(d, exist_ok=True)
    return d


def cache_key(filepath, backend=None):
    backend = backend or C.PITCH_BACKEND
    try:
        st = os.stat(filepath)
        sig = f"{os.path.abspath(filepath)}|{st.st_mtime_ns}|{st.st_size}"
    except OSError:
        sig = os.path.abspath(filepath)
    sig += f"|{C.FEATURE_VERSION}|{backend}"
    return hashlib.sha1(sig.encode("utf-8")).hexdigest()


def _cache_path(filepath, backend=None):
    return os.path.join(_cache_dir(), cache_key(filepath, backend) + ".pkl")


def load(filepath, backend=None):
    """Return the cached fingerprint for filepath, or None on miss."""
    p = _cache_path(filepath, backend)
    if not os.path.exists(p):
        return None
    try:
        with open(p, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def save(filepath, fingerprint, backend=None):
    p = _cache_path(filepath, backend)
    try:
        with open(p, "wb") as f:
            pickle.dump(fingerprint, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass


def is_cached(filepath, backend=None):
    return os.path.exists(_cache_path(filepath, backend))


def clear():
    """Delete all cached fingerprints. Returns count removed."""
    d = _cache_dir()
    n = 0
    for fn in os.listdir(d):
        if fn.endswith(".pkl"):
            os.remove(os.path.join(d, fn))
            n += 1
    return n
