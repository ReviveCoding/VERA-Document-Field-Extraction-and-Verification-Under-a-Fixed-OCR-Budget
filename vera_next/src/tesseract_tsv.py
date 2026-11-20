"""English TSV recognition using one Tesseract 5 handle per region worker."""
import ctypes
from ctypes.util import find_library
from functools import lru_cache
import os
import subprocess
import sys
import threading
import weakref


_HEADER = b"level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
_worker = threading.local()
_load_lock = threading.Lock()


@lru_cache(maxsize=1)
def _library():
    # Use the Leptonica symbols from Tesseract's own ELF dependency tree.
    name = find_library("tesseract")
    if not name:
        return None
    try:
        lib = ctypes.CDLL(name)
        lib.TessVersion.restype = ctypes.c_char_p
        version = lib.TessVersion()
        cli = subprocess.check_output(["tesseract", "--version"], stderr=subprocess.DEVNULL)
        if not version.startswith(b"5.") or cli.splitlines()[:1] != [b"tesseract " + version]:
            return None
        ptr, string, integer = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
        signatures = (
            ("TessBaseAPICreate", ptr, []),
            ("TessBaseAPIInit3", integer, [ptr, string, string]),
            ("TessBaseAPIDelete", None, [ptr]),
            ("TessBaseAPIClearAdaptiveClassifier", None, [ptr]),
            ("TessBaseAPISetPageSegMode", None, [ptr, integer]),
            ("TessBaseAPISetImage2", None, [ptr, ptr]),
            ("TessBaseAPIGetTsvText", ptr, [ptr, integer]),
            ("TessDeleteText", None, [ptr]),
            ("TessBaseAPIClear", None, [ptr]),
            ("pixReadMem", ptr, [string, ctypes.c_size_t]),
            ("pixDestroy", None, [ctypes.POINTER(ptr)]),
        )
        for symbol, result, arguments in signatures:
            function = getattr(lib, symbol)
            function.argtypes = arguments
            function.restype = result
        return lib
    except (OSError, AttributeError, subprocess.CalledProcessError):
        return None


def _release(lib, handle, owner):
    if os.getpid() == owner:
        lib.TessBaseAPIDelete(handle)


class _Engine:
    def __init__(self, lib, prefix):
        self.lib = lib
        self.handle = lib.TessBaseAPICreate()
        if not self.handle:
            raise RuntimeError("Could not allocate Tesseract")
        release = weakref.finalize(self, _release, lib, self.handle, os.getpid())
        if lib.TessBaseAPIInit3(self.handle, os.fsencode(prefix) if prefix else None, b"eng"):
            release()
            raise RuntimeError("Could not initialize English Tesseract data")

    def recognize(self, png, mode):
        lib = self.lib
        pix = ctypes.c_void_p(lib.pixReadMem(png, len(png)))
        if not pix:
            raise ValueError("Could not decode the OCR image")
        try:
            lib.TessBaseAPIClearAdaptiveClassifier(self.handle)
            lib.TessBaseAPISetPageSegMode(self.handle, mode)
            lib.TessBaseAPISetImage2(self.handle, pix)
            text = lib.TessBaseAPIGetTsvText(self.handle, 0)
            if not text:
                raise RuntimeError("Tesseract did not return TSV")
            try:
                return _HEADER + ctypes.string_at(text)
            finally:
                lib.TessDeleteText(text)
        finally:
            lib.TessBaseAPIClear(self.handle)
            lib.pixDestroy(ctypes.byref(pix))


def _region_engine():
    key = os.getpid(), os.environ.get("TESSDATA_PREFIX")
    if getattr(_worker, "key", None) != key:
        with _load_lock:
            lib = _library()
        try:
            engine = _Engine(lib, key[1]) if lib is not None else None
        except RuntimeError:
            engine = None
        _worker.engine, _worker.key = engine, key
    return _worker.engine


def read_tsv(png, mode, scale):
    # The original CLI limits OpenMP to one thread per reader. Hosted callers
    # with a different process-wide limit retain that behavior via the CLI.
    backend = os.environ.get("VERA_OCR_BACKEND", "auto")
    if backend not in ("auto", "cli"):
        raise ValueError("VERA_OCR_BACKEND must be auto or cli")
    if (backend == "auto" and scale == 3 and mode in (6, 7)
            and sys.platform == "linux" and os.environ.get("OMP_THREAD_LIMIT") == "1"):
        engine = _region_engine()
        if engine is not None:
            return engine.recognize(png, mode)
    return subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", "eng", "--psm", str(mode), "tsv"],
        input=png, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"}, check=True,
    ).stdout
