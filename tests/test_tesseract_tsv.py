"""Check the region reader against the installed English Tesseract CLI."""
import binascii
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vera_next/src"))
import tesseract_tsv as reader


def digit_image(digits):
    glyphs = {"1": ("010", "110", "010", "010", "111"),
              "2": ("111", "001", "111", "100", "111"),
              "3": ("111", "001", "011", "001", "111")}
    rows = ["0" * 5 + "00".join(glyphs[d][i] for d in digits) + "0" * 5 for i in range(5)]
    rows = ["0" * len(rows[0])] * 2 + rows + ["0" * len(rows[0])] * 2
    scale = 7
    pixels = bytearray()
    for row in rows:
        scanline = b"".join((b"\x00" if c == "1" else b"\xff") * scale for c in row)
        pixels.extend((b"\0" + scanline) * scale)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", binascii.crc32(kind + data))

    size = struct.pack(">IIBBBBB", len(rows[0]) * scale, len(rows) * scale, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", size) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")


class RegionReaderTests(unittest.TestCase):
    def test_reference_path_for_unavailable_engine_and_page_reads(self):
        with patch.object(reader, "_region_engine", return_value=None) as engine, \
             patch.object(reader.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, b"tsv")) as cli, \
             patch.dict(os.environ, {"VERA_OCR_BACKEND": "auto", "OMP_THREAD_LIMIT": "1"}), \
             patch.object(sys, "platform", "linux"):
            self.assertEqual(reader.read_tsv(b"image", 3, 1), b"tsv")
            engine.assert_not_called()
            self.assertEqual(reader.read_tsv(b"image", 7, 3), b"tsv")
            engine.assert_called_once()
            self.assertEqual(cli.call_count, 2)
            self.assertEqual(cli.call_args.kwargs["env"]["OMP_THREAD_LIMIT"], "1")

    def test_native_workers_match_cli_across_modes_and_order(self):
        if sys.platform != "linux" or reader._region_engine() is None:
            if os.getenv("VERA_REQUIRE_NATIVE") == "1":
                self.fail("Expected an initialized Tesseract 5 English engine")
            self.skipTest("Native Tesseract 5 English reader unavailable")
        images = [digit_image("123"), digit_image("321")]
        with patch.dict(os.environ, {"VERA_OCR_BACKEND": "cli"}):
            expected = {(i, mode): reader.read_tsv(im, mode, 3)
                        for i, im in enumerate(images) for mode in (6, 7)}
        self.assertTrue(any(line.startswith(b"5\t") for tsv in expected.values() for line in tsv.splitlines()))
        barrier = threading.Barrier(2)

        def compare(order):
            engine = reader._region_engine()
            barrier.wait(timeout=15)
            for i, mode in order:
                self.assertIs(reader._region_engine(), engine)
                self.assertEqual(reader.read_tsv(images[i], mode, 3), expected[i, mode])
            return engine

        with patch.dict(os.environ, {"VERA_OCR_BACKEND": "auto", "OMP_THREAD_LIMIT": "1"}), \
             patch.object(reader.subprocess, "run", side_effect=AssertionError("Unexpected CLI fallback")), \
             ThreadPoolExecutor(2) as pool:
            forward, reverse = pool.map(compare, [list(expected), list(reversed(expected))])
        self.assertIsNot(forward, reverse)
