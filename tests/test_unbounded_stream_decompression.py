#!/usr/bin/env python3
"""
Page text extraction must refuse FlateDecode streams that expand far past the
on-disk file, before those bytes are written into memory.

PyPDF2 3.0.1 (the dependency this package installs) decompresses with
zlib.decompress and, when /Predictor is 10..15, builds a row buffer of
(/Columns + 1) entries. The file-size check in CacheManager only looks at
the PDF on disk. These tests call the same inspector methods the page-text
tool and the page-range tool call. They fail while that decode is unbounded
and pass once extraction rejects the stream first.

A fix that only repeats the on-disk size check still fails: every sample
below is a few kilobytes and stays under the default 100 MB limit.

Not covered: ActionExtractor._parse_action also calls stream.get_data(), but
no public inspector or MCP method calls it.
"""

import json
import math
import os
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_ON_DISK_BYTES = 100 * 1024 * 1024
# Room for allocator noise above a normal page. An uncapped decode of the
# samples below moves the peak by much more than this.
MAX_EXTRA_RSS_KB = 8 * 1024
FLATE_BOMB_BYTES = 16 * 1024 * 1024
PREDICTOR_COLUMNS = 1_000_000
PREDICTOR = 12

_BASELINE_PEAK_KB = {}


def _pdf_from_objects(objects):
    parts = [b"%PDF-1.4\n"]
    offsets = []
    for index, body in enumerate(objects, start=1):
        offsets.append(sum(len(part) for part in parts))
        parts.append(f"{index} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    xref_pos = sum(len(part) for part in parts)
    parts.append(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    parts.append(b"0000000000 65535 f \n")
    for offset in offsets:
        parts.append(f"{offset:010d} 00000 n \n".encode("ascii"))
    parts.append(
        (
            f"trailer\n<< /Root 1 0 R /Size {len(objects) + 1} >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return b"".join(parts)


def _page_with_contents(contents_header, stream_bytes):
    stream = (
        f"<< /Length {len(stream_bytes)} {contents_header} >>\nstream\n".encode("ascii")
        + stream_bytes
        + b"\nendstream"
    )
    return _pdf_from_objects(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
            b"/Resources << /Font << >> >> /Contents 4 0 R >>",
            stream,
        ]
    )


def benign_flate_pdf():
    """One short text-showing operation, FlateDecode, no predictor."""
    raw = b"BT /F1 12 Tf 100 100 Td (Hello) Tj ET"
    return _page_with_contents("/Filter /FlateDecode", zlib.compress(raw))


def flate_bomb_pdf():
    """Highly compressible content stream. On disk this is kilobytes; decoded it is 16 MiB."""
    return _page_with_contents(
        "/Filter /FlateDecode",
        zlib.compress(b"\x00" * FLATE_BOMB_BYTES, 9),
    )


def predictor_row_pdf():
    """
    Predictor 12 and a large /Columns. Decoded length is exactly one PNG row,
    so PyPDF2 3.0.1 passes the rectangular-data check and then allocates the row.
    """
    row_length = math.ceil(PREDICTOR_COLUMNS * 8 / 8) + 1
    raw = b"\x00" * row_length
    assert len(raw) % row_length == 0
    header = (
        f"/Filter /FlateDecode /DecodeParms << /Predictor {PREDICTOR} "
        f"/Columns {PREDICTOR_COLUMNS} >>"
    )
    return _page_with_contents(header, zlib.compress(raw, 9))


def _child_entry(kind, path):
    from pdf_action_inspector.core.cache_manager import CacheManager
    from pdf_action_inspector.core.error_handler import ErrorHandler
    from pdf_action_inspector.core.inspector import PDFActionInspector

    inspector = PDFActionInspector(CacheManager(), ErrorHandler())
    if kind == "text":
        result = inspector.get_page_text_content(path, 0)
        payload = result
    elif kind == "spans":
        raw = inspector.get_page_information_by_spans(path, "0")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"unparsed": raw[:500], "unparsed_length": len(raw)}
    else:
        raise AssertionError(kind)
    # VmHWM is this process's peak resident set. ru_maxrss can keep a parent
    # process's peak across exec, which hides the decode when tests run under pytest.
    peak_kb = _vm_hwm_kb()
    print(json.dumps({"peak_kb": peak_kb, "result": payload}))


def _vm_hwm_kb():
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    raise RuntimeError("VmHWM missing from /proc/self/status")


def _run(kind, pdf_bytes):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["MAX_PDF_FILE_SIZE_MB"] = "100"
    handle = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    path = handle.name
    handle.write(pdf_bytes)
    handle.close()
    try:
        file_bytes = os.path.getsize(path)
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), kind, path],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        if os.path.exists(path):
            os.unlink(path)
    if completed.returncode != 0:
        import pytest

        pytest.fail(
            "extraction process died before refusing the stream "
            f"(code {completed.returncode})\n"
            f"stdout:\n{completed.stdout[-2000:]}\n"
            f"stderr:\n{completed.stderr[-2000:]}"
        )
    line = completed.stdout.strip().splitlines()[-1]
    summary = json.loads(line)
    summary["file_bytes"] = file_bytes
    return summary


def _baseline_peak_kb(kind):
    if kind not in _BASELINE_PEAK_KB:
        _BASELINE_PEAK_KB[kind] = _run(kind, benign_flate_pdf())["peak_kb"]
    return _BASELINE_PEAK_KB[kind]


def _assert_small_file(summary):
    assert summary["file_bytes"] < 64 * 1024, summary["file_bytes"]
    assert summary["file_bytes"] < MAX_ON_DISK_BYTES


def _assert_memory_bounded(kind, summary):
    baseline = _baseline_peak_kb(kind)
    extra = summary["peak_kb"] - baseline
    assert extra <= MAX_EXTRA_RSS_KB, (
        f"decoded stream was materialized: peak VmHWM {summary['peak_kb']} KB, "
        f"benign peak {baseline} KB, extra {extra} KB "
        f"(limit {MAX_EXTRA_RSS_KB} KB)"
    )


def _text_was_extracted(result):
    if not isinstance(result, dict):
        return False
    if result.get("success") is False or "error" in result or "error_message" in result:
        return False
    return "text_content" in result


def _spans_extracted_text(result):
    if not isinstance(result, dict):
        return False
    pages = result.get("pages_info")
    if not isinstance(pages, list):
        return False
    return any(_text_was_extracted(page) for page in pages)


def test_ordinary_flate_page_text_still_extracts():
    summary = _run("text", benign_flate_pdf())
    result = summary["result"]
    assert _text_was_extracted(result)
    # "(Hello)" is five bytes. No font is embedded, so the glyphs are not named.
    assert result.get("text_length") == 5


def test_ordinary_flate_page_range_still_extracts():
    summary = _run("spans", benign_flate_pdf())
    pages = summary["result"].get("pages_info")
    assert pages and _text_was_extracted(pages[0])
    assert pages[0].get("text_length") == 5


def test_page_text_refuses_flate_bomb_before_allocating_it():
    summary = _run("text", flate_bomb_pdf())
    _assert_small_file(summary)
    _assert_memory_bounded("text", summary)
    assert not _text_was_extracted(summary["result"]), summary["result"]


def test_page_text_refuses_predictor_row_before_allocating_it():
    summary = _run("text", predictor_row_pdf())
    _assert_small_file(summary)
    _assert_memory_bounded("text", summary)
    assert not _text_was_extracted(summary["result"]), summary["result"]


def test_page_range_refuses_flate_bomb_before_allocating_it():
    summary = _run("spans", flate_bomb_pdf())
    _assert_small_file(summary)
    _assert_memory_bounded("spans", summary)
    assert not _spans_extracted_text(summary["result"]), summary["result"]


def test_page_range_refuses_predictor_row_before_allocating_it():
    summary = _run("spans", predictor_row_pdf())
    _assert_small_file(summary)
    _assert_memory_bounded("spans", summary)
    assert not _spans_extracted_text(summary["result"]), summary["result"]


if __name__ == "__main__":
    # Child process. This module must not import pytest on this path, or the
    # test runner's own heap hides the decode allocation in the RSS peak.
    _child_entry(sys.argv[1], sys.argv[2])
