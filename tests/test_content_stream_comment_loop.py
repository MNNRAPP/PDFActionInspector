#!/usr/bin/env python3
"""Page text extraction must finish on a content stream that ends in '%'.

PyPDF2 3.0.1 loops forever in ContentStream.__parse_content_stream when a
page content stream's percent-sign comment is not followed by a newline or
carriage return. These tests call the product operations that parse page
text and fail until each call returns and then leaves the CPU idle.

Operations covered:
- PDFActionInspector.get_page_text_content
- PDFActionInspector.get_page_information_by_spans
- MCP tool get_page_text_content
- MCP tool get_page_information_by_spans

No other function in this repository calls page text extraction.

Run:
    python -m pytest tests/test_content_stream_comment_loop.py -v
"""

import json
import time
from multiprocessing import get_context
from pathlib import Path

import pytest

# Wall-clock budget for one extraction. A fixed parser returns in well under
# a second; the vulnerable parser never returns.
RETURN_DEADLINE_SECONDS = 5.0
# After a call returns, sample process CPU. A leaked parse loop burns a core.
IDLE_SAMPLE_SECONDS = 0.5
IDLE_CPU_SECONDS = 0.2


def _pdf_with_content_stream(content: bytes) -> bytes:
    """Minimal one-page PDF whose single content stream is ``content``."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
        b"/Resources << >> /Contents 4 0 R >>",
        (b"<< /Length %d >>\nstream\n" % len(content)) + content + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{index} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)


def _write_pdf(directory: Path, name: str, content: bytes) -> Path:
    path = directory / name
    path.write_bytes(_pdf_with_content_stream(content))
    return path


def _normalize(result):
    content = getattr(result, "content", None)
    if content is None:
        return result
    texts = []
    for block in content:
        text = getattr(block, "text", None)
        if text is not None:
            texts.append(text)
    return "\n".join(texts)


def _invoke(operation: str, path: str, arg: str):
    if operation == "inspector_page_text":
        from pdf_action_inspector.core.inspector import PDFActionInspector

        return PDFActionInspector().get_page_text_content(path, int(arg))
    if operation == "inspector_page_spans":
        from pdf_action_inspector.core.inspector import PDFActionInspector

        return PDFActionInspector().get_page_information_by_spans(path, arg)
    if operation == "mcp_page_text":
        import asyncio

        from pdf_action_inspector.mcp_server import mcp

        return asyncio.run(
            mcp.call_tool(
                "get_page_text_content",
                {"file_path": path, "page_number": int(arg)},
            )
        )
    if operation == "mcp_page_spans":
        import asyncio

        from pdf_action_inspector.mcp_server import mcp

        return asyncio.run(
            mcp.call_tool(
                "get_page_information_by_spans",
                {"file_path": path, "page_spans": arg},
            )
        )
    if operation == "overview":
        from pdf_action_inspector.core.inspector import PDFActionInspector

        return PDFActionInspector().get_document_overview(path)
    raise AssertionError(f"unknown operation {operation}")


def _worker(operation: str, path: str, arg: str, queue) -> None:
    try:
        result = _normalize(_invoke(operation, path, arg))
        started = time.process_time()
        time.sleep(IDLE_SAMPLE_SECONDS)
        cpu_after = time.process_time() - started
        queue.put({"done": True, "result": result, "cpu_after": cpu_after})
    except Exception as exc:
        started = time.process_time()
        time.sleep(IDLE_SAMPLE_SECONDS)
        cpu_after = time.process_time() - started
        queue.put(
            {
                "done": True,
                "error": f"{type(exc).__name__}: {exc}",
                "cpu_after": cpu_after,
            }
        )


def _run(operation: str, path: Path, arg: str = ""):
    """Run one product call in a child process and require it to finish."""
    context = get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_worker, args=(operation, str(path), arg, queue)
    )
    process.start()
    deadline = time.monotonic() + RETURN_DEADLINE_SECONDS
    payload = None
    try:
        while time.monotonic() < deadline:
            if not queue.empty():
                payload = queue.get()
                break
            if not process.is_alive():
                if not queue.empty():
                    payload = queue.get()
                break
            time.sleep(0.05)
    finally:
        if process.is_alive():
            process.terminate()
            process.join(2)
        if process.is_alive():
            process.kill()
            process.join(1)
    assert payload is not None, (
        f"{operation} did not return within {RETURN_DEADLINE_SECONDS}s; "
        "the content-stream parser is still running"
    )
    assert payload["cpu_after"] < IDLE_CPU_SECONDS, (
        f"{operation} returned but kept a CPU core busy "
        f"({payload['cpu_after']:.3f}s of CPU during a {IDLE_SAMPLE_SECONDS}s idle window)"
    )
    return payload


def _result_text(payload) -> str:
    if "error" in payload:
        return payload["error"]
    result = payload["result"]
    if isinstance(result, str):
        return result
    return json.dumps(result)


EXTRACTION_CASES = [
    ("inspector_page_text", "0"),
    ("inspector_page_spans", "0-0"),
    ("mcp_page_text", "0"),
    ("mcp_page_spans", "0"),
]


def test_crafted_file_loads_under_the_size_limit(tmp_path):
    """Opening the file is not the hang. Extraction is."""
    path = _write_pdf(tmp_path, "unterminated.pdf", b"BT (Hello) Tj ET %")
    assert path.stat().st_size < 100 * 1024 * 1024
    raw = path.read_bytes()
    assert b"ET %\nendstream" in raw
    assert b"ET %\n\nendstream" not in raw

    payload = _run("overview", path)
    assert "error" not in payload
    overview = payload["result"]
    assert overview["basic_info"]["pages"] == 1


@pytest.mark.parametrize(("operation", "arg"), EXTRACTION_CASES)
def test_terminated_comment_still_extracts_text(operation, arg, tmp_path):
    """A comment that ends in a newline is ordinary page text."""
    path = _write_pdf(tmp_path, "terminated.pdf", b"BT (Hello) Tj ET %\n")
    payload = _run(operation, path, arg)
    assert "error" not in payload
    assert "Hello" in _result_text(payload)


@pytest.mark.parametrize(("operation", "arg"), EXTRACTION_CASES)
def test_unterminated_comment_extraction_returns(operation, arg, tmp_path):
    """A content stream ending in '%' must not trap the extraction call.

    Returning text or a bounded error is acceptable. Staying inside the
    parser, or returning while a parse thread keeps running, is not.
    """
    path = _write_pdf(tmp_path, "unterminated.pdf", b"BT (Hello) Tj ET %")
    payload = _run(operation, path, arg)
    text = _result_text(payload)
    assert text != ""
    if "error" not in payload:
        assert "Hello" in text
