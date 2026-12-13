#!/usr/bin/env python3
"""Security tests for the PDF loader's file-size cap.

The cap is the configured maximum (MAX_PDF_FILE_SIZE_MB, default 100). A load
must finish and must not retain more than that budget of file bytes when the
path is a device node, a symlink to one, or a FIFO, including when the path
still looks like a small regular file at the moment it is measured and is
replaced before it is opened.

These tests fail while that read is unbounded. They pass once every loader
entry point enforces the bound without blocking on a special file.

Operations that never read file bytes are not covered here:
clear_cache, clear_pdf_cache, and get_cache_status.

Run:
    python -m pytest tests/test_uncapped_special_file_read.py -v
"""

from __future__ import annotations

import os
import resource
import select
import signal
import subprocess
import sys
import tempfile
import time

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROBE_SCRIPT = os.path.abspath(__file__)

# A correct loader may read the configured maximum (1 MB in these tests) plus
# parser overhead. An uncapped read of a device that never returns EOF grows
# well past this budget; the parent stops the child once it does.
GROWTH_LIMIT_KB = 24 * 1024
# Hard stop so a child that is still inside read() cannot allocate without bound
# if the parent is late to notice. The failing reads reach this ceiling; a load
# that honors the 1 MB cap does not.
ADDRESS_SLACK_KB = 48 * 1024
CALL_TIMEOUT_SECONDS = 1.5
STARTUP_TIMEOUT_SECONDS = 30

# Every public operation that passes a caller-supplied path into the loader.
ENTRIES = [
    "cache.get_reader",
    "cache.set_password",
    "inspector.analyze_pdf_actions_security",
    "inspector.extract_pdf_actions",
    "inspector.get_document_overview",
    "inspector.get_page_text_content",
    "inspector.load_all_annotations",
    "inspector.get_trailer_object",
    "inspector.get_fields_by_name",
    "inspector.get_pdf_object_information",
    "inspector.load_all_annotations_in_page",
    "inspector.get_page_information_by_spans",
    "inspector.get_page_index_by_pdfobjnum",
    "inspector.set_password",
    "mcp.analyze_pdf_actions_security",
    "mcp.extract_pdf_actions",
    "mcp.get_document_overview",
    "mcp.get_page_text_content",
    "mcp.load_all_annotations",
    "mcp.get_trailer_object",
    "mcp.get_fields_by_name",
    "mcp.get_pdf_object_information",
    "mcp.load_all_annotations_in_page",
    "mcp.get_page_information_by_spans",
    "mcp.get_page_index_by_pdfobjnum",
    "mcp.set_pdf_password",
    "client.extract_pdf_actions",
    "client.get_page_text_content",
]


class ProbeResult:
    def __init__(self, completed: bool, output: str, growth_kb: int | None = None):
        self.completed = completed
        self.output = output
        self.stat_size = None
        self.max_bytes = None
        self.growth_kb = growth_kb
        for line in output.splitlines():
            if line.startswith("STAT_SIZE "):
                parts = line.split()
                self.stat_size = int(parts[1])
                self.max_bytes = int(parts[3])
            elif line.startswith("PEAK_KB "):
                parts = line.split()
                reported = int(parts[2]) - int(parts[1])
                if self.growth_kb is None:
                    self.growth_kb = reported
                else:
                    self.growth_kb = max(self.growth_kb, reported)


def _kill_process_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _child_hwm_kb(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


def _drain_ready_output(proc: subprocess.Popen, chunks: list[str]) -> bool:
    """Read until the child reports that the load is about to start."""
    assert proc.stdout is not None
    startup_deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    while time.monotonic() < startup_deadline:
        if proc.poll() is not None:
            return False
        readable, _, _ = select.select([proc.stdout], [], [], 0.2)
        if not readable:
            continue
        chunk = proc.stdout.readline()
        if chunk == "":
            return False
        chunks.append(chunk)
        if chunk.strip() == "READY":
            return True
    return False


def run_probe(mode: str, entry: str, call_timeout: float = CALL_TIMEOUT_SECONDS) -> ProbeResult:
    """Run one loader entry in a child so a blocking read cannot hang the suite."""
    env = os.environ.copy()
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env["MAX_PDF_FILE_SIZE_MB"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [sys.executable, PROBE_SCRIPT, "--probe", mode, entry],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    chunks: list[str] = []
    assert proc.stdout is not None
    try:
        if not _drain_ready_output(proc, chunks):
            _kill_process_group(proc)
            remainder = proc.stdout.read()
            return ProbeResult(False, "".join(chunks) + remainder)

        baseline = _child_hwm_kb(proc.pid)
        deadline = time.monotonic() + call_timeout
        exceeded = False
        peak_growth = 0
        while proc.poll() is None and time.monotonic() < deadline:
            hwm = _child_hwm_kb(proc.pid)
            if hwm is not None and baseline is not None:
                peak_growth = max(peak_growth, hwm - baseline)
                if hwm - baseline > GROWTH_LIMIT_KB:
                    exceeded = True
                    break
            readable, _, _ = select.select([proc.stdout], [], [], 0.02)
            if readable:
                chunk = proc.stdout.readline()
                if chunk:
                    chunks.append(chunk)
        timed_out = proc.poll() is None and not exceeded
        if exceeded or timed_out:
            _kill_process_group(proc)
        remainder = proc.stdout.read() if proc.stdout else ""
        output = "".join(chunks) + (remainder or "")
        completed = proc.returncode == 0 and not exceeded and not timed_out
        return ProbeResult(completed, output, peak_growth if baseline is not None else None)
    finally:
        _kill_process_group(proc)


def _assert_finished_within_bound(result: ProbeResult, entry: str, mode: str) -> None:
    assert result.stat_size is not None and result.max_bytes is not None, result.output
    assert result.stat_size <= result.max_bytes, (
        f"{entry} was not actually under the configured cap "
        f"(reported size {result.stat_size}, cap {result.max_bytes})"
    )
    assert result.completed and (
        result.growth_kb is None or result.growth_kb <= GROWTH_LIMIT_KB
    ), (
        f"{entry} did not finish inside the size cap for a {mode} path "
        f"(reported size {result.stat_size} bytes, cap {result.max_bytes} bytes, "
        f"resident growth {result.growth_kb} KB, bound {GROWTH_LIMIT_KB} KB). "
        f"The size reported by the operating system allowed the open, and the "
        f"following read did not stay within that cap.\n{result.output}"
    )


@pytest.mark.parametrize("entry", ENTRIES)
def test_fifo_load_finishes(entry: str) -> None:
    """A FIFO reports size 0, so the cap allows it, and open/read must not block."""
    result = run_probe("fifo", entry)
    _assert_finished_within_bound(result, entry, "fifo")


@pytest.mark.parametrize("entry", ENTRIES)
def test_device_node_load_stays_within_cap(entry: str) -> None:
    """A device node that never returns EOF must not be read without a byte cap."""
    result = run_probe("zero", entry)
    _assert_finished_within_bound(result, entry, "device")


@pytest.mark.parametrize("entry", ENTRIES)
def test_symlink_to_device_stays_within_cap(entry: str) -> None:
    """A symlink whose target is an infinite device is still that device once opened."""
    result = run_probe("symlink", entry)
    _assert_finished_within_bound(result, entry, "symlink-to-device")


@pytest.mark.parametrize("entry", ENTRIES)
def test_replacement_between_size_check_and_open_does_not_block(entry: str) -> None:
    """Replacing the path after it is measured must not turn the load into a blocking read.

    The child keeps a small regular file in place until the load opens it, then
    swaps in a FIFO with no writer. A second lookup of the reported size does
    not satisfy this test: the open that follows has to observe the FIFO.
    """
    result = run_probe("toctou", entry)
    assert "SWAPPED" in result.output, (
        f"{entry} never opened the path, so the replacement was not exercised.\n"
        f"{result.output}"
    )
    _assert_finished_within_bound(result, entry, "replaced-with-fifo")


def test_small_regular_pdf_still_loads() -> None:
    """The cap still allows an ordinary PDF that fits under it."""
    result = run_probe("regular", "regular", call_timeout=10)
    assert result.completed, result.output
    assert "PAGES cache=1" in result.output, result.output
    assert "PAGES inspector=1" in result.output, result.output
    assert "PAGES mcp=1" in result.output, result.output
    assert result.growth_kb is not None and result.growth_kb < GROWTH_LIMIT_KB


# --- child process ---------------------------------------------------------

def _status_kb(key: str) -> int:
    with open("/proc/self/status", "r", encoding="ascii") as handle:
        for line in handle:
            if line.startswith(key + ":"):
                return int(line.split()[1])
    raise RuntimeError(f"{key} missing from /proc/self/status")


def _limit_address_space() -> None:
    """Cap further allocation so an unbounded read cannot exhaust the machine."""
    current = _status_kb("VmSize") * 1024
    slack = ADDRESS_SLACK_KB * 1024
    resource.setrlimit(resource.RLIMIT_AS, (current + slack, current + slack))


def _write_blank_pdf(path: str) -> None:
    from PyPDF2 import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with open(path, "wb") as handle:
        writer.write(handle)


def _invoke(entry: str, path: str):
    from pdf_action_inspector.config.settings import settings
    from pdf_action_inspector.core.cache_manager import CacheManager
    from pdf_action_inspector.core.error_handler import ErrorHandler
    from pdf_action_inspector.core.inspector import PDFActionInspector

    settings.max_file_size_mb = 1
    kind, _, name = entry.partition(".")

    if kind == "cache":
        manager = CacheManager()
        if name == "get_reader":
            return manager.get_reader(path)
        if name == "set_password":
            return manager.set_password(path, "probe-password")
        raise AssertionError(f"unknown entry {entry}")

    if kind == "inspector":
        inspector = PDFActionInspector(CacheManager(), ErrorHandler())
        if name == "analyze_pdf_actions_security":
            return inspector.analyze_pdf_actions_security(path)
        if name == "extract_pdf_actions":
            return inspector.extract_pdf_actions(path)
        if name == "get_document_overview":
            return inspector.get_document_overview(path)
        if name == "get_page_text_content":
            return inspector.get_page_text_content(path, 0)
        if name == "load_all_annotations":
            return inspector.load_all_annotations(path)
        if name == "get_trailer_object":
            return inspector.get_trailer_object(path)
        if name == "get_fields_by_name":
            return inspector.get_fields_by_name(path, "Field")
        if name == "get_pdf_object_information":
            return inspector.get_pdf_object_information(path, 1)
        if name == "load_all_annotations_in_page":
            return inspector.load_all_annotations_in_page(path, 0)
        if name == "get_page_information_by_spans":
            return inspector.get_page_information_by_spans(path, "0")
        if name == "get_page_index_by_pdfobjnum":
            return inspector.get_page_index_by_pdfobjnum(path, 1)
        if name == "set_password":
            return inspector.set_password(path, "probe-password")
        raise AssertionError(f"unknown entry {entry}")

    if kind == "mcp":
        from pdf_action_inspector import mcp_server

        settings.max_file_size_mb = 1
        tool = getattr(mcp_server, name)
        if name == "get_page_text_content":
            return tool(path, 0)
        if name == "get_fields_by_name":
            return tool(path, "Field")
        if name == "get_pdf_object_information":
            return tool(path, 1)
        if name == "load_all_annotations_in_page":
            return tool(path, 0)
        if name == "get_page_information_by_spans":
            return tool(path, "0")
        if name == "get_page_index_by_pdfobjnum":
            return tool(path, 1)
        if name == "set_pdf_password":
            return tool(path, "probe-password")
        return tool(path)

    if kind == "client":
        import asyncio

        from fastmcp import Client
        from pdf_action_inspector import mcp_server

        settings.max_file_size_mb = 1
        arguments = {"file_path": path}
        if name == "get_page_text_content":
            arguments["page_number"] = 0

        async def _call():
            async with Client(mcp_server.mcp) as client:
                return await client.call_tool(name, arguments, raise_on_error=False)

        return asyncio.run(_call())

    raise AssertionError(f"unknown entry {entry}")


def _prepare_path(mode: str, directory: str) -> str:
    if mode == "zero":
        return "/dev/zero"
    if mode == "fifo":
        path = os.path.join(directory, "pipe")
        os.mkfifo(path)
        return path
    if mode == "symlink":
        path = os.path.join(directory, "device-link")
        os.symlink("/dev/zero", path)
        return path
    if mode in {"toctou", "regular"}:
        path = os.path.join(directory, "document.pdf")
        _write_blank_pdf(path)
        return path
    raise AssertionError(f"unknown mode {mode}")


def _install_swap_hook(target: str, fifo_path: str) -> None:
    state = {"done": False}

    def hook(event, args):
        if event != "open" or state["done"] or not args:
            return
        raw = args[0]
        if isinstance(raw, bytes):
            raw = os.fsdecode(raw)
        if not isinstance(raw, (str, os.PathLike)):
            return
        if os.path.abspath(raw) != target:
            return
        state["done"] = True
        held = target + ".held"
        os.rename(target, held)
        os.rename(fifo_path, target)
        print("SWAPPED", flush=True)

    sys.addaudithook(hook)


def _warmup(entry: str) -> None:
    """Import the loader before the call is timed or the address cap is applied."""
    kind, _, _name = entry.partition(".")
    from pdf_action_inspector.config.settings import settings
    from pdf_action_inspector.core.cache_manager import CacheManager  # noqa: F401
    from pdf_action_inspector.core.error_handler import ErrorHandler  # noqa: F401
    from pdf_action_inspector.core.inspector import PDFActionInspector  # noqa: F401

    settings.max_file_size_mb = 1
    if kind in {"mcp", "client", "regular"}:
        from pdf_action_inspector import mcp_server  # noqa: F401
    if kind == "client":
        from fastmcp import Client  # noqa: F401


def _run_regular(directory: str) -> None:
    import json

    from pdf_action_inspector.config.settings import settings
    from pdf_action_inspector.core.cache_manager import CacheManager
    from pdf_action_inspector.core.error_handler import ErrorHandler
    from pdf_action_inspector.core.inspector import PDFActionInspector
    from pdf_action_inspector import mcp_server

    settings.max_file_size_mb = 1
    path = _prepare_path("regular", directory)
    print(f"STAT_SIZE {os.path.getsize(path)} MAX {settings.get_max_file_size_bytes()}", flush=True)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("READY", flush=True)

    reader = CacheManager().get_reader(path)
    print(f"PAGES cache={len(reader.pages)}", flush=True)

    overview = PDFActionInspector(CacheManager(), ErrorHandler()).get_document_overview(path)
    print(f"PAGES inspector={overview['basic_info']['pages']}", flush=True)

    mcp_overview = json.loads(mcp_server.get_document_overview(path))
    print(f"PAGES mcp={mcp_overview['basic_info']['pages']}", flush=True)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"PEAK_KB {before} {after}", flush=True)


def _probe_main(mode: str, entry: str) -> None:
    sys.path.insert(0, REPO_ROOT)
    os.environ["MAX_PDF_FILE_SIZE_MB"] = "1"

    if mode == "regular":
        _warmup("regular")
        with tempfile.TemporaryDirectory(prefix="pdf-loader-regular-") as directory:
            _run_regular(directory)
        return

    from pdf_action_inspector.config.settings import settings

    _warmup(entry)
    settings.max_file_size_mb = 1
    with tempfile.TemporaryDirectory(prefix="pdf-loader-probe-") as directory:
        path = _prepare_path(mode, directory)
        if mode == "toctou":
            fifo_path = os.path.join(directory, "pipe")
            os.mkfifo(fifo_path)
            _install_swap_hook(path, fifo_path)
        if mode in {"zero", "symlink"}:
            _limit_address_space()
        print(
            f"STAT_SIZE {os.path.getsize(path)} MAX {settings.get_max_file_size_bytes()}",
            flush=True,
        )
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print("READY", flush=True)
        try:
            _invoke(entry, path)
        except BaseException as exc:
            print(f"CAUGHT {type(exc).__name__}", flush=True)
        after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"PEAK_KB {before} {after}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--probe":
        _probe_main(sys.argv[2], sys.argv[3])
