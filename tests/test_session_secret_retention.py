"""Session secrets must die when the operator clears the cache.

The MCP tools are the product entry points. After set_pdf_password, a later
call that passes only a file path can read an encrypted PDF. clear_pdf_cache
and get_cache_status must apply to that same live session: once a file is
cleared, path-only calls must refuse it, and status must show the file while
the session can still open it.

load_all_annotations is not asserted. It raises before returning annotation
content even when a reader was decrypted, so a refusal check would pass while
the password was still live. The idle reader cleanup thread is not asserted
either: these tests cover the explicit clear and status tools.
"""

import json
from pathlib import Path

from PyPDF2 import PdfWriter
from PyPDF2.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
    TextStringObject,
)

from pdf_action_inspector import mcp_server

# Obvious placeholder used only to encrypt a synthetic file created below.
PLACEHOLDER_PASSWORD = "placeholder"
MARKER = "SESSION_RETENTION_MARKER"
FIELD_NAME = "RetentionField"


def _write_encrypted(path: Path) -> Path:
    """Build a small encrypted PDF whose text, action, field, and note carry MARKER."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    page = writer.pages[0]

    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 18 Tf 72 720 Td ({MARKER}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)

    writer.add_metadata({"/Title": MARKER})

    open_action = DictionaryObject(
        {
            NameObject("/S"): NameObject("/JavaScript"),
            NameObject("/JS"): TextStringObject(MARKER),
        }
    )
    writer._root_object[NameObject("/OpenAction")] = writer._add_object(open_action)

    note = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Annot"),
            NameObject("/Subtype"): NameObject("/Text"),
            NameObject("/Contents"): TextStringObject(MARKER),
            NameObject("/Rect"): ArrayObject(
                [NumberObject(0), NumberObject(0), NumberObject(20), NumberObject(20)]
            ),
        }
    )
    field = DictionaryObject(
        {
            NameObject("/FT"): NameObject("/Tx"),
            NameObject("/T"): TextStringObject(FIELD_NAME),
            NameObject("/V"): TextStringObject(MARKER),
            NameObject("/Subtype"): NameObject("/Widget"),
            NameObject("/Rect"): ArrayObject(
                [
                    NumberObject(30),
                    NumberObject(0),
                    NumberObject(130),
                    NumberObject(20),
                ]
            ),
        }
    )
    note_ref = writer._add_object(note)
    field_ref = writer._add_object(field)
    page[NameObject("/Annots")] = ArrayObject([note_ref, field_ref])
    acro = DictionaryObject({NameObject("/Fields"): ArrayObject([field_ref])})
    writer._root_object[NameObject("/AcroForm")] = writer._add_object(acro)

    writer.encrypt(user_password=PLACEHOLDER_PASSWORD)
    with path.open("wb") as handle:
        writer.write(handle)
    return path


def _write_plain(path: Path) -> Path:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with path.open("wb") as handle:
        writer.write(handle)
    return path


def _unlock(path: Path) -> None:
    result = json.loads(mcp_server.set_pdf_password(str(path), PLACEHOLDER_PASSWORD))
    assert result.get("success") is True
    opened = mcp_server.get_page_text_content(str(path), 0)
    assert MARKER in opened


def _is_refusal(payload: str) -> bool:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return False
    return isinstance(data, dict) and data.get("success") is False


def _path_only_results(path: Path):
    file_path = str(path)
    return (
        ("analyze_pdf_actions_security", mcp_server.analyze_pdf_actions_security(file_path)),
        ("extract_pdf_actions", mcp_server.extract_pdf_actions(file_path)),
        ("get_document_overview", mcp_server.get_document_overview(file_path)),
        ("get_page_text_content", mcp_server.get_page_text_content(file_path, 0)),
        ("get_fields_by_name", mcp_server.get_fields_by_name(file_path, FIELD_NAME)),
        ("get_trailer_object", mcp_server.get_trailer_object(file_path)),
        ("get_pdf_object_information", mcp_server.get_pdf_object_information(file_path, 1)),
        ("load_all_annotations_in_page", mcp_server.load_all_annotations_in_page(file_path, 0)),
        ("get_page_information_by_spans", mcp_server.get_page_information_by_spans(file_path, "0")),
        ("get_page_index_by_pdfobjnum", mcp_server.get_page_index_by_pdfobjnum(file_path, 1)),
    )


def _assert_path_only_calls_refuse(path: Path) -> None:
    for name, payload in _path_only_results(path):
        assert _is_refusal(payload), name
        assert MARKER not in payload, name


def test_full_cache_clear_stops_passwordless_disclosure(tmp_path):
    """Clearing the whole cache must drop path-only access, including after another file is opened."""
    secret = _write_encrypted(tmp_path / "secret.pdf")
    other = _write_plain(tmp_path / "other.pdf")
    _unlock(secret)

    mcp_server.clear_pdf_cache()

    other_overview = mcp_server.get_document_overview(str(other))
    assert json.loads(other_overview).get("success") is not False

    _assert_path_only_calls_refuse(secret)


def test_single_file_cache_clear_stops_passwordless_disclosure(tmp_path):
    """Clearing one path must drop that path's stored password and decrypted readers."""
    secret = _write_encrypted(tmp_path / "secret.pdf")
    _unlock(secret)

    mcp_server.clear_pdf_cache(str(secret))

    _assert_path_only_calls_refuse(secret)


def test_cache_status_reports_the_live_session(tmp_path):
    """Status must name a file while a path-only call can still read it."""
    secret = _write_encrypted(tmp_path / "secret.pdf")
    _unlock(secret)

    status = mcp_server.get_cache_status()
    opened = mcp_server.get_page_text_content(str(secret), 0)

    assert MARKER in opened
    assert str(secret) in status
