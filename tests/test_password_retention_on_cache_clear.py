"""Per-file cache clear must not leave an encrypted PDF readable.

A caller that clears one path has dropped that file's session. A later open
of the same path that does not present a password must not return document
text, form values, or actions. These tests fail while that still happens.
"""

import json
from pathlib import Path

import pytest
from PyPDF2 import PdfWriter
from PyPDF2.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
    TextStringObject,
)

from pdf_action_inspector.core.cache_manager import CacheManager
from pdf_action_inspector.core.inspector import PDFActionInspector
from pdf_action_inspector.mcp_server import (
    analyze_pdf_actions_security,
    clear_pdf_cache,
    extract_pdf_actions,
    get_document_overview,
    get_fields_by_name,
    get_page_index_by_pdfobjnum,
    get_page_information_by_spans,
    get_page_text_content,
    get_trailer_object,
    load_all_annotations,
    load_all_annotations_in_page,
    set_pdf_password,
)
from pdf_action_inspector.utils.action_extractor import action_extractor
from pdf_action_inspector.utils.pdf_utils import pdf_utils

# Obvious placeholder, not a real credential.
PLACEHOLDER_PASSWORD = "placeholder"

TEXT_MARKER = "CONFIDENTIAL-MARKER"
FIELD_MARKER = "CONFIDENTIAL-FIELD"
ACTION_MARKER = "CONFIDENTIAL-ACTION"
MARKERS = (TEXT_MARKER, FIELD_MARKER, ACTION_MARKER)
FIELD_NAME = "AccountNumber"


def _write_encrypted_pdf(directory: Path) -> Path:
    """Build an encrypted PDF whose text, field value, and action are distinct."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    page = writer.pages[0]

    content = DecodedStreamObject()
    content.set_data(
        f"BT /F1 18 Tf 72 720 Td ({TEXT_MARKER}) Tj ET".encode("ascii")
    )
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Contents")] = writer._add_object(content)
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): writer._add_object(font)}
            )
        }
    )

    action = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Action"),
            NameObject("/S"): NameObject("/JavaScript"),
            NameObject("/JS"): TextStringObject(ACTION_MARKER),
        }
    )
    action_ref = writer._add_object(action)
    field = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Annot"),
            NameObject("/Subtype"): NameObject("/Widget"),
            NameObject("/FT"): NameObject("/Tx"),
            NameObject("/T"): TextStringObject(FIELD_NAME),
            NameObject("/V"): TextStringObject(FIELD_MARKER),
            NameObject("/Contents"): TextStringObject(FIELD_MARKER),
            NameObject("/Rect"): ArrayObject(
                [
                    NumberObject(72),
                    NumberObject(100),
                    NumberObject(300),
                    NumberObject(130),
                ]
            ),
            NameObject("/A"): action_ref,
            NameObject("/Ff"): NumberObject(0),
        }
    )
    field_ref = writer._add_object(field)
    page[NameObject("/Annots")] = ArrayObject([field_ref])
    writer._root_object[NameObject("/AcroForm")] = writer._add_object(
        DictionaryObject({NameObject("/Fields"): ArrayObject([field_ref])})
    )
    writer._root_object[NameObject("/OpenAction")] = action_ref

    writer.encrypt(user_password=PLACEHOLDER_PASSWORD)
    path = directory / "encrypted.pdf"
    with path.open("wb") as handle:
        writer.write(handle)
    return path


def _as_text(payload) -> str:
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, default=str)


def _markers_in(payload) -> list:
    text = _as_text(payload)
    return [marker for marker in MARKERS if marker in text]


def _assert_withheld(payload, label: str) -> None:
    found = _markers_in(payload)
    assert not found, f"{label} returned document content after the file was cleared: {found}"


def _reader_disclosure(cache: CacheManager, file_path: str):
    """Return text, fields, and actions from a password-less open, or empty on refusal."""
    try:
        reader = cache.get_reader(file_path)
    except Exception:
        return "", {}, {}
    try:
        text = reader.pages[0].extract_text() or ""
    except Exception:
        text = ""
    fields = pdf_utils.find_form_fields_by_name(reader, FIELD_NAME)
    actions = action_extractor.extract_all_actions(reader)
    return text, fields, actions


def _assert_reader_withheld(cache: CacheManager, file_path: str) -> None:
    text, fields, actions = _reader_disclosure(cache, file_path)
    _assert_withheld(text, "reader text")
    _assert_withheld(fields, "form fields")
    _assert_withheld(actions, "actions")


def _inspector_reads(inspector: PDFActionInspector, file_path: str):
    path = str(file_path)
    return {
        "get_page_text_content": inspector.get_page_text_content(path),
        "get_fields_by_name": inspector.get_fields_by_name(path, FIELD_NAME),
        "extract_pdf_actions": inspector.extract_pdf_actions(path),
        "get_document_overview": inspector.get_document_overview(path),
        "analyze_pdf_actions_security": inspector.analyze_pdf_actions_security(path),
        "get_page_information_by_spans": inspector.get_page_information_by_spans(path, "0"),
        "load_all_annotations": inspector.load_all_annotations(path),
        "load_all_annotations_in_page": inspector.load_all_annotations_in_page(path, 0),
        "get_trailer_object": inspector.get_trailer_object(path),
        "get_page_index_by_pdfobjnum": inspector.get_page_index_by_pdfobjnum(path, 1),
    }


def _mcp_reads(file_path: str):
    path = str(file_path)
    return {
        "get_page_text_content": get_page_text_content(path),
        "get_fields_by_name": get_fields_by_name(path, FIELD_NAME),
        "extract_pdf_actions": extract_pdf_actions(path),
        "get_document_overview": get_document_overview(path),
        "analyze_pdf_actions_security": analyze_pdf_actions_security(path),
        "get_page_information_by_spans": get_page_information_by_spans(path, "0"),
        "load_all_annotations": load_all_annotations(path),
        "load_all_annotations_in_page": load_all_annotations_in_page(path, 0),
        "get_trailer_object": get_trailer_object(path),
        "get_page_index_by_pdfobjnum": get_page_index_by_pdfobjnum(path, 1),
    }


def _assert_reads_withheld(reads: dict, label: str) -> None:
    leaked = {name: _markers_in(payload) for name, payload in reads.items()}
    leaked = {name: markers for name, markers in leaked.items() if markers}
    assert not leaked, f"{label} still returned document content: {leaked}"


def _assert_secrets_were_readable(reads: dict) -> None:
    """The fixture itself must expose every marker before the clear under test."""
    seen = set()
    for payload in reads.values():
        seen.update(_markers_in(payload))
    missing = [marker for marker in MARKERS if marker not in seen]
    assert not missing, f"fixture did not expose {missing} before clear"


@pytest.fixture
def encrypted_pdf(tmp_path):
    return _write_encrypted_pdf(tmp_path)


def test_encrypted_pdf_is_unreadable_before_a_password_is_stored(encrypted_pdf):
    cache = CacheManager()
    _assert_reader_withheld(cache, str(encrypted_pdf))


def test_presenting_the_password_still_opens_the_file_after_per_file_clear(encrypted_pdf):
    path = str(encrypted_pdf)
    cache = CacheManager()
    cache.set_password(path, PLACEHOLDER_PASSWORD)
    cache.clear_cache(path)

    reader = cache.get_reader(path, PLACEHOLDER_PASSWORD)
    assert TEXT_MARKER in (reader.pages[0].extract_text() or "")
    fields = pdf_utils.find_form_fields_by_name(reader, FIELD_NAME)
    actions = action_extractor.extract_all_actions(reader)
    assert FIELD_MARKER in _as_text(fields)
    assert ACTION_MARKER in _as_text(actions)


def test_full_clear_on_the_cache_that_holds_the_password_withholds_the_document(
    encrypted_pdf,
):
    path = str(encrypted_pdf)
    cache = CacheManager()
    cache.set_password(path, PLACEHOLDER_PASSWORD)
    cache.get_reader(path)
    cache.clear_cache()
    _assert_reader_withheld(cache, path)


def test_per_file_clear_withholds_document_when_only_the_password_entry_remains(
    encrypted_pdf,
):
    """set_password caches a reader under a key that includes the password.

    A later password-less open uses a different cache key, so it only succeeds
    when the stored password is still applied after that file's cache is cleared.
    """
    path = str(encrypted_pdf)
    cache = CacheManager()
    cache.set_password(path, PLACEHOLDER_PASSWORD)
    cache.clear_cache(path)
    _assert_reader_withheld(cache, path)


def test_per_file_clear_withholds_document_already_cached_without_a_password(
    encrypted_pdf,
):
    """A password-less open caches the decrypted reader under the no-password key.

    Clearing that file must drop that reader as well as the stored password.
    Looking the path up again after the clear must not return the document.
    """
    path = str(encrypted_pdf)
    cache = CacheManager()
    cache.set_password(path, PLACEHOLDER_PASSWORD)
    text, fields, actions = _reader_disclosure(cache, path)
    assert TEXT_MARKER in text
    assert FIELD_MARKER in _as_text(fields)
    assert ACTION_MARKER in _as_text(actions)

    cache.clear_cache(path)
    _assert_reader_withheld(cache, path)


def test_default_inspector_per_file_clear_withholds_text_fields_and_actions(
    encrypted_pdf,
):
    path = str(encrypted_pdf)
    inspector = PDFActionInspector()
    inspector.cache_manager.set_password(path, PLACEHOLDER_PASSWORD)
    before = _inspector_reads(inspector, path)
    _assert_secrets_were_readable(before)

    inspector.clear_cache(path)
    _assert_reads_withheld(_inspector_reads(inspector, path), "PDFActionInspector.clear_cache")


def test_default_inspector_set_password_then_per_file_clear_withholds_document(
    encrypted_pdf,
):
    path = str(encrypted_pdf)
    inspector = PDFActionInspector()
    inspector.set_password(path, PLACEHOLDER_PASSWORD)
    before = _inspector_reads(inspector, path)
    _assert_secrets_were_readable(before)

    inspector.clear_cache(path)
    _assert_reads_withheld(
        _inspector_reads(inspector, path),
        "PDFActionInspector.set_password and clear_cache",
    )


def test_inspector_given_its_own_cache_per_file_clear_withholds_document(encrypted_pdf):
    """The MCP server constructs the inspector with its own cache manager.

    Clearing through the inspector must revoke later reads on that same inspector.
    """
    path = str(encrypted_pdf)
    cache = CacheManager()
    inspector = PDFActionInspector(cache)
    cache.set_password(path, PLACEHOLDER_PASSWORD)
    before = _inspector_reads(inspector, path)
    _assert_secrets_were_readable(before)

    inspector.clear_cache(path)
    _assert_reads_withheld(
        _inspector_reads(inspector, path),
        "inspector constructed with its own cache",
    )


def test_inspector_given_its_own_cache_full_clear_withholds_document(encrypted_pdf):
    path = str(encrypted_pdf)
    cache = CacheManager()
    inspector = PDFActionInspector(cache)
    cache.set_password(path, PLACEHOLDER_PASSWORD)
    inspector.get_page_text_content(path)

    inspector.clear_cache()
    _assert_reads_withheld(
        _inspector_reads(inspector, path),
        "full clear on an inspector constructed with its own cache",
    )


def test_mcp_per_file_clear_withholds_text_fields_and_actions(encrypted_pdf):
    path = str(encrypted_pdf)
    stored = json.loads(set_pdf_password(path, PLACEHOLDER_PASSWORD))
    assert stored.get("success") is True
    _assert_secrets_were_readable(_mcp_reads(path))

    clear_pdf_cache(path)
    _assert_reads_withheld(_mcp_reads(path), "clear_pdf_cache(path)")


def test_mcp_full_clear_withholds_text_fields_and_actions(encrypted_pdf):
    path = str(encrypted_pdf)
    stored = json.loads(set_pdf_password(path, PLACEHOLDER_PASSWORD))
    assert stored.get("success") is True
    get_page_text_content(path)

    clear_pdf_cache()
    _assert_reads_withheld(_mcp_reads(path), "clear_pdf_cache()")
