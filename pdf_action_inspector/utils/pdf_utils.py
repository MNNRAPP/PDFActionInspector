#!/usr/bin/env python3
"""
PDF Processing Utility Functions
"""

import json
import logging
from contextlib import contextmanager
from typing import Dict, Any, Iterator, List, Optional

from pypdf import PdfReader, apply_configuration
from pypdf.generic import (
    ArrayObject,
    DictionaryObject,
    EncodedStreamObject,
    IndirectObject,
    NameObject,
    StreamObject,
    TextStringObject,
)

from ..config.settings import settings

_FONT_STREAM_KEYS = ("/ToUnicode", "/Encoding")
_FONT_FILE_KEYS = ("/FontFile", "/FontFile2", "/FontFile3")


class DecodeLimitExceeded(MemoryError):
    """
    Stops text extraction once a decode or output limit is reached.

    Subclasses MemoryError because pypdf swallows other exceptions raised
    while it extracts text from form XObjects, and keeps going.
    """


@contextmanager
def bounded_stream_decoding() -> Iterator[None]:
    """Cap the decoded size of every stream pypdf decodes in this context."""
    limit = settings.get_max_decoded_stream_bytes()
    with apply_configuration(
        zlib_maximum_output_length=limit,
        lzw_maximum_output_length=limit,
        run_length_maximum_output_length=limit,
        brotli_maximum_output_length=limit,
        jbig2_maximum_output_length=limit,
        array_based_stream_maximum_output_length=limit,
    ):
        yield


class TextBudget:
    """Number of text characters a request may still extract."""

    def __init__(self, max_chars: Optional[int] = None):
        self.remaining = settings.get_max_extracted_text_chars() if max_chars is None else max_chars

    def take(self, count: int) -> None:
        self.remaining -= count
        if self.remaining < 0:
            raise DecodeLimitExceeded("Extracted text exceeds the per-request limit")


class PDFUtils:
    """PDF Processing Utility Class"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def dereference_object(self, obj):
        """
        Safely dereference an IndirectObject to get the actual object.
        
        Args:
            obj: Any object that might be an IndirectObject
            
        Returns:
            The dereferenced object, or the original object if it's not an IndirectObject
        """
        if isinstance(obj, IndirectObject):
            try:
                return obj.get_object()
            except Exception as e:
                self.logger.warning(f"Failed to dereference IndirectObject: {e}")
                return None
        return obj
    
    def get_document_basic_info(self, reader: PdfReader, file_path: str) -> Dict[str, Any]:
        """Get document basic information"""
        try:
            metadata = reader.metadata or {}
            
            return {
                "filename": file_path.split("/")[-1] if "/" in file_path else file_path.split("\\")[-1],
                "pages": len(reader.pages),
                "encrypted": reader.is_encrypted,
                "pdf_version": getattr(reader, 'pdf_header', 'Unknown'),
                "title": str(metadata.get('/Title', '')) if metadata.get('/Title') else '',
                "author": str(metadata.get('/Author', '')) if metadata.get('/Author') else '',
                "creator": str(metadata.get('/Creator', '')) if metadata.get('/Creator') else '',
                "producer": str(metadata.get('/Producer', '')) if metadata.get('/Producer') else '',
                "creation_date": str(metadata.get('/CreationDate', '')) if metadata.get('/CreationDate') else '',
                "modification_date": str(metadata.get('/ModDate', '')) if metadata.get('/ModDate') else ''
            }
        except Exception as e:
            self.logger.error(f"Failed to get document basic information: {e}")
            return {"error": str(e)}
    
    def _font_streams(self, font) -> Iterator[StreamObject]:
        font = self.dereference_object(font)
        if not isinstance(font, DictionaryObject):
            return
        for key in _FONT_STREAM_KEYS:
            stream = self.dereference_object(font.get(key))
            if isinstance(stream, StreamObject):
                yield stream
        descriptor = self.dereference_object(font.get("/FontDescriptor"))
        if isinstance(descriptor, DictionaryObject):
            for key in _FONT_FILE_KEYS:
                stream = self.dereference_object(descriptor.get(key))
                if isinstance(stream, StreamObject):
                    yield stream
        descendants = self.dereference_object(font.get("/DescendantFonts"))
        if isinstance(descendants, ArrayObject):
            for descendant in descendants:
                descendant = self.dereference_object(descendant)
                if descendant is not font:
                    yield from self._font_streams(descendant)

    def _text_streams(self, page) -> Iterator[StreamObject]:
        """
        Yield the streams text extraction decodes for this page.

        Content streams in a /Contents array are yielded once per entry, because
        pypdf concatenates them. Resource streams are yielded once each.
        """
        contents = self.dereference_object(page.get("/Contents"))
        if isinstance(contents, ArrayObject):
            for item in contents:
                item = self.dereference_object(item)
                if isinstance(item, StreamObject):
                    yield item
        elif isinstance(contents, StreamObject):
            yield contents

        seen = set()
        pending = [self.dereference_object(page.get("/Resources"))]
        while pending:
            resources = pending.pop()
            if not isinstance(resources, DictionaryObject) or id(resources) in seen:
                continue
            seen.add(id(resources))
            fonts = self.dereference_object(resources.get("/Font"))
            if isinstance(fonts, DictionaryObject):
                for font in fonts.values():
                    for stream in self._font_streams(font):
                        if id(stream) not in seen:
                            seen.add(id(stream))
                            yield stream
            xobjects = self.dereference_object(resources.get("/XObject"))
            if isinstance(xobjects, DictionaryObject):
                for xobject in xobjects.values():
                    xobject = self.dereference_object(xobject)
                    if (
                        isinstance(xobject, StreamObject)
                        and xobject.get("/Subtype") == "/Form"
                        and id(xobject) not in seen
                    ):
                        seen.add(id(xobject))
                        yield xobject
                        pending.append(self.dereference_object(xobject.get("/Resources")))

    def _decode_text_streams(self, page, decoded: List[StreamObject]) -> None:
        """Decode every stream text extraction reads, within the per-page budget."""
        remaining = settings.get_max_decoded_page_bytes()
        for stream in self._text_streams(page):
            decoded.append(stream)
            remaining -= len(stream.get_data())
            if remaining < 0:
                raise DecodeLimitExceeded(
                    f"Decoded page content exceeds the limit of {settings.max_decoded_page_mb} MB"
                )

    def extract_text_from_page(
        self, reader: PdfReader, page_number: int, text_budget: Optional[TextBudget] = None
    ) -> Dict[str, Any]:
        """Extract text from specified page"""
        decoded: List[StreamObject] = []
        try:
            if page_number >= len(reader.pages):
                return {"error": f"Page number out of range: {page_number}"}
            
            if text_budget is None:
                text_budget = TextBudget()
            page = reader.pages[page_number]
            with bounded_stream_decoding():
                self._decode_text_streams(page, decoded)
                text_content = page.extract_text(
                    visitor_text=lambda text, *_: text_budget.take(len(text))
                )
            
            # Get page information
            mediabox = page.mediabox if hasattr(page, 'mediabox') else None
            rotation = page.get('/Rotate', 0)
            
            return {
                "page_number": page_number,
                "text_content": text_content,
                "text_length": len(text_content),
                "metadata": {
                    "mediabox": [float(x) for x in mediabox] if mediabox else None,
                    "rotation": rotation
                }
            }
        except Exception as e:
            self.logger.error(f"Failed to extract page text: {e}")
            return {"error": str(e)}
        finally:
            # The cached reader would otherwise keep every decoded stream alive.
            for stream in decoded:
                if isinstance(stream, EncodedStreamObject):
                    stream.decoded_self = None
    
    def parse_trailer_object(self, reader: PdfReader) -> Dict[str, Any]:
        """Parse PDF Trailer object"""
        try:
            trailer = reader.trailer
            
            result = {
                "trailer_keys": list(trailer.keys()) if trailer else [],
                "analysis": {
                    "has_root": "/Root" in trailer if trailer else False,
                    "has_info": "/Info" in trailer if trailer else False,
                    "encrypted": "/Encrypt" in trailer if trailer else False,
                    "has_previous_xref": "/Prev" in trailer if trailer else False
                }
            }
            
            # Safely extract trailer content
            if trailer:
                safe_trailer = {}
                for key, value in trailer.items():
                    try:
                        # Dereference if it's an IndirectObject
                        dereferenced_value = self.dereference_object(value)
                        
                        if isinstance(dereferenced_value, (str, int, float, bool)):
                            safe_trailer[str(key)] = dereferenced_value
                        elif isinstance(value, IndirectObject):
                            safe_trailer[str(key)] = f"IndirectObject({value.idnum}, {value.generation})"
                        else:
                            safe_trailer[str(key)] = str(type(dereferenced_value).__name__)
                    except:
                        safe_trailer[str(key)] = "UnparsableValue"
                
                result["trailer_content"] = safe_trailer
            
            return result
            
        except Exception as e:
            self.logger.error(f"Failed to parse Trailer object: {e}")
            return {"error": str(e)}
    
    def find_form_fields_by_name(self, reader: PdfReader, field_name: str) -> Dict[str, Any]:
        """Find form fields by name"""
        try:
            result = {
                "field_name": field_name,
                "found_fields": [],
                "total_found": 0
            }
            
            # Check if there are forms
            root_obj = self.dereference_object(reader.trailer.get("/Root", {}))
            
            if not isinstance(root_obj, DictionaryObject) or "/AcroForm" not in root_obj:
                return result
            
            # Recursively search fields
            def search_fields(fields, parent_name=""):
                if not fields:
                    return
                
                for field in fields:
                    field = self.dereference_object(field)
                    
                    if not isinstance(field, DictionaryObject):
                        continue
                    
                    # Get field name
                    current_name = self.dereference_object(field.get("/T", ""))
                    if current_name is None:
                        current_name = ""
                    else:
                        current_name = str(current_name)
                    
                    full_name = f"{parent_name}.{current_name}" if parent_name else current_name
                    
                    # Check if it matches - ensure full_name is a string
                    full_name_str = str(full_name) if not isinstance(full_name, str) else full_name
                    if field_name.lower() in full_name_str.lower():
                        field_info = {
                            "name": full_name_str,
                            "type": str(field.get("/FT", "Unknown")),
                            "value": str(field.get("/V", "")),
                            "flags": field.get("/Ff", 0)
                        }
                        result["found_fields"].append(field_info)
                    
                    # Recursively search child fields
                    kids = field.get("/Kids")
                    if kids:
                        search_fields(kids, full_name_str)
            
            # Start searching
            acro_form = self.dereference_object(reader.trailer["/Root"].get("/AcroForm"))
            if acro_form:
                fields = acro_form.get("/Fields", [])
                search_fields(fields)
            
            result["total_found"] = len(result["found_fields"])
            return result
            
        except Exception as e:
            self.logger.error(f"Failed to find form fields: {e}")
            return {"error": str(e)}
    
    def get_pdf_object_info(self, reader: PdfReader, object_number: int) -> Dict[str, Any]:
        """Get PDF object information"""
        try:
            result = {
                "object_number": object_number,
                "found": False,
                "object_info": {}
            }
            
            # Try to get object
            try:
                obj = reader.get_object(object_number)
                result["found"] = True
                result["object_info"] = {
                    "type": type(obj).__name__,
                    "keys": list(obj.keys()) if hasattr(obj, 'keys') else [],
                    "size": len(obj) if hasattr(obj, '__len__') else "Unknown"
                }
                
                # If it's a dictionary object, try to get some safe key-values
                if isinstance(obj, DictionaryObject):
                    safe_content = {}
                    for key, value in obj.items():
                        try:
                            if isinstance(value, (str, int, float, bool)):
                                safe_content[str(key)] = value
                            elif isinstance(value, NameObject):
                                safe_content[str(key)] = str(value)
                            else:
                                safe_content[str(key)] = type(value).__name__
                        except:
                            safe_content[str(key)] = "UnparsableValue"
                    
                    result["object_info"]["content_sample"] = safe_content
                
            except Exception as e:
                result["found"] = False
                result["error"] = f"Object {object_number} does not exist or cannot be accessed: {e}"

            return result
            
        except Exception as e:
            self.logger.error(f"Failed to get PDF object information: {e}")
            return {"error": str(e)}
    
    def parse_page_spans(self, page_spans: str, total_pages: int) -> List[int]:
        """Parse page range string"""
        try:
            pages = []
            parts = page_spans.split(',')
            
            for part in parts:
                part = part.strip()
                if '-' in part:
                    # Range format: 0-2
                    start, end = part.split('-', 1)
                    start = int(start.strip())
                    end = int(end.strip())
                    pages.extend(range(max(0, start), min(total_pages, end + 1)))
                else:
                    # Single page format: 5
                    page_num = int(part.strip())
                    if 0 <= page_num < total_pages:
                        pages.append(page_num)
            
            return sorted(list(set(pages)))  # Remove duplicates and sort
            
        except Exception as e:
            self.logger.error(f"Failed to parse page range: {e}")
            return []


# Global PDF utils instance
pdf_utils = PDFUtils()
