#!/usr/bin/env python3
"""
Configuration Management Module
Handle environment variables and system configuration
"""

import os
import logging
from typing import Optional


class Settings:
    """System Configuration Manager"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self._load_settings()
    
    def _load_settings(self):
        """Load configuration settings"""
        # Cache configuration
        self.cache_timeout = int(os.getenv('PDF_CACHE_TIMEOUT_SECONDS', '120'))
        
        # Log configuration
        self.log_level = os.getenv('LOG_LEVEL', 'INFO').upper()
        
        # File size limit (MB)
        self.max_file_size_mb = int(os.getenv('MAX_PDF_FILE_SIZE_MB', '100'))
        
        # Decoded stream limits (MB). The file size limit does not bound these:
        # a few kilobytes of FlateDecode data can expand to gigabytes.
        self.max_decoded_stream_mb = int(os.getenv('MAX_DECODED_STREAM_MB', '4'))
        self.max_decoded_page_mb = int(os.getenv('MAX_DECODED_PAGE_MB', '16'))
        self.max_extracted_text_mb = int(os.getenv('MAX_EXTRACTED_TEXT_MB', '16'))
        
        self.logger.info(f"Configuration loaded - cache timeout: {self.cache_timeout} seconds")
    
    def get_cache_timeout_seconds(self) -> int:
        """Get cache timeout (seconds)"""
        return self.cache_timeout
    
    def get_max_file_size_bytes(self) -> int:
        """Get maximum file size (bytes)"""
        return self.max_file_size_mb * 1024 * 1024
    
    def get_max_decoded_stream_bytes(self) -> int:
        """Get maximum decoded size of a single stream (bytes)"""
        return self.max_decoded_stream_mb * 1024 * 1024
    
    def get_max_decoded_page_bytes(self) -> int:
        """Get maximum total decoded size of the streams one page's text extraction reads (bytes)"""
        return self.max_decoded_page_mb * 1024 * 1024
    
    def get_max_extracted_text_chars(self) -> int:
        """Get maximum number of text characters extracted per request"""
        return self.max_extracted_text_mb * 1024 * 1024
    
    def setup_logging(self):
        """Setup log configuration"""
        logging.basicConfig(
            level=getattr(logging, self.log_level),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )


# Global configuration instance
settings = Settings()
