"""Types and constants for multimodal LLM input handling."""

from dataclasses import dataclass

MAX_FILE_SIZE_BYTES: int = 30 * 1024 * 1024  # 30MB

IMAGE_MIME_TYPES: set[str] = {
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
}

TIFF_MIME_TYPES: set[str] = {
    "image/tiff",
    "image/x-tiff",
}

# Non-image document/video MIME types the Bedrock Converse API accepts.
# Mirrors langchain_aws MIME_TO_FORMAT (bedrock_converse.py); anything outside
# this set is rejected locally during message conversion with a bare ValueError.
SUPPORTED_DOCUMENT_MIME_TYPES: set[str] = {
    "application/pdf",
    "text/csv",
    "application/msword",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.ms-excel",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "text/html",
    "text/plain",
    "text/markdown",
    "video/x-matroska",
    "video/quicktime",
    "video/mp4",
    "video/webm",
    "video/x-flv",
    "video/mpeg",
    "video/x-ms-wmv",
    "video/3gpp",
}


@dataclass
class FileInfo:
    """File information for LLM file attachments."""

    url: str
    name: str
    mime_type: str
    masked_attachment_url: str | None = None
    attachment_id: str | None = None
    masked_attachment_id: str | None = None
