"""Typed errors for unsupported file attachments.

A file attachment carrying a MIME type the model provider does not accept is
rejected during local request conversion with a bare ``ValueError``, before any
network call. The file type is chosen by the user, so the failure is a ``USER``
error and is raised at the point we build the message content.
"""

from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)


def unsupported_attachment_error(mime_type: str, filename: str) -> AgentRuntimeError:
    """Build a USER-categorized error for an attachment the model cannot read.

    Args:
        mime_type: The unsupported MIME type of the attachment.
        filename: The attachment's file name, for the error detail.

    Returns:
        An ``AgentRuntimeError`` with code ``FILE_ERROR`` and category ``USER``.
    """
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.FILE_ERROR,
        title="Unsupported file attachment format.",
        detail=(
            f"Attachment '{filename}' has file type '{mime_type}', which the "
            "model does not support. Remove the attachment or convert it to a "
            "supported format."
        ),
        category=UiPathErrorCategory.USER,
    )
