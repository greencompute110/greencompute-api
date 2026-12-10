"""What a customer may put in an image build request.

A build's files come from an archive the customer uploaded: either inline, or
by the context_uri that POST /platform/images/contexts returned. No other
location is accepted, so a request can never point the builder at a file or
an address of ours.
"""
from __future__ import annotations

import re

from greencompute_builder.application.services import uploaded_context_path
from greencompute_protocol import BuildRequest

_DOCKERFILE_PATH = re.compile(r"^[A-Za-z0-9._\-]+(/[A-Za-z0-9._\-]+)*$")
MAX_DOCKERFILE_PATH_CHARS = 255
MAX_LOGO_URI_CHARS = 1024


class BuildRequestError(ValueError):
    """The build request can't be accepted; the message says why."""


def check_build_request(request: BuildRequest) -> None:
    path = request.dockerfile_path
    if (len(path) > MAX_DOCKERFILE_PATH_CHARS or not _DOCKERFILE_PATH.match(path)
            or any(part in (".", "..") for part in path.split("/"))):
        raise BuildRequestError("dockerfile_path must be a path inside the build archive, e.g. Dockerfile")
    logo = request.logo_uri
    if logo is not None and (
        not logo.startswith("https://") or len(logo) > MAX_LOGO_URI_CHARS
        or any(ord(c) <= 0x20 or ord(c) == 0x7F for c in logo)
    ):
        raise BuildRequestError("logo_uri must be an https:// address")
    if request.context_archive_b64:
        return
    if not request.context_uri:
        raise BuildRequestError(
            "send the build files as context_archive_b64, or upload them with "
            "POST /platform/images/contexts and pass the context_uri it returns"
        )
    if uploaded_context_path(request.context_uri) is None:
        raise BuildRequestError(
            "context_uri must be one returned by POST /platform/images/contexts"
        )
