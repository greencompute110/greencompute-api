"""Which container image names a customer may give a workload.

The name goes to a machine's container runtime as it was typed, and the
runtime resolves and connects to whatever registry the name points at. A
check of the name's addresses here could not bind the runtime's own lookup,
so the registry is not the customer's to choose: a name is a plain reference
to Docker Hub or to one of the public registries listed below
(GREENCOMPUTE_IMAGE_REGISTRIES adds more).
"""
from __future__ import annotations

import ipaddress
import os
import re

MAX_CHARS = 512
_SHAPE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/:@]*$")
_INTERNAL_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home", ".corp")
HINT = "use a public image such as ubuntu:24.04 or ghcr.io/org/name:tag"
# Exact hosts, or "*.suffix" for every host under a registry's own domain.
PUBLIC_REGISTRIES = (
    "docker.io", "index.docker.io", "registry-1.docker.io", "registry.hub.docker.com",
    "ghcr.io", "quay.io", "nvcr.io", "lscr.io", "cgr.dev",
    "gcr.io", "*.gcr.io", "*.pkg.dev", "registry.k8s.io",
    "public.ecr.aws", "mcr.microsoft.com", "registry.gitlab.com",
)
REGISTRY_NAMES = "Docker Hub, ghcr.io, quay.io, nvcr.io, gcr.io, public.ecr.aws, mcr.microsoft.com, registry.gitlab.com"


class ImageReferenceError(ValueError):
    """The image name can't be used; the message says why."""


def registry_host(image: str) -> str | None:
    """The registry host the name spells out, or None when it has none (a
    Docker Hub name such as ubuntu:24.04 or org/name)."""
    first, slash, _rest = image.partition("/")
    if not slash:
        return None
    if "." in first or ":" in first or first.lower() == "localhost" or first != first.lower():
        return first
    return None


def _public_host(host: str) -> bool:
    name = host.rsplit(":", 1)[0] if ":" in host else host
    name = name.lower().rstrip(".")
    if not name or name == "localhost" or name.endswith(_INTERNAL_SUFFIXES):
        return False
    try:
        ipaddress.ip_address(name)
        return False
    except ValueError:
        pass
    labels = name.split(".")
    if len(labels) < 2 or not all(labels):
        return False
    # A last label that is a number is an address in another spelling
    # (127.1, 0x7f.0.0.1), never a real domain.
    last = labels[-1]
    return not (last.isdigit() or last.startswith("0x"))


def allowed_registries() -> tuple[str, ...]:
    extra = os.environ.get("GREENCOMPUTE_IMAGE_REGISTRIES", "")
    return PUBLIC_REGISTRIES + tuple(part.strip().lower() for part in extra.split(",") if part.strip())


def _listed(host: str) -> bool:
    host = host.lower().rstrip(".")
    for entry in allowed_registries():
        if entry.startswith("*."):
            if host.endswith(entry[1:]) and len(host) > len(entry) - 1:
                return True
        elif host == entry:
            return True
    return False


def check_image_reference(image: object) -> str:
    """The name, trimmed, when it is usable; ImageReferenceError otherwise."""
    if not isinstance(image, str) or not image.strip():
        raise ImageReferenceError(f"image is required; {HINT}")
    image = image.strip()
    if len(image) > MAX_CHARS:
        raise ImageReferenceError(f"image must be at most {MAX_CHARS} characters")
    if not _SHAPE.match(image) or "//" in image or ".." in image:
        raise ImageReferenceError(f"image is not a valid image name; {HINT}")
    host = registry_host(image)
    if host is not None and not (_public_host(host) and _listed(host)):
        raise ImageReferenceError(
            f"image must come from a supported public registry ({REGISTRY_NAMES}); "
            "write to support@green-compute.com to have another one added"
        )
    return image
