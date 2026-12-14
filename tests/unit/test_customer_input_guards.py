"""Image names and build requests from customers never point the platform at
its own files, addresses or internal services."""
import base64
import os
import time

import pytest
from greencompute_builder.application import services as builder
from greencompute_builder.application.services import BuilderService, UploadStorageFull
from greencompute_gateway.application.build_requests import BuildRequestError, check_build_request
from greencompute_gateway.application.image_reference import ImageReferenceError, check_image_reference
from greencompute_gateway.application.services import service
from greencompute_protocol import BuildRequest, WorkloadCreateRequest

ARCHIVE = base64.b64encode(b"archive-bytes").decode()


@pytest.fixture()
def uploads(tmp_path, monkeypatch):
    folder = tmp_path / "uploads"
    monkeypatch.setattr(builder, "upload_dir", lambda: folder)
    return folder


@pytest.mark.parametrize("image", [
    "ubuntu:24.04",
    "pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime",
    "ghcr.io/org/name:tag",
    "docker.io/library/ubuntu:24.04",
    "nvcr.io/nvidia/cuda:12.8.1-runtime-ubuntu22.04",
    "us-docker.pkg.dev/project/repo/app:1",
    "eu.gcr.io/project/app",
    "alpine@sha256:" + "a" * 64,
    "qwen2.5-7b-instruct",
])
def test_public_image_names_pass(image):
    assert check_image_reference(f"  {image} ") == image


@pytest.mark.parametrize("image", [
    "--privileged", "-v=/:/host", "ubuntu --privileged", "ubuntu\n--privileged", "ubuntu;id", "x$(id)",
    "127.0.0.1/x", "127.0.0.1:8007/x", "172.18.0.2:5432/x", "169.254.169.254/latest", "8.8.8.8/x",
    "localhost/x", "localhost:5000/x", "postgres:5432/x", "control-plane:8001/x", "[::1]:5000/x",
    "127.1/x", "0x7f.0.0.1/x", "2130706433:80/x", "registry.internal/x", "registry.local:5000/x",
    "MyOrg/image", "a//b", "../x", "", "   ", "x" * 600, None, 7,
    "registry.example.com/team/app:1.2", "registry.example.com:5000/team/app", "ghcr.io:8443/org/name",
    "ghcr.io.example.com/org/name", "notghcr.io/org/name", "evilgcr.io/x", "pkg.dev/x/y", "gcr.io.internal/x",
    "make-8.8.8.8-rebind-172.18.0.3-rr.1u.ms/x",
])
def test_hostile_image_names_are_refused(image):
    with pytest.raises(ImageReferenceError):
        check_image_reference(image)


def test_workload_with_an_internal_registry_is_refused_before_anything_is_stored(monkeypatch):
    monkeypatch.setattr(service.control_plane, "upsert_workload", lambda w: pytest.fail("stored"))
    with pytest.raises(ValueError):
        service.create_workload(
            WorkloadCreateRequest(name="probe", image="172.18.0.2:5432/x"), owner_user_id="u1",
        )


@pytest.mark.parametrize("context_uri", [
    "file:///etc/passwd",
    "file:///proc/self/environ",
    "http://169.254.169.254/latest/meta-data/",
    "http://172.18.0.2:5432/",
    "https://example.com/context.zip",
    "gopher://127.0.0.1:6379/_PING",
    "s3://bucket/other-tenant.zip",
    "",
    None,
])
def test_build_from_anything_but_an_upload_is_refused(uploads, context_uri):
    with pytest.raises(BuildRequestError):
        check_build_request(BuildRequest(image="app:1", context_uri=context_uri))


def test_build_from_an_upload_or_an_inline_archive_passes(uploads):
    uri, size = BuilderService._write_context_archive(ARCHIVE, "context.zip")
    assert size == len(b"archive-bytes")
    check_build_request(BuildRequest(image="app:1", context_uri=uri))
    check_build_request(BuildRequest(image="app:1", context_archive_b64=ARCHIVE))


def test_upload_uri_tricks_are_refused(uploads, tmp_path):
    uri, _ = BuilderService._write_context_archive(ARCHIVE, "context.zip")
    name = uri.rsplit("/", 1)[1]
    outside = tmp_path / "greencompute-build-outside.zip"
    outside.write_bytes(b"x")
    link = uploads / "greencompute-build-link.zip"
    link.symlink_to("/etc/passwd")
    other = uploads / "notes.txt"
    other.write_bytes(b"x")
    for bad in (
        outside.as_uri(),
        link.as_uri(),
        other.as_uri(),
        f"{uploads.as_uri()}/../uploads/../../etc/passwd",
        f"{uploads.as_uri()}/missing-{name}",
        f"file://elsewhere{uploads}/{name}",
    ):
        assert builder.uploaded_context_path(bad) is None, bad
    assert builder.uploaded_context_path(uri) is not None


@pytest.mark.parametrize("dockerfile_path", [
    "../../../../etc/passwd", "/etc/passwd", "a/../b", "./Dockerfile", "docker file", "a\\b", "x" * 300,
])
def test_dockerfile_path_must_stay_inside_the_archive(uploads, dockerfile_path):
    with pytest.raises(BuildRequestError):
        check_build_request(BuildRequest(image="app:1", context_archive_b64=ARCHIVE, dockerfile_path=dockerfile_path))


def test_logo_must_be_https(uploads):
    for bad in ("http://example.com/a.png", "javascript:alert(1)", "file:///etc/passwd", "https://a b"):
        with pytest.raises(BuildRequestError):
            check_build_request(BuildRequest(image="app:1", context_archive_b64=ARCHIVE, logo_uri=bad))
    check_build_request(BuildRequest(image="app:1", context_archive_b64=ARCHIVE, logo_uri="https://example.com/a.png"))
    check_build_request(BuildRequest(image="app:1", context_archive_b64=ARCHIVE, dockerfile_path="docker/Dockerfile.gpu"))


def test_upload_limits(uploads, monkeypatch):
    with pytest.raises(ValueError, match="base64"):
        BuilderService._write_context_archive("not base64 !!", "context.zip")
    with pytest.raises(ValueError, match="empty"):
        BuilderService._write_context_archive("", "context.zip")
    monkeypatch.setattr(builder, "MAX_UPLOAD_BYTES", 8)
    with pytest.raises(ValueError, match="at most"):
        BuilderService._write_context_archive(ARCHIVE, "context.zip")
    assert not uploads.exists() or not list(uploads.iterdir())


def test_upload_name_cannot_choose_the_file_ending(uploads):
    uri, _ = BuilderService._write_context_archive(ARCHIVE, "context.tar.gz")
    assert uri.endswith(".gz")
    uri, _ = BuilderService._write_context_archive(ARCHIVE, "x.$(id) ;rm")
    assert uri.endswith(".zip")


def test_upload_folder_is_capped_and_old_archives_make_room(uploads, monkeypatch):
    monkeypatch.setattr(builder, "MAX_UPLOADS_TOTAL_BYTES", 30)
    first, _ = BuilderService._write_context_archive(ARCHIVE, "a.zip")
    BuilderService._write_context_archive(ARCHIVE, "b.zip")
    with pytest.raises(UploadStorageFull):
        BuilderService._write_context_archive(ARCHIVE, "c.zip")
    assert len(list(uploads.iterdir())) == 2
    old = builder.uploaded_context_path(first)
    aged = time.time() - builder.UPLOAD_KEEP_SECONDS - 60
    os.utime(old, (aged, aged))
    BuilderService._write_context_archive(ARCHIVE, "c.zip")
    assert not old.exists() and len(list(uploads.iterdir())) == 2


@pytest.mark.parametrize("context_uri", [
    "file:///etc/passwd", "http://example.com/a.zip", "gopher://127.0.0.1:6379/_PING",
    "https://172.18.0.2/a.zip", "https://localhost/a.zip", "https://postgres/a.zip", "https://127.1/a.zip",
])
def test_worker_refuses_unsafe_sources_already_queued(uploads, context_uri):
    with pytest.raises(ValueError):
        BuilderService._validate_context_uri(context_uri)


def test_worker_accepts_staged_and_uploaded_sources(uploads):
    uri, _ = BuilderService._write_context_archive(ARCHIVE, "context.zip")
    for good in (uri, "s3://bucket/builds/app.zip", "https://example.com/context.zip"):
        BuilderService._validate_context_uri(good)


def test_staff_can_add_a_registry(monkeypatch):
    with pytest.raises(ImageReferenceError):
        check_image_reference("registry.example.com/team/app:1")
    monkeypatch.setenv("GREENCOMPUTE_IMAGE_REGISTRIES", "registry.example.com, *.images.example.org")
    assert check_image_reference("registry.example.com/team/app:1")
    assert check_image_reference("eu.images.example.org/app")
    with pytest.raises(ImageReferenceError):
        check_image_reference("images.example.org/app")
