# ============================================================
# PIXELLAB ANPR: VERIFIED ONNX MODEL MANAGER
# SEARCH TAG: PX:ANPR:MODEL_MANAGER
# PURPOSE: Discover, integrity-verify (SHA-256), and optionally download verified ONNX weights.
# ============================================================
"""Local model path resolution, SHA-256 verification, and explicit download support."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import sys
import tempfile
import threading
import urllib.error
import urllib.request

from anpr.exceptions import ModelIntegrityError, ModelNotFoundError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and cryptographic digest for one verified ONNX model file."""

    key: str
    filename: str
    url: str
    sha256: str
    size_bytes: int
    license_name: str
    source: str
    purpose: str


VERIFIED_MODELS: dict[str, ModelSpec] = {
    "plate_detector": ModelSpec(
        key="plate_detector",
        filename="yolo-v9-t-384-license-plates-end2end.onnx",
        url=(
            "https://github.com/ankandrew/open-image-models/releases/download/assets/"
            "yolo-v9-t-384-license-plates-end2end.onnx"
        ),
        sha256="888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8",
        size_bytes=7771218,
        license_name="MIT (training data CC BY 4.0)",
        source="ankandrew/open-image-models",
        purpose="Dedicated YOLOv9-tiny license plate bounding-box detector",
    ),
    "text_detector": ModelSpec(
        key="text_detector",
        filename="ch_PP-OCRv5_det_mobile.onnx",
        url=(
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/"
            "onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx"
        ),
        sha256="4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
        size_bytes=4819576,
        license_name="Apache-2.0",
        source="RapidAI/RapidOCR v3.10.0",
        purpose="PP-OCRv5 mobile DBNet text-region detector inside plate crops",
    ),
    "arabic_ocr": ModelSpec(
        key="arabic_ocr",
        filename="arabic_PP-OCRv5_rec_mobile.onnx",
        url=(
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/"
            "onnx/PP-OCRv5/rec/arabic_PP-OCRv5_rec_mobile.onnx"
        ),
        sha256="c1192e632d0baa9146ae5b756a0e635e3dc63c1733737ebfd1629e87144e9295",
        size_bytes=8023828,
        license_name="Apache-2.0",
        source="RapidAI/RapidOCR v3.10.0",
        purpose="PP-OCRv5 mobile Arabic & digit CTC recognizer",
    ),
}


_HASH_CACHE: dict[tuple[str, int, int], str] = {}
_HASH_CACHE_LOCK = threading.Lock()


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of ``file_path`` (cached by stat)."""
    resolved = str(file_path.resolve())
    st = file_path.stat()
    cache_key = (resolved, st.st_mtime_ns, st.st_size)
    with _HASH_CACHE_LOCK:
        cached = _HASH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    hex_digest = digest.hexdigest()
    with _HASH_CACHE_LOCK:
        _HASH_CACHE[cache_key] = hex_digest
    return hex_digest


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP/FTP redirects during verified model downloads."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        if not str(newurl).lower().startswith("https://"):
            raise ModelIntegrityError(
                f"Blocked insecure non-HTTPS redirect during model download: {newurl}"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify_model_integrity(file_path: Path, expected_sha256: str) -> None:
    """Raise ``ModelIntegrityError`` if ``file_path`` does not match ``expected_sha256``."""
    actual = compute_sha256(file_path)
    if actual.lower() != expected_sha256.lower():
        raise ModelIntegrityError(
            f"Integrity check failed for {file_path.name}: "
            f"expected {expected_sha256}, got {actual}."
        )


def candidate_model_dirs() -> list[Path]:
    """Return ordered directories searched for local ANPR ONNX weights."""
    dirs: list[Path] = []
    env_dir = os.environ.get("PIXELLAB_ANPR_MODELS_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir))

    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        dirs.append(Path(local_app_data) / "PixelLab" / "models" / "anpr")

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        dirs.append(Path(meipass) / "assets" / "models" / "anpr")

    repo_root = Path(__file__).resolve().parent.parent
    dirs.append(repo_root / "assets" / "models" / "anpr")

    seen: set[Path] = set()
    unique: list[Path] = []
    for d in dirs:
        resolved = d.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(d)
    return unique


def default_writable_model_dir() -> Path:
    """Return the preferred writable directory for user-authorized model downloads."""
    env_dir = os.environ.get("PIXELLAB_ANPR_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)

    repo_models = Path(__file__).resolve().parent.parent / "assets" / "models" / "anpr"
    if not getattr(sys, "frozen", False) and repo_models.parent.exists():
        return repo_models

    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data) / "PixelLab" / "models" / "anpr"
    return Path.home() / ".pixellab" / "models" / "anpr"


class ModelManager:
    """Resolve, validate, and explicitly install verified ONNX models."""

    def __init__(self, search_dirs: list[Path] | None = None) -> None:
        self._search_dirs = list(search_dirs) if search_dirs is not None else candidate_model_dirs()

    @property
    def search_dirs(self) -> list[Path]:
        return list(self._search_dirs)

    def resolve_model_path(self, key: str, *, verify_hash: bool = True) -> Path:
        """Locate and verify a required model by registry ``key``."""
        if key not in VERIFIED_MODELS:
            raise KeyError(f"Unknown ANPR model key: {key!r}")
        spec = VERIFIED_MODELS[key]

        for directory in self._search_dirs:
            candidate = directory / spec.filename
            if candidate.is_file():
                if verify_hash:
                    verify_model_integrity(candidate, spec.sha256)
                return candidate

        searched = ", ".join(str(d) for d in self._search_dirs)
        raise ModelNotFoundError(
            f"Missing verified ONNX model '{spec.filename}' ({spec.purpose}). "
            f"Searched: [{searched}]. Use the explicit Download Models action or place "
            f"verified weights in {default_writable_model_dir()}."
        )

    def get_status(self, *, verify_hash: bool = False) -> dict[str, dict[str, object]]:
        """Return availability and metadata for every registered ONNX model."""
        status: dict[str, dict[str, object]] = {}
        for key, spec in VERIFIED_MODELS.items():
            resolved: Path | None = None
            integrity_ok = False
            error: str | None = None
            for directory in self._search_dirs:
                candidate = directory / spec.filename
                if candidate.is_file():
                    resolved = candidate
                    if verify_hash:
                        try:
                            verify_model_integrity(candidate, spec.sha256)
                            integrity_ok = True
                        except ModelIntegrityError as exc:
                            error = str(exc)
                            integrity_ok = False
                    else:
                        integrity_ok = candidate.stat().st_size == spec.size_bytes
                    break
            status[key] = {
                "filename": spec.filename,
                "present": resolved is not None,
                "path": str(resolved) if resolved is not None else None,
                "integrity_ok": integrity_ok,
                "size_bytes": spec.size_bytes,
                "license": spec.license_name,
                "source": spec.source,
                "error": error,
            }
        return status

    def all_models_available(self, *, verify_hash: bool = False) -> bool:
        """Return ``True`` when all required models exist locally (and match size/hash)."""
        st = self.get_status(verify_hash=verify_hash)
        return all(bool(item["present"] and item["integrity_ok"]) for item in st.values())

    def download_missing_models(
        self,
        *,
        consent: bool,
        target_dir: Path | None = None,
        progress_callback: Callable[[str, int, int], None] | None = None,
        timeout_sec: float = 60.0,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Path]:
        """Download any missing verified ONNX models ONLY when explicit user consent is given.

        Verifies SHA-256 on a temporary file before atomically replacing into ``target_dir``.
        """
        if not consent:
            raise PermissionError(
                "Model download refused: explicit user consent (consent=True) is required."
            )

        dest_dir = target_dir or default_writable_model_dir()
        dest_dir.mkdir(parents=True, exist_ok=True)
        if all(d.resolve() != dest_dir.resolve() for d in self._search_dirs):
            self._search_dirs.insert(0, dest_dir)
        resolved_paths: dict[str, Path] = {}
        opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler)

        for key, spec in VERIFIED_MODELS.items():
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Model download cancelled.")
            try:
                resolved_paths[key] = self.resolve_model_path(key, verify_hash=True)
                continue
            except (ModelNotFoundError, ModelIntegrityError):
                pass

            if not spec.url.lower().startswith("https://"):
                raise ModelIntegrityError(f"Refusing non-HTTPS model URL for {spec.filename}.")

            dest_file = dest_dir / spec.filename
            logger.info("Downloading verified model %s from %s", spec.filename, spec.source)
            req = urllib.request.Request(spec.url, headers={"User-Agent": "PixelLab-ANPR/1.0"})
            tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{spec.filename}.", dir=str(dest_dir))
            os.close(tmp_fd)
            tmp_path = Path(tmp_name)
            max_bytes = (
                max(spec.size_bytes * 2, spec.size_bytes + 1_048_576)
                if spec.size_bytes > 0
                else 128 * 1024 * 1024
            )
            try:
                with opener.open(req, timeout=timeout_sec) as resp:
                    total = int(resp.headers.get("Content-Length") or spec.size_bytes or 0)
                    downloaded = 0
                    with tmp_path.open("wb") as out:
                        while True:
                            if cancel_event is not None and cancel_event.is_set():
                                raise InterruptedError("Model download cancelled.")
                            chunk = resp.read(65536)
                            if not chunk:
                                break
                            downloaded += len(chunk)
                            if downloaded > max_bytes:
                                raise ModelIntegrityError(
                                    f"Download size for {spec.filename} exceeded maximum allowed limit "
                                    f"({max_bytes} bytes)."
                                )
                            out.write(chunk)
                            if progress_callback is not None:
                                progress_callback(spec.filename, downloaded, total)

                verify_model_integrity(tmp_path, spec.sha256)
                os.replace(str(tmp_path), str(dest_file))
                resolved_paths[key] = dest_file
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise

        return resolved_paths
