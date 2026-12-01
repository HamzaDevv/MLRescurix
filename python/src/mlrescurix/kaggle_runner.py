"""Production async Kaggle Cloud GPU/TPU runner & manifest helper for MLRescurix v4."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlsplit

from .rust_bridge import RustHarnessBridge

ALLOWED_OUTPUT_HOSTS = ("kaggleusercontent.com", "storage.googleapis.com")


def validate_output_url(url: str) -> None:
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    allowed = any(host == h or host.endswith(f".{h}") for h in ALLOWED_OUTPUT_HOSTS)
    if (
        parsed.scheme != "https"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
        or not allowed
    ):
        raise ValueError(f"Remote Kaggle output host not permitted: {host}")


def write_output_manifest(output_dir: Path | str, files: Optional[Sequence[str]] = None) -> Path:
    """Generate SHA-256 `manifest.json` inside a Kaggle kernel's working/output directory."""
    out = Path(output_dir)
    entries: Dict[str, str] = {}
    candidates = (
        [out / f for f in files]
        if files is not None
        else sorted(
            p for p in out.iterdir() if p.is_file() and not p.is_symlink() and p.name != "manifest.json"
        )
    )
    for path in candidates:
        if not path.is_file() or path.is_symlink():
            continue
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        entries[path.name] = h.hexdigest()

    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps({"files": entries}, indent=2), encoding="utf-8")
    return manifest_path


def resolve_kaggle_input_dir(
    dataset_slug: str,
    input_root: Path | str = "/kaggle/input",
    marker_file: Optional[str] = None,
) -> Path:
    """Resolve mounted Kaggle dataset path across legacy and 2026 `/kaggle/input/datasets/<owner>/<slug>` layouts."""
    root = Path(input_root)
    parts = [p for p in dataset_slug.strip("/").split("/") if p]
    short_slug = parts[-1] if parts else dataset_slug
    candidates: List[Path] = [root / short_slug]
    if len(parts) == 2:
        owner, slug = parts
        candidates.extend([root / "datasets" / owner / slug, root / owner / slug])
    for cand in candidates:
        if cand.is_dir() and (marker_file is None or (cand / marker_file).exists()):
            return cand
    if root.is_dir():
        for match in sorted(root.rglob(short_slug)):
            if match.is_dir() and (marker_file is None or (match / marker_file).exists()):
                return match
        if marker_file:
            for mf in sorted(root.rglob(marker_file)):
                if mf.is_file():
                    return mf.parent
    raise FileNotFoundError(
        f"Could not locate mounted Kaggle dataset '{dataset_slug}' under {root}"
    )


class AsyncKaggleRunner:
    """High-level non-blocking Kaggle Cloud GPU/TPU dispatcher backed by Rust `kaggle_pool`."""

    def __init__(self, bridge: RustHarnessBridge):
        self.bridge = bridge

    def discover(
        self,
        config_dir: Optional[Path | str] = None,
        enable_secondary: bool = False,
    ) -> List[Dict[str, Any]]:
        return self.bridge.kaggle_discover(
            config_dir=config_dir,
            enable_secondary=enable_secondary,
        )

    def sync_dev_dataset(
        self,
        dev_dir: Path | str,
        account_username: Optional[str] = None,
        allow_secondary: bool = False,
        mock_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        return self.bridge.kaggle_sync_dataset(
            source_dir=dev_dir,
            account_username=account_username,
            allow_secondary=allow_secondary,
            mock_path=mock_path,
        )

    def submit_async(
        self,
        script_path: Path | str,
        accelerator: str = "gpu",
        dataset_sources: Optional[Sequence[str]] = None,
        extra_files: Optional[Sequence[Path | str]] = None,
        enable_internet: bool = True,
        allow_secondary: bool = False,
        job_id: Optional[str] = None,
        mock_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        return self.bridge.kaggle_submit(
            script_path=script_path,
            accelerator=accelerator,
            dataset_sources=dataset_sources,
            extra_files=extra_files,
            enable_internet=enable_internet,
            allow_secondary=allow_secondary,
            job_id=job_id,
            mock_path=mock_path,
        )

    def status(
        self,
        job_id: str,
        mock_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        return self.bridge.kaggle_status(job_id=job_id, mock_path=mock_path)

    def collect(
        self,
        job_id: str,
        dest_dir: Path | str,
        lease_token: Optional[str] = None,
        mock_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        return self.bridge.kaggle_collect(
            job_id=job_id,
            dest_dir=dest_dir,
            lease_token=lease_token,
            mock_path=mock_path,
        )

    def cancel(self, job_id: str) -> Dict[str, Any]:
        return self.bridge.kaggle_cancel(job_id=job_id)

    def wait_and_collect(
        self,
        job_id: str,
        dest_dir: Path | str,
        lease_token: Optional[str] = None,
        poll_interval_seconds: float = 10.0,
        timeout_seconds: float = 1800.0,
        mock_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        deadline = time.monotonic() + timeout_seconds
        while True:
            st = self.status(job_id=job_id, mock_path=mock_path)
            state = st["state"]
            if state == "complete":
                return self.collect(
                    job_id=job_id,
                    dest_dir=dest_dir,
                    lease_token=lease_token,
                    mock_path=mock_path,
                )
            if state in ("failed", "cancelled", "cancel_requested"):
                raise RuntimeError(f"Kaggle job '{job_id}' ended in terminal state '{state}': {st.get('error')}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for Kaggle job '{job_id}' (last state={state})")
            time.sleep(max(0.05, poll_interval_seconds))
