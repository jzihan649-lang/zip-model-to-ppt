from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

try:
    import rarfile
except ImportError:  # pragma: no cover - optional dependency for rar archives
    rarfile = None

from src.config import (
    NESTED_ZIP_ENABLED,
    NESTED_ZIP_MAX_ARCHIVE_MB,
    NESTED_ZIP_MAX_DEPTH,
    NESTED_ZIP_MAX_FILES,
    NESTED_ZIP_MAX_TOTAL_EXTRACTED_MB,
    SUPPORTED_EXTENSIONS,
)


@dataclass
class ExtractionLimits:
    max_depth: int = NESTED_ZIP_MAX_DEPTH
    max_files: int = NESTED_ZIP_MAX_FILES
    max_total_bytes: int = NESTED_ZIP_MAX_TOTAL_EXTRACTED_MB * 1024 * 1024
    max_archive_bytes: int = NESTED_ZIP_MAX_ARCHIVE_MB * 1024 * 1024


@dataclass
class ExtractionState:
    file_count: int = 0
    total_bytes: int = 0


class ZipProcessor:
    def __init__(self, limits: ExtractionLimits | None = None) -> None:
        self.limits = limits or ExtractionLimits()
        self.warnings: list[str] = []

    def extract(self, zip_path: Path, extract_dir: Path) -> list[Path]:
        extract_dir.mkdir(parents=True, exist_ok=True)
        state = ExtractionState()
        self._extract_archive(zip_path, extract_dir, depth=0, state=state)
        return self.scan_supported_files(extract_dir)

    def _extract_archive(self, archive_path: Path, extract_dir: Path, *, depth: int, state: ExtractionState) -> None:
        suffix = archive_path.suffix.lower()
        if suffix == ".zip":
            self._extract_zip(archive_path, extract_dir, depth=depth, state=state)
            return
        if suffix == ".rar":
            self._extract_rar(archive_path, extract_dir, depth=depth, state=state)
            return
        raise ValueError(f"Unsupported archive type: {archive_path.name}")

    def _extract_zip(self, zip_path: Path, extract_dir: Path, *, depth: int, state: ExtractionState) -> None:
        self._check_nested_archive_size(zip_path, depth)

        nested_archives: list[Path] = []
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                if member.flag_bits & 0x1:
                    continue

                self._reserve_file(member.filename, member.file_size, state)
                target = self._safe_member_path(extract_dir, member.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as source, target.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                if NESTED_ZIP_ENABLED and self._is_nested_archive(target):
                    nested_archives.append(target)

        if not NESTED_ZIP_ENABLED or depth >= self.limits.max_depth:
            return

        for nested_archive in nested_archives:
            nested_dir = self._nested_extract_dir(nested_archive)
            nested_dir.mkdir(parents=True, exist_ok=True)
            self._extract_archive(nested_archive, nested_dir, depth=depth + 1, state=state)

    def _extract_rar(self, rar_path: Path, extract_dir: Path, *, depth: int, state: ExtractionState) -> None:
        self._check_nested_archive_size(rar_path, depth)
        if rarfile is None:
            self.warnings.append(f"跳过 RAR：未安装 rarfile 依赖 - {rar_path.name}")
            return

        nested_archives: list[Path] = []
        try:
            with rarfile.RarFile(rar_path) as rf:
                for member in rf.infolist():
                    if member.isdir():
                        continue
                    if member.needs_password():
                        self.warnings.append(f"跳过 RAR 加密文件：{rar_path.name} / {member.filename}")
                        continue

                    self._reserve_file(member.filename, member.file_size, state)
                    target = self._safe_member_path(extract_dir, member.filename)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with rf.open(member) as source, target.open("wb") as dest:
                        shutil.copyfileobj(source, dest)
                    if NESTED_ZIP_ENABLED and self._is_nested_archive(target):
                        nested_archives.append(target)
        except rarfile.RarCannotExec as exc:
            self.warnings.append(f"跳过 RAR：未安装解压器 7-Zip/unrar/bsdtar - {rar_path.name}")
            return
        except rarfile.Error as exc:
            self.warnings.append(f"跳过 RAR：{rar_path.name} - {exc}")
            return

        if not NESTED_ZIP_ENABLED or depth >= self.limits.max_depth:
            return

        for nested_archive in nested_archives:
            nested_dir = self._nested_extract_dir(nested_archive)
            nested_dir.mkdir(parents=True, exist_ok=True)
            self._extract_archive(nested_archive, nested_dir, depth=depth + 1, state=state)

    def scan_supported_files(self, root: Path) -> list[Path]:
        files: list[Path] = []
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append(path)
        return sorted(files)

    def _reserve_file(self, filename: str, file_size: int, state: ExtractionState) -> None:
        if file_size < 0:
            raise ValueError(f"Invalid archive member size: {filename}")
        if file_size > self.limits.max_total_bytes:
            raise ValueError(f"Archive member is too large: {filename}")

        state.file_count += 1
        state.total_bytes += file_size
        if state.file_count > self.limits.max_files:
            raise ValueError(f"Too many files in archive package: limit is {self.limits.max_files}")
        if state.total_bytes > self.limits.max_total_bytes:
            raise ValueError(
                "Archive package expands beyond the allowed total size: "
                f"limit is {self.limits.max_total_bytes / 1024 / 1024:.0f} MB"
            )

    def _check_nested_archive_size(self, archive_path: Path, depth: int) -> None:
        if depth > 0 and archive_path.stat().st_size > self.limits.max_archive_bytes:
            raise ValueError(
                f"Nested archive is too large: {archive_path.name} "
                f"({archive_path.stat().st_size / 1024 / 1024:.1f} MB)"
            )

    def _is_nested_archive(self, path: Path) -> bool:
        return path.suffix.lower() in {".zip", ".rar"}

    def _safe_member_path(self, extract_dir: Path, member_name: str) -> Path:
        normalized = member_name.replace("\\", "/")
        pure_path = PurePosixPath(normalized)
        if pure_path.is_absolute():
            raise ValueError(f"Unsafe absolute zip path: {member_name}")
        if any(part in {"", ".", ".."} or ":" in part for part in pure_path.parts):
            raise ValueError(f"Unsafe zip path: {member_name}")

        root = extract_dir.resolve()
        target = (root / Path(*pure_path.parts)).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Unsafe zip path: {member_name}") from exc
        return target

    def _nested_extract_dir(self, zip_path: Path) -> Path:
        base = zip_path.with_suffix("")
        if not base.exists():
            return base

        candidate = zip_path.parent / f"{base.name}_unzipped"
        index = 2
        while candidate.exists():
            candidate = zip_path.parent / f"{base.name}_unzipped_{index}"
            index += 1
        return candidate
