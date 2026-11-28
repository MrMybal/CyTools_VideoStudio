"""Segmented output with a resumable manifest.

A 2-hour job is written as a series of video-only segment files plus a JSON
manifest. If the run dies, the next run replays the manifest, keeps every
completed segment, and restarts decoding at the exact frame after them.

Segments are produced by rotating the *encoder* every N frames while a single
decoder streams the whole source, so the happy path never seeks and cannot
drift. Seeking is only used when resuming.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, asdict, field
from pathlib import Path

LOGGER = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"
MANIFEST_VERSION = 1


@dataclass
class Segment:
    index: int
    start_frame: int
    frames: int = 0
    done: bool = False
    # Segments share the final container so concat can stream-copy them.
    container: str = "mp4"

    @property
    def filename(self) -> str:
        return f"seg_{self.index:05d}.{self.container}"

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.frames


@dataclass
class Manifest:
    work_dir: Path
    source: str
    source_size: int
    source_mtime: float
    fingerprint: str
    fps_num: int
    fps_den: int
    total_frames: int
    out_width: int
    out_height: int
    segment_frames: int
    segments: list[Segment] = field(default_factory=list)
    version: int = MANIFEST_VERSION
    decode_backend: str = ""
    # Empty on manifests from the BT.601 NVENC path; a resume must not change the look.
    encode_matrix: str = ""

    # ---- persistence -----------------------------------------------------

    @property
    def path(self) -> Path:
        return self.work_dir / MANIFEST_NAME

    def save(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload["work_dir"] = str(self.work_dir)
        payload["segments"] = [asdict(s) for s in self.segments]
        # Write-then-rename so a crash mid-write cannot corrupt the manifest.
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    @classmethod
    def load(cls, work_dir: Path) -> "Manifest | None":
        path = Path(work_dir) / MANIFEST_NAME
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            LOGGER.warning("unreadable manifest at %s (%s); starting over", path, exc)
            return None
        if payload.get("version") != MANIFEST_VERSION:
            LOGGER.warning("manifest version mismatch; starting over")
            return None
        payload["work_dir"] = Path(payload["work_dir"])
        payload["segments"] = [Segment(**s) for s in payload.get("segments", [])]
        return cls(**payload)

    # ---- resume logic ----------------------------------------------------

    def matches(self, *, source: Path, fingerprint: str) -> bool:
        """True when this manifest describes the same source and settings."""
        source = Path(source)
        if str(source) != self.source or fingerprint != self.fingerprint:
            return False
        try:
            stat = source.stat()
        except OSError:
            return False
        # mtime is compared loosely: filesystems and archives round it.
        return stat.st_size == self.source_size and abs(stat.st_mtime - self.source_mtime) < 2.0

    def completed(self) -> list[Segment]:
        """Longest run of finished segments starting at index 0.

        A gap means the segments after it cannot be trusted to line up, so the
        run stops at the first hole rather than silently splicing.
        """
        out: list[Segment] = []
        for expected_index, seg in enumerate(sorted(self.segments, key=lambda s: s.index)):
            if seg.index != expected_index or not seg.done:
                break
            if not (self.work_dir / seg.filename).is_file():
                LOGGER.warning("segment %s recorded done but missing on disk", seg.filename)
                break
            out.append(seg)
        return out

    def resume_frame(self) -> int:
        done = self.completed()
        return done[-1].end_frame if done else 0

    def prune_incomplete(self) -> None:
        """Drop unusable segment records and delete their files."""
        keep = self.completed()
        keep_indices = {s.index for s in keep}
        for seg in self.segments:
            if seg.index in keep_indices:
                continue
            stale = self.work_dir / seg.filename
            if stale.exists():
                LOGGER.info("discarding incomplete segment %s", stale.name)
                try:
                    os.unlink(stale)
                except OSError as exc:
                    LOGGER.warning("could not delete %s: %s", stale, exc)
        self.segments = keep

    def next_index(self) -> int:
        return len(self.segments)

    def record(self, segment: Segment) -> None:
        self.segments = [s for s in self.segments if s.index != segment.index]
        self.segments.append(segment)
        self.segments.sort(key=lambda s: s.index)
        self.save()

    def segment_paths(self) -> list[Path]:
        return [self.work_dir / s.filename for s in self.completed()]

    def cleanup(self) -> None:
        """Remove the whole working directory once the job is muxed."""
        for seg in self.segments:
            try:
                os.unlink(self.work_dir / seg.filename)
            except OSError:
                pass
        for leftover in (self.path, self.path.with_suffix(".json.tmp")):
            try:
                os.unlink(leftover)
            except OSError:
                pass
        try:
            self.work_dir.rmdir()
        except OSError:
            LOGGER.debug("work dir %s not empty; leaving it", self.work_dir)


def build_manifest(
    *,
    work_dir: Path,
    source: Path,
    fingerprint: str,
    fps_num: int,
    fps_den: int,
    total_frames: int,
    out_width: int,
    out_height: int,
    segment_frames: int,
) -> Manifest:
    stat = Path(source).stat()
    return Manifest(
        work_dir=Path(work_dir),
        source=str(source),
        source_size=stat.st_size,
        source_mtime=stat.st_mtime,
        fingerprint=fingerprint,
        fps_num=fps_num,
        fps_den=fps_den,
        total_frames=total_frames,
        out_width=out_width,
        out_height=out_height,
        segment_frames=segment_frames,
    )


def open_or_create(
    *, work_dir: Path, source: Path, fingerprint: str, resume: bool = True, **kwargs
) -> tuple[Manifest, int]:
    """Return a manifest and the frame index to start decoding at."""
    work_dir = Path(work_dir)
    existing = Manifest.load(work_dir) if resume else None

    if existing is not None and existing.matches(source=source, fingerprint=fingerprint):
        existing.prune_incomplete()
        start = existing.resume_frame()
        if start:
            LOGGER.info(
                "resuming %s at frame %d (%d segments kept)",
                Path(source).name, start, len(existing.segments),
            )
        existing.save()
        return existing, start

    if existing is not None:
        LOGGER.info("existing manifest does not match this source/settings; starting over")
        # Order matters: prune deletes partial segment files, cleanup deletes the
        # completed ones it still has records for. Clearing the list first would
        # leave every finished segment orphaned on disk.
        existing.prune_incomplete()
        existing.cleanup()
        existing.segments = []

    manifest = build_manifest(
        work_dir=work_dir, source=Path(source), fingerprint=fingerprint, **kwargs
    )
    manifest.save()
    return manifest, 0
