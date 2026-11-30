"""Playable recordings from one finalized run's videos or recorded camera frames."""
from __future__ import annotations

import fcntl
import hashlib
import os
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile

from evoab.apps.web.reader import RunReader
from evoab.apps.workbench import direct_trace, trace
from evoab.records.artifacts.trajectory import read_run_records

Frames = list[tuple[float, Path]]


def sources(root: Path, *, runs_root: Path) -> dict[str, Path | Frames]:
    root = root.resolve()
    result = read_run_records(root).result
    if result is None:
        return {}
    videos = {}
    for directory in (root, root / "videos"):
        for path in sorted(directory.glob("*")):
            if path.suffix.lower() in {".mp4", ".webm"} and path.resolve().is_relative_to(root) and path.is_file():
                videos[str(path.relative_to(root))] = path
    if videos:
        return videos

    tracks: dict[str, Frames] = defaultdict(list)

    def add(at: float | None, images: dict) -> None:
        if at is None:
            return
        for camera, name in images.items():
            path = (root / name).resolve()
            if path.is_relative_to(root) and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and path.is_file():
                tracks[camera].append((at, path))

    hz = ((result.get("episode_identity") or {}).get("environment") or {}).get("control_frequency_hz")
    for event in trace._jsonl(root / "trajectory.jsonl"):
        if event.get("type") == "observation_sampled":
            add(event["native_step"] / hz if hz else event["captured_at"], event["image_paths"])
    if not tracks and direct_trace.is_direct(root):
        policy = trace._read_json(root / "direct" / "policy.json") or {}
        rate = policy.get("control_hz")
        for frame in trace._jsonl(root / "direct" / "frames.jsonl"):
            add(frame["step"] / rate if rate else frame.get("captured_at"),
                {k: direct_trace._relative(root, v) for k, v in frame["images"].items()})
    if not tracks:
        for frame in trace._frames(root):
            at = frame["steps"] / hz if hz and frame["steps"] is not None else frame["t"]
            add(at, frame["cameras"])
    if not any(len(frames) >= 2 for frames in tracks.values()):
        # Older runs may only have snapshots or tool-published camera images.
        reader = RunReader(root, archive_scopes=[runs_root])
        tracks.clear()
        for item in reader.refresh()["frames"]:
            camera, at, name = item["camera"], item.get("timestamp"), item["path"]
            archived = reader.archive.path(name)
            if archived is not None and at is not None:
                tracks[camera].append((at, archived))
            else:
                add(at, {camera: name})
    return {camera: sorted(frames, key=lambda f: f[0]) for camera, frames in tracks.items() if len(frames) >= 2}


def video_file(source: Path | Frames, cache: Path) -> Path:
    if isinstance(source, Path):
        return source
    import av
    from PIL import Image

    # A changed source timeline gets a new movie. Concurrent readers only see complete files.
    digest = hashlib.sha256()
    for at, path in source:
        digest.update(f"{at}:{path}:{path.stat().st_mtime_ns}\n".encode())
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / (digest.hexdigest() + ".mp4")
    if output.is_file():
        return output
    # Concurrent browser requests share one encoder and reuse the completed file.
    with (cache / ".encoder.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.is_file():
            return output
        with NamedTemporaryFile(dir=cache, suffix=".mp4", delete=False) as temporary:
            temp = Path(temporary.name)
        try:
            with av.open(str(temp), "w", options={"movflags": "+faststart"}) as movie:
                stream = movie.add_stream("libx264", rate=25)
                stream.pix_fmt = "yuv420p"
                stream.codec_context.time_base = Fraction(1, 1000)
                last_pts = -1
                for index, (at, path) in enumerate(source):
                    with Image.open(path) as image:
                        if index == 0:
                            stream.width = max(2, image.width // 2 * 2)
                            stream.height = max(2, image.height // 2 * 2)
                        frame = av.VideoFrame.from_image(image.convert("RGB"))
                    frame.pts = max(last_pts + 1, round((at - source[0][0]) * 1000))
                    frame.time_base = Fraction(1, 1000)
                    last_pts = frame.pts
                    movie.mux(stream.encode(frame))
                movie.mux(stream.encode())
            os.replace(temp, output)
        finally:
            temp.unlink(missing_ok=True)
    return output
