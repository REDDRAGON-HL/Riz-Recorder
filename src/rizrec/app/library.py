"""Chart discovery, metadata and local asset matching for the app."""

from __future__ import annotations

import json
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass, field
from typing import NamedTuple

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
CHART_PREFIX = "chart_"
COVER_SUFFIXES = ("cover", "art", "illustration", "jacket", "曲绘", "插画")
_CHART_EXTS = ("", ".json")
_DIFFICULTY_SUFFIX = re.compile(r"_(EZ|HD|IN|AT|SP|MR|CN)$", re.I)
_COVER_SUFFIX = re.compile(r"(?:[\s_.-]+(?:" + "|".join(COVER_SUFFIXES) + r")|曲绘|插画)$", re.I)


class SiblingAssets(NamedTuple):
    chart_path: str = ""
    audio_path: str = ""
    cover_path: str = ""


@dataclass
class ChartEntry:
    chart_path: str
    audio_path: str = ""
    song: str = ""
    artist: str = ""
    illustrator: str = ""
    designer: str = ""
    cover_path: str = ""
    source: str = ""
    settings: dict = field(default_factory=dict)
    _temp_dir: str | None = field(default=None, repr=False)

    @property
    def label(self) -> str:
        name = self.song or os.path.basename(os.path.dirname(self.chart_path)) or "Chart"
        diff = difficulty_of(self.chart_path)
        return f"{name}  [{diff}]" if diff else name


def _norm(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalnum())


def _stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def _chart_stem(path: str) -> str:
    return _DIFFICULTY_SUFFIX.sub("", _stem(path))


def difficulty_of(path: str) -> str:
    name = os.path.basename(path)
    m = re.search(r"(EZ|HD|IN|AT|SP|MR|CN)$", os.path.splitext(name)[0], re.I)
    if m:
        return m.group(1).upper()
    return ""


def is_chart_file(path: str) -> bool:
    if os.path.splitext(path)[1].lower() not in _CHART_EXTS:
        return False
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except (OSError, ValueError, RecursionError):
        return False
    if not isinstance(data, dict) or "m_GameObject" in data:
        return False
    return "bPM" in data and "lines" in data


def find_charts(root: str) -> list[str]:
    if os.path.isfile(root):
        return [root] if is_chart_file(root) else []
    found = []
    for base, _dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(base, name)
            if is_chart_file(path):
                found.append(path)
    found.sort()
    return found


def _metadata_for(chart_path: str) -> tuple[str, str]:
    """Read sibling *song.artist.index.json* (Unity MonoBehaviour) if present."""
    chart_path = os.path.abspath(chart_path)
    folder = os.path.dirname(chart_path)
    for name in os.listdir(folder):
        if not name.lower().endswith(".json"):
            continue
        path = os.path.join(folder, name)
        try:
            if path == chart_path or os.path.getsize(path) > 8192:
                continue
            with open(path, "r", encoding="utf-8-sig") as fh:
                data = json.load(fh)
        except Exception:
            continue
        if not isinstance(data, dict) or "m_Name" not in data:
            continue
        parts = str(data["m_Name"]).split(".")
        artist = parts[-2] if len(parts) >= 3 else ""
        return artist, os.path.basename(folder)
    return "", os.path.basename(folder)


def _song_keys(path: str) -> set[str]:
    ext = os.path.splitext(path)[1].lower()
    stem = _stem(path)
    if ext in _CHART_EXTS:
        chart_stem = _chart_stem(path)
        # The extracted collection uses <song>/Chart_IN (and other difficulties).
        if chart_stem.casefold() == CHART_PREFIX.rstrip("_") and chart_stem != stem:
            chart_stem = os.path.basename(os.path.dirname(os.path.abspath(path)))
        return {_norm(chart_stem)} - {""}

    keys = {_norm(stem)}
    pack_stem = stem if ext in AUDIO_EXTS else ""
    if ext in IMAGE_EXTS:
        keys.add(_norm(_COVER_SUFFIX.sub("", stem)))
        if stem.casefold().startswith("illustration."):
            pack_stem = stem.split(".", 1)[1]
    # Unity exports <song>.<artist>.<index> and Illustration.<song>.<artist>.<index>.
    parts = pack_stem.rsplit(".", 2)
    if len(parts) == 3 and parts[1] and parts[2].isdecimal():
        keys.add(_norm(parts[0]))
    return keys - {""}


def _files_in(folder: str) -> list[str] | None:
    try:
        with os.scandir(folder) as entries:
            return [entry.path for entry in entries if entry.is_file(follow_symlinks=False)]
    except OSError:
        return None


def _matching_files(files: list[str], keys: set[str], extensions: tuple[str, ...]) -> list[str]:
    return [
        path for path in files
        if os.path.splitext(path)[1].lower() in extensions
        and keys.intersection(_song_keys(path))
        and (extensions != _CHART_EXTS or is_chart_file(path))
    ]


def _unique(paths: list[str]) -> str:
    return paths[0] if len(paths) == 1 else ""


def match_sibling_assets(path: str | os.PathLike[str]) -> SiblingAssets:
    """Return absolute (chart_path, audio_path, cover_path) from one folder.

    Keep the selected asset; fill the other fields only for unique normalized
    song-name matches. Missing and ambiguous fields are empty strings.
    Unsupported or invalid selections return three empty strings.
    """
    path = os.path.abspath(path)
    ext = os.path.splitext(path)[1].lower()
    if ext not in _CHART_EXTS + AUDIO_EXTS + IMAGE_EXTS or not os.path.isfile(path):
        return SiblingAssets()
    if ext in _CHART_EXTS and not is_chart_file(path):
        return SiblingAssets()

    keys = _song_keys(path)
    siblings = _files_in(os.path.dirname(path)) or []
    return SiblingAssets(*(
        path if ext in extensions else _unique(_matching_files(siblings, keys, extensions))
        for extensions in (_CHART_EXTS, AUDIO_EXTS, IMAGE_EXTS)
    ))


def match_audio(chart_path: str, audio_dir: str) -> str:
    """Find unique audio locally, then in the configured local audio directory."""
    chart_path = os.path.abspath(chart_path)
    folder = os.path.dirname(chart_path)
    keys = _song_keys(chart_path)
    siblings = _files_in(folder)
    if siblings is None:
        return ""
    matches = _matching_files(siblings, keys, AUDIO_EXTS)
    if matches:
        return _unique(matches)
    if audio_dir and os.path.normcase(os.path.abspath(audio_dir)) != os.path.normcase(folder):
        return _unique(_matching_files(_files_in(audio_dir) or [], keys, AUDIO_EXTS))
    return ""


def match_cover(chart_path: str) -> str:
    """Find a unique same-song cover art file next to the chart."""
    siblings = _files_in(os.path.dirname(os.path.abspath(chart_path))) or []
    return _unique(_matching_files(siblings, _song_keys(chart_path), IMAGE_EXTS))


def make_entry(chart_path: str, audio_dir: str, temp_dir: str | None = None) -> ChartEntry:
    artist, folder_song = _metadata_for(chart_path)
    song = folder_song
    if song.lower() in ("assets", "test", ""):
        song = _chart_stem(chart_path)
    return ChartEntry(
        chart_path=chart_path,
        audio_path=match_audio(chart_path, audio_dir),
        song=song,
        artist=artist,
        illustrator="",
        cover_path=match_cover(chart_path),
        source=os.path.basename(chart_path),
        _temp_dir=temp_dir,
    )


def import_paths(paths: list[str], audio_dir: str) -> list[ChartEntry]:
    entries: list[ChartEntry] = []
    for path in paths:
        low = path.lower()
        if low.endswith((".zip", ".7z", ".rar")):
            entries.extend(_import_archive(path, audio_dir))
        elif os.path.isdir(path):
            for chart in find_charts(path):
                entries.append(make_entry(chart, audio_dir))
        elif os.path.isfile(path):
            if is_chart_file(path):
                entries.append(make_entry(path, audio_dir))
        else:
            for chart in find_charts(path):
                entries.append(make_entry(chart, audio_dir))
    # De-duplicate by resolved path
    seen = set()
    unique = []
    for e in entries:
        key = os.path.abspath(e.chart_path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(e)
    return unique


def _import_archive(path: str, audio_dir: str) -> list[ChartEntry]:
    if not zipfile.is_zipfile(path):
        return []
    temp = tempfile.mkdtemp(prefix="rizrec-chart-")
    try:
        with zipfile.ZipFile(path) as zf:
            base = os.path.realpath(temp)
            for member in zf.infolist():
                target = os.path.realpath(os.path.join(base, member.filename))
                if target != base and not target.startswith(base + os.sep):
                    continue  # refuse zip-slip entries
                zf.extract(member, temp)
    except Exception:
        return []
    return [make_entry(chart, audio_dir, temp) for chart in find_charts(temp)]
