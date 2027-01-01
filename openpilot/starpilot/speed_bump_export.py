"""Build the parked portal's combined speed-bump download."""
from pathlib import Path
import re
import zipfile


def route_prefix(route):
  return f"speed_bump_{route}_" if route and re.fullmatch(r"[a-zA-Z0-9-]+", route) else None


def export_events(root: Path, route, previous=None):
  folder = root / "speed_bump_events"
  archive = folder / "speed_bump_events.zip"
  prefix = route_prefix(route)
  files = sorted(folder.glob(f"{prefix}*.json")) if prefix else []
  snapshot = []
  for path in files:
    stat = path.stat()
    snapshot.append((path.name, stat.st_size, stat.st_mtime_ns))
  if not files:
    archive.unlink(missing_ok=True)
    return snapshot
  if snapshot == previous and archive.is_file():
    return snapshot

  partial = archive.with_suffix(".partial")
  try:
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
      for path in files:
        bundle.write(path, arcname=path.name)
    partial.replace(archive)
  finally:
    partial.unlink(missing_ok=True)
  return snapshot
