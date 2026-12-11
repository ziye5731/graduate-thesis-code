"""Extract a small XCAT sample using the release server's HTTP byte ranges."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import struct
import subprocess
import tempfile
import zipfile

_CHUNK_SIZE = 1024 * 512
_ZIP_HEADER = struct.Struct("<4s5H3L2H")


def fetch_range(url, start, stop, size):
    expected = stop - start + 1
    valid_range = f"bytes {start}-{stop}/{size}"
    error = ""
    for _ in range(3):
        result = subprocess.run(
            ["curl", "--silent", "--show-error", "--location", "--fail",
             "--connect-timeout", "15", "--max-time", "35", "--max-filesize", str(expected),
             "--range", f"{start}-{stop}", "--write-out", "\n%{http_code} %header{content-range}", url],
            capture_output=True)
        content, _, trailer = result.stdout.rpartition(b"\n")
        status, _, returned_range = trailer.partition(b" ")
        if (result.returncode == 0 and status == b"206" and returned_range.decode().strip() == valid_range
                and len(content) == expected):
            return content
        error = result.stderr.decode(errors="replace").strip() or (
            f"received {len(content)} bytes with status {status!r} and range {returned_range!r}")
    raise ValueError(f"The XCAT server did not return {valid_range}: {error}")

def sample_from_release(url, size, destination, count):
    """Read the ZIP central directory and obtain only the first requested NIfTIs."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cache = destination.parent / ".xcat-ranges"
    cache.mkdir(exist_ok=True)

    def get_span(start, stop):
        path = cache / f"{size}-{start}-{stop}"
        if path.is_file() and path.stat().st_size == stop - start + 1:
            return path.read_bytes()
        content = fetch_range(url, start, stop, size)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as handle:
            handle.write(content)
            temporary = Path(handle.name)
        temporary.replace(path)
        return content

    tail_offset = size - 131072
    tail = get_span(tail_offset, size - 1)
    # The sparse copy only holds the central directory and the selected entries.
    with tempfile.TemporaryFile(dir=destination.parent) as sparse:
        sparse.seek(tail_offset)
        sparse.write(tail)
        sparse.flush()
        with zipfile.ZipFile(sparse) as archive:
            volumes = sorted((member for member in archive.infolist()
                              if member.filename.startswith("volumes/volume_")),
                             key=lambda member: int(Path(member.filename).name.split(".")[0].split("_")[-1]))
        if len(volumes) < count:
            raise ValueError(f"Expected at least {count} XCAT volume members")
        selected = volumes[:count]
        with ThreadPoolExecutor(max_workers=16) as pool:
            def request_extent(span):
                start, stop = span
                return start, get_span(start, stop)

            header_spans = [(info.header_offset, info.header_offset + _ZIP_HEADER.size - 1)
                            for info in selected]
            spans = []
            for info, (start, header) in zip(selected, pool.map(request_extent, header_spans)):
                signature, *fields = _ZIP_HEADER.unpack(header)
                if signature != b"PK\x03\x04":
                    raise ValueError("Invalid XCAT ZIP local header")
                filename_size, extra_size = fields[-2:]
                sparse.seek(start)
                sparse.write(header)
                first = start + len(header)
                end = first + filename_size + extra_size + info.compress_size
                spans.extend((position, min(position + _CHUNK_SIZE, end) - 1)
                             for position in range(first, end, _CHUNK_SIZE))
            pending = [pool.submit(request_extent, span) for span in spans]
            for index, future in enumerate(as_completed(pending), start=1):
                start, chunk = future.result()
                sparse.seek(start)
                sparse.write(chunk)
                if index % 100 == 0:
                    print(f"Received {index}/{len(spans)} XCAT sample ranges", flush=True)
        sparse.flush()
        temporary = destination.with_suffix(".part")
        with zipfile.ZipFile(sparse) as source, zipfile.ZipFile(temporary, "w") as sample:
            for info in selected:
                # The standard ZIP reader verifies each selected member's CRC.
                sample.writestr(info.filename, source.read(info))
        temporary.replace(destination)
    return destination
