"""Read single members of a big zip over HTTP range requests (no full download)."""

from __future__ import annotations

import io
import struct
import time
import urllib.request
import zipfile
import zlib


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file. Used once, to read the zip directory."""

    def __init__(self, url: str, size: int, block: int = 4 * 1024 * 1024):
        self.url, self.size, self.block = url, size, block
        self.pos = 0
        self._start = 0
        self._buf = b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: offset, io.SEEK_CUR: self.pos + offset, io.SEEK_END: self.size + offset}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        if not (self._start <= self.pos and self.pos + n <= self._start + len(self._buf)):
            start = max(0, min(self.pos, self.size - self.block)) if n <= self.block else self.pos
            length = max(self.block, n)
            self._buf = fetch_range(self.url, start, min(start + length, self.size) - 1)
            self._start = start
        off = self.pos - self._start
        b[:n] = self._buf[off:off + n]
        self.pos += n
        return n


def fetch_range(url: str, first: int, last: int, tries: int = 6) -> bytes:
    """Bytes first..last inclusive. Insists on a 206 answer so a server that ignores Range fails loudly."""
    err = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise OSError(f"server ignored Range (status {r.status})")
                data = r.read()
            if len(data) != last - first + 1:
                raise OSError("short range read")
            return data
        except Exception as exc:  # noqa: BLE001 - retried, then raised below
            err = exc
            time.sleep(min(2 ** attempt, 30))
    raise OSError(f"range fetch failed: {err}")


def open_directory(url: str, size: int) -> zipfile.ZipFile:
    return zipfile.ZipFile(RangeFile(url, size))


def read_member(url: str, info: zipfile.ZipInfo) -> bytes:
    """Fetch and check one member. CRC-32 from the zip directory must match."""
    slack = 512
    span = 30 + len(info.filename.encode("utf-8")) + slack + info.compress_size
    blob = fetch_range(url, info.header_offset, info.header_offset + span - 1)
    sig, = struct.unpack("<I", blob[:4])
    if sig != 0x04034B50:
        raise ValueError("bad local header")
    name_len, extra_len = struct.unpack("<HH", blob[26:30])
    start = 30 + name_len + extra_len
    if start + info.compress_size > len(blob):
        blob = fetch_range(url, info.header_offset, info.header_offset + start + info.compress_size - 1)
    raw = blob[start:start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        data = raw
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(raw, -15)
    else:
        raise ValueError(f"unsupported compression {info.compress_type}")
    if len(data) != info.file_size or zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise ValueError(f"CRC mismatch for {info.filename}")
    return data
