"""Read selected files from the published RoboCasa asset ZIP archives."""

import io
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile


class RemoteZipFile(io.RawIOBase):
    block_size = 2 * 1024 * 1024

    def __init__(self, url):
        self.url = url
        self.position = 0
        self.size = None
        self.block = b""
        self.block_start = -1
        self.transferred = 0
        self.fetch(0, 0)

    def fetch(self, start, end):
        request = Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(4):
            try:
                with urlopen(request, timeout=30) as response:
                    content_range = response.headers.get("Content-Range", "")
                    if response.status != 206 or not content_range.startswith(f"bytes {start}-{end}/"):
                        raise OSError(f"Expected bytes {start}-{end}, received {response.status} {content_range}")
                    self.size = int(content_range.rsplit("/", 1)[-1])
                    data = response.read()
                if len(data) != end - start + 1:
                    raise OSError(f"Incomplete download of bytes {start}-{end}")
                self.transferred += len(data)
                return data
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)

    def seek(self, offset, whence=0):
        origin = (0, self.position, self.size)[whence]
        self.position = max(0, origin + offset)
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, length=-1):
        end = self.size if length < 0 else min(self.position + length, self.size)
        chunks = []
        while self.position < end:
            start = self.position // self.block_size * self.block_size
            if start != self.block_start:
                self.block = self.fetch(start, min(start + self.block_size, self.size) - 1)
                self.block_start = start
            stop = min(end, start + len(self.block))
            chunks.append(self.block[self.position - start:stop - start])
            self.position = stop
        return b"".join(chunks)


def shared_archive(box_link):
    prefix, share_id = box_link.rstrip("/").rsplit("/s/", 1)
    return RemoteZipFile(f"{prefix}/shared/static/{share_id}.zip")


def extract_subset(assets, box_link, names, archive_prefix, dest_prefix):
    source = shared_archive(box_link)
    with ZipFile(source) as archive:
        entries = {}
        for item in archive.infolist():
            if item.is_dir():
                continue
            name = item.filename.removeprefix("./")
            if name.startswith(archive_prefix + "/"):
                entries[f"{dest_prefix}/{name.removeprefix(archive_prefix + '/')}"] = item
        missing = names - entries.keys()
        present = names & entries.keys()
        for name in sorted(present, key=lambda selected: entries[selected].header_offset):
            dest = assets / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(archive.read(entries[name]))
            tmp.replace(dest)
    print(f"{dest_prefix}: installed {len(present)} assets using {source.transferred / 2**20:.1f} MiB of archive ranges", flush=True)
    return missing
