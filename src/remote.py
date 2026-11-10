"""Read-only, seekable file object over HTTP range requests.

Lets h5py read the metadata of a remote (uncompressed) HDF5 .mat file without
downloading the whole thing.  Fetched blocks are cached in memory.
"""

import io
import urllib.request


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, block_size=1 << 16):
        self.url = url
        self.block_size = block_size
        self._pos = 0
        self._cache = {}
        self.bytes_fetched = 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self.size}[whence]
        self._pos = base + offset
        return self._pos

    def _block(self, i):
        if i not in self._cache:
            lo = i * self.block_size
            hi = min(lo + self.block_size, self.size) - 1
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{hi}"})
            with urllib.request.urlopen(req) as r:
                if r.status != 206:
                    raise IOError(f"server ignored Range header (HTTP {r.status})")
                self._cache[i] = r.read()
            self.bytes_fetched += hi - lo + 1
        return self._cache[i]

    def readinto(self, b):
        n = min(len(b), max(0, self.size - self._pos))
        out, done = memoryview(b), 0
        while done < n:
            i, off = divmod(self._pos, self.block_size)
            chunk = self._block(i)[off : off + n - done]
            out[done : done + len(chunk)] = chunk
            done += len(chunk)
            self._pos += len(chunk)
        return done
