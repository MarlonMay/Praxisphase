import psutil
from threading import Event, Thread

BYTES_PER_MIB = 1024 ** 2
RAM_SAMPLE_INTERVAL_SECONDS = 0.05


class PeakRAM:
    """Sample the combined resident memory of the main process and its descendants."""

    def __init__(self):
        self.peak_bytes = 0
        self._process = psutil.Process()
        self._stop = Event()
        self._thread = Thread(target=self._sample_until_stopped, daemon=True)

    def _sample(self):
        rss = self._process.memory_info().rss
        for child in self._process.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                # Workers can exit or become inaccessible between discovery and sampling.
                continue
        self.peak_bytes = max(self.peak_bytes, rss)

    def _sample_until_stopped(self):
        while not self._stop.wait(RAM_SAMPLE_INTERVAL_SECONDS):
            self._sample()

    def __enter__(self):
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        self._thread.join()
        self._sample()
