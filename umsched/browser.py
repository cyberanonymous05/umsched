"""A real browser as competing application (Amendment 48): a separate headless Chrome with a temporary profile holding local memory-heavy pages that keep touching their data.
Never uses the user's browser, profile or the network (file:// pages, background networking off). Use as a context manager."""
from __future__ import annotations
import ctypes, os, shutil, signal, subprocess, tempfile, time, urllib.parse, urllib.request
import psutil
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PAGE = """<!doctype html><title>p</title><script>
const MB=%d, A=[]; function rnd(a){for(let i=0;i<a.length;i+=16384)crypto.getRandomValues(a.subarray(i,i+16384));}
for(let i=0;i<MB;i++){const a=new Uint8Array(1<<20);rnd(a);A.push(a);}
document.title='ready';let k=0,s=0;setInterval(()=>{for(let j=0;j<8;j++){const a=A[(k++)%%MB];for(let i=0;i<a.length;i+=4096)s=(s+a[i])&255;a[k&1048575]=s;}},50);
</script>"""

_proc = ctypes.CDLL("/usr/lib/libproc.dylib")


def phys_footprint(pid: int) -> int:
    """Physical footprint in bytes (proc_pid_rusage, RUSAGE_INFO_V4); works for same-user hardened processes, 0 if unavailable."""
    buf = (ctypes.c_uint64 * 64)()
    return int(buf[2 + 7]) if _proc.proc_pid_rusage(pid, 4, ctypes.byref(buf)) == 0 else 0      # 16-byte uuid, then 8th uint64


class Browser:
    def __init__(self, pages: int = 12, mb_per_page: int = 250):
        self.pages, self.mb, self.proc, self.dir = pages, mb_per_page, None, None

    def __enter__(self):
        self.dir = tempfile.mkdtemp(prefix="umsched_chrome_"); urls = []
        for i in range(self.pages):
            f = os.path.join(self.dir, f"p{i}.html"); open(f, "w").write(PAGE % self.mb); urls.append("file://" + f)
        self.proc = subprocess.Popen([CHROME, "--headless=new", "--remote-debugging-port=0", "--no-first-run", "--no-default-browser-check", "--disable-background-networking", "--disable-sync",
                                      "--disable-component-update", "--disable-extensions", "--disable-default-apps", "--no-pings", "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
                                      "--disable-backgrounding-occluded-windows", "--js-flags=--max-old-space-size=2048", f"--user-data-dir={self.dir}/profile", "about:blank"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        # headless Chrome accepts one target on the command line; open the pages through its local DevTools endpoint (127.0.0.1 only)
        pf, t0 = os.path.join(self.dir, "profile", "DevToolsActivePort"), time.time()
        while not os.path.exists(pf) and time.time() - t0 < 30 and self.proc.poll() is None: time.sleep(0.2)
        time.sleep(0.5); port = self.port = open(pf).readline().strip()
        for u in urls: urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/json/new?{urllib.parse.quote(u, safe=':/')}", method="PUT"), timeout=10).read()
        return self

    def mem_gib(self) -> float:
        """Sum of the physical footprints of the Chrome process tree."""
        try:
            p = psutil.Process(self.proc.pid); return sum(phys_footprint(c.pid) for c in [p] + p.children(recursive=True)) / 2 ** 30
        except psutil.Error:
            return 0.0

    def ready_pages(self) -> int:
        import json
        try: return sum(x.get("title") == "ready" for x in json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/list", timeout=5)))
        except Exception: return 0

    def wait_ready(self, timeout: float = 180) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None: return False
            if self.ready_pages() >= self.pages: return True
            time.sleep(1)
        return False

    def __exit__(self, *a):
        try: os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError): pass
        self.proc.wait(timeout=10); time.sleep(1); shutil.rmtree(self.dir, ignore_errors=True)
