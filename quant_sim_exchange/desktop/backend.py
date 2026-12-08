"""Start the desktop application's private, loopback-only backend."""

import ctypes
from ctypes import wintypes
import logging
import msvcrt
import os
import socket
import sys
from threading import Thread
import time

import uvicorn

from src.storage.data_paths import data_directory


class DesktopServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            port = sockets[0].getsockname()[1]
            print(f"SIMEX_READY http://127.0.0.1:{port}/", flush=True)
            Thread(target=self.watch_parent, name="desktop-parent", daemon=True).start()

    def watch_parent(self) -> None:
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdin.fileno()))
        peek = ctypes.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
        peek.argtypes = (wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                         wintypes.LPDWORD, wintypes.LPDWORD, wintypes.LPDWORD)
        peek.restype = wintypes.BOOL
        # Blocking reads hold a Windows CRT lock that can stall native extension loading.
        while not self.should_exit and peek(handle, None, 0, None, None, None):
            time.sleep(0.2)
        self.should_exit = True


def main() -> None:
    data = data_directory()
    data.mkdir(parents=True, exist_ok=True)
    strategies = data.parent / "strategies"
    strategies.mkdir(exist_ok=True)
    sys.path.append(str(strategies))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(data.parent / "numba-cache"))
    logging.basicConfig(
        filename=data.parent / "simex.log", encoding="utf-8", level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    # Keep the same bound socket through startup, including when another SIMEX is running.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        server = DesktopServer(uvicorn.Config(
            "src.terminal.app:app", access_log=False, log_config=None,
            timeout_graceful_shutdown=4,
        ))

        try:
            server.run(sockets=[listener])
        except Exception:
            logging.getLogger(__name__).exception("Desktop server failed")
            raise
        finally:
            ray = sys.modules.get("ray")
            if ray is not None and ray.is_initialized():
                ray.shutdown()


if __name__ == "__main__":
    main()
