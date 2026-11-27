"""Run the two official mock APIs and the web app until Ctrl+C."""
import os
import signal
import subprocess
import sys
import time
from urllib.parse import urlparse
from urllib.request import urlopen
from dotenv import load_dotenv
from setup_data import ROOT, mock_directory


def healthy(url, name):
    import json
    try:
        with urlopen(url.rstrip("/") + "/health", timeout=1) as r:
            return json.load(r).get("service") == name
    except (OSError, ValueError):
        return False


def main():
    load_dotenv(ROOT / ".env")
    mocks = mock_directory()
    processes = []
    try:
        for env, module, name, default_port in (
            ("MOCK_ML_URL", "mock_ml", "mock-ml", 8001),
            ("MOCK_TOIR_URL", "mock_toir", "mock-toir", 8002),
        ):
            base = os.getenv(env, f"http://127.0.0.1:{default_port}")
            addr = urlparse(base)
            if addr.hostname not in {"127.0.0.1", "localhost"} or healthy(base, name):
                continue
            p = subprocess.Popen([sys.executable, "-m", "uvicorn", f"{module}.app:app",
                                  "--host", "127.0.0.1", "--port", str(addr.port or 80)], cwd=mocks)
            processes.append(p)
            for _ in range(120):
                if healthy(base, name):
                    break
                if p.poll() is not None:
                    raise RuntimeError(f"Сервис {name} завершился. Проверьте порт {addr.port}.")
                time.sleep(.15)
            else:
                raise RuntimeError(f"Сервис {name} не готов по адресу {base}.")
        web = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py",
                                "--server.address=" + os.environ.get("WEB_BIND_ADDRESS", "127.0.0.1"), "--server.headless=true",
                                "--browser.gatherUsageStats=false", *sys.argv[1:]], cwd=ROOT)
        processes.append(web)
        return web.wait()
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    try:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        sys.exit(main())
    except KeyboardInterrupt:
        pass
