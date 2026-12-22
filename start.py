"""Installe (si besoin) et lance AlbedoNet : python start.py"""
import hashlib, os, platform, subprocess, sys, threading, time, webbrowser
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
VENV = ROOT / ".venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
URL = "http://localhost:8000"


def run(*args):
    subprocess.check_call([str(PY), *args])


def open_when_ready():
    for _ in range(120):
        try:
            urllib.request.urlopen(URL, timeout=1)
            webbrowser.open(URL)
            return
        except OSError:
            time.sleep(1)


def requested_cities(argv):
    """`python start.py --villes paris,lyon` ne telecharge que ces villes."""
    for i, arg in enumerate(argv):
        if arg == "--villes" and i + 1 < len(argv):
            return argv[i + 1].replace(",", " ").split()
    return []


def main():
    if sys.version_info < (3, 11):
        sys.exit("Python 3.11 ou plus requis.")
    if not PY.exists():
        subprocess.check_call([sys.executable, "-m", "venv", str(VENV)])
    stamp = VENV / "requirements.sha256"
    digest = hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest()
    if not stamp.exists() or stamp.read_text() != digest:
        run("-m", "pip", "install", "--upgrade", "pip")
        if platform.system() != "Darwin":  # version CPU, bien plus legere
            run("-m", "pip", "install", "torch", "--index-url",
                "https://download.pytorch.org/whl/cpu")
        run("-m", "pip", "install", "-r", "requirements.txt")
        stamp.write_text(digest)
    if subprocess.call([str(PY), "download_checkpoints.py", *requested_cities(sys.argv)]) != 0:
        print("ATTENTION : modeles incomplets, certaines villes ne fonctionneront pas.")
    if "--install-only" in sys.argv:
        return
    threading.Thread(target=open_when_ready, daemon=True).start()
    run("-m", "uvicorn", "main:app", "--port", "8000")


if __name__ == "__main__":
    main()
