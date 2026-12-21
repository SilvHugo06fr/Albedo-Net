"""Telecharge les modeles depuis les GitHub Releases et verifie leur SHA-256.

  python download_checkpoints.py             toutes les villes
  python download_checkpoints.py paris lyon  certaines villes
  python download_checkpoints.py --prepare   (auteur) prepare dist/ avant publication
"""
import hashlib, json, shutil, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "https://github.com/SilvHugo06fr/Albedo-Net/releases/download/models-v1"
HASHES = json.loads((ROOT / "checkpoints/checkpoint_hashes.json").read_text())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def local(city):
    return ROOT / "checkpoints" / city / "best_finetune.pt"


def prepare():
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    bad = [c for c in HASHES if not local(c).exists() or sha256(local(c)) != HASHES[c]]
    if bad:
        sys.exit(f"Modeles absents ou differents du registre : {bad}")
    for city in HASHES:
        shutil.copyfile(local(city), dist / f"{city}.pt")
    print(f"{len(HASHES)} fichiers prets dans dist/")


def download(city):
    target = local(city)
    if target.exists() and sha256(target) == HASHES[city]:
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    print(f"Telechargement {city} (~260 Mo)...", flush=True)
    try:
        urllib.request.urlretrieve(f"{BASE}/{city}.pt", tmp)
        if sha256(tmp) != HASHES[city]:
            raise ValueError("empreinte SHA-256 incorrecte")
        tmp.replace(target)
        return True
    except (OSError, ValueError) as exc:
        tmp.unlink(missing_ok=True)
        print(f"  Echec {city} : {exc}")
        return False


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--prepare"]:
        prepare()
        sys.exit()
    unknown = [c for c in args if c not in HASHES]
    if unknown:
        sys.exit(f"Villes inconnues : {unknown}. Choix : {list(HASHES)}")
    results = [download(c) for c in (args or HASHES)]
    sys.exit(0 if all(results) else 1)
