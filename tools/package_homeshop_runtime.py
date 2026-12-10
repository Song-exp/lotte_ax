"""Build the ten-pair transfer archive with an explicit file allowlist and SHA-256 manifest."""

from argparse import ArgumentParser
import gzip
import hashlib
from io import BytesIO
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from homeshop_runtime.lookup import paired_lookup
from homeshop_publish_artifact import publish


TOP = "homeshop-demo"
STATIC = "dashboard/md-promo-site/dist"
DEPLOY = "deploy/homeshop"
DB = "homeshop_runtime/artifacts/demo_pairs.sqlite"
APP_FILES = ("chat.py", "competitors.py", "explanation.py", "lookup.py", "predictor.py", "proposal.py", "search.py", "server.py", "service.py")
STATIC_FILES = (
    "index.html", "model-architecture.html", "styles.css", "live-planning.css", "live-planning.js", "model-binding.js", "plan-kpi-inputs.js",
    "broadcast.css", "broadcast.js", "chat.css", "chat.js", "competitor-promotions.js", "plan-references.css", "plan-references.js",
    "backtest-data.js", "promo-model.js", "plan-reference-data.js", "lotte-homeshopping-logo.png",
)
DEPLOY_FILES = (".env.example", "Dockerfile", "Dockerfile.dockerignore", "README.md", "compose.yaml",
                "compose.public.yaml", "Caddyfile", "check.py")


def package(out):
    roster = [*(f"homeshop_runtime/{name}" for name in APP_FILES), DB, "homeshop_runtime/artifacts/tv_model.json.gz",
              *(f"{STATIC}/{name}" for name in STATIC_FILES), *(f"{DEPLOY}/{name}" for name in DEPLOY_FILES)]
    files = {key: (ROOT / key).read_bytes() for key in roster}
    files[f"{STATIC}/plan-lookup-data.js"] = paired_lookup(ROOT / DB)
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {key}\n" for key, data in sorted(files.items())
    ).encode("ascii")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as working:
        target = Path(working) / out.name
        with target.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w|", format=tarfile.USTAR_FORMAT) as archive:
                for key, data in sorted(files.items()):
                    info = tarfile.TarInfo(f"{TOP}/{key}")
                    info.size = len(data)
                    info.mode = 0o644
                    archive.addfile(info, BytesIO(data))
        with tarfile.open(target) as archive:
            if archive.getnames() != [f"{TOP}/{key}" for key in sorted(files)]:
                raise ValueError("Invalid archive member list")
            for member in archive:
                content = archive.extractfile(member).read()
                if not member.isfile() or content != files[member.name.split("/", 1)[1]]:
                    raise ValueError(f"Archive member differs from input: {member.name}")
        publish(target, out)
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/homeshop/homeshop-demo-ncp.tar.gz")
    destination = package(parser.parse_args().out)
    print(f"{destination}  sha256={hashlib.sha256(destination.read_bytes()).hexdigest()}")
