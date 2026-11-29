"""Download and prepare every dataset the study uses.

  python get_data.py            OpenML: MagicTelescope (controlled study) and the 18 real-world datasets
  python get_data.py --plots    also the rendered plot dataset (release dataset-v1: two zips, 326 MB) into code/data/

The synthetic data needs no download: run_study.py generates it from seeds (sklearn.datasets.make_classification).
OpenML files are cached by scikit-learn (SCIKIT_LEARN_DATA or ~/scikit_learn_data), where run_study.py and
realworld.py read them, with the same loaders used here. The plot zips are checked against their SHA-256.
"""
import argparse
import hashlib
import pathlib
import urllib.request

from plotreveal.world import real_data
from realworld import POSITIVE, VERSION, load

RELEASE = "https://github.com/Akhilesh-Vangala/what-can-a-plot-reveal/releases/download/dataset-v1"
PLOTS = {"plotreveal_confirm_synthetic.zip": "602e0a266f3052584f7c0d35172262bc432b5020d706951a9d80f5cdeefc595a",
         "plotreveal_confirm_magic.zip": "9ea3048fc7360ed75dc4961a864ecb02508d727b7239d53433b6340eb7b117ab"}
DATA = pathlib.Path(__file__).parent / "data"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def plots():
    DATA.mkdir(exist_ok=True)
    for name, digest in PLOTS.items():
        dest = DATA / name
        if not (dest.exists() and sha256(dest) == digest):
            print(f"downloading {name} ...", flush=True)
            urllib.request.urlretrieve(f"{RELEASE}/{name}", dest)
        if sha256(dest) != digest:
            raise SystemExit(f"{name}: SHA-256 mismatch, delete the file and retry")
        print(f"{name}: {dest.stat().st_size / 1e6:.0f} MB, SHA-256 verified")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plots", action="store_true", help="also download the rendered plot dataset (326 MB)")
    args = ap.parse_args()
    X, y = real_data("magic")
    print(f"{'MagicTelescope (v1)':<38} {X.shape[0]:>7,} rows  {X.shape[1]:>3} features  positive rate {y.mean():.2f}")
    for name in POSITIVE:
        X, y = load(name)
        print(f"{name + f' (v{VERSION.get(name, 1)})':<38} {X.shape[0]:>7,} rows  {X.shape[1]:>3} features  "
              f"positive rate {y.mean():.2f}")
    if args.plots:
        plots()


if __name__ == "__main__":
    main()
