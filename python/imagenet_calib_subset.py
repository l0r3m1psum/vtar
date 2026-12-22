"""Extracts the first images of each class of the ImageNet training set (one
.tar per class, as distributed) in an ImageFolder layout, for the calibration
of quantize_model.py. Calibrating on the training set keeps it apart from the
validation images used by eval_imagenet_board.py.

Usage (from the repository root):
    python python/imagenet_calib_subset.py --train D:/ILSVRC2012_img_train
"""
import argparse
import pathlib
import tarfile

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--train", required=True, type=pathlib.Path, help="Folder with the n*.tar of the classes.")
parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("build/dataset/imagenet_calib"))
parser.add_argument("--per-class", type=int, default=1)
args = parser.parse_args()

tars = sorted(args.train.glob("n*.tar"))
assert len(tars) == 1000, len(tars)
for tar in tars:
    out = args.output / tar.stem
    if out.is_dir() and len(list(out.iterdir())) >= args.per_class:
        continue
    out.mkdir(parents=True, exist_ok=True)
    # Streaming: only the first members are read.
    with tarfile.open(tar, "r|") as t:
        for i, member in enumerate(t):
            if i == args.per_class:
                break
            (out / pathlib.PurePath(member.name).name).write_bytes(t.extractfile(member).read())
print("%d classes in %s" % (len(tars), args.output))
