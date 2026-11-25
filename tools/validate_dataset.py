"""Check trusted SMR pickle data before training; fail on incompatible inputs."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np


SPECS = {"mintrec": (20, 256, 768), "mintrec2": (31, 256, 768),
         "mintrec2_30": (30, 256, 768), "mosi": (None, 47, 74)}


def validate(data, dataset):
    classes, visual_dim, acoustic_dim = SPECS[dataset]
    seen = set()
    report = {}
    for split in ("train", "dev", "test"):
        samples = data.get(split)
        if not isinstance(samples, (list, tuple)) or not samples:
            raise ValueError(f"{split}: expected a non-empty list of samples")
        maxima = {"words": 0, "visual_frames": 0, "acoustic_frames": 0}
        labels = {}
        for index, sample in enumerate(samples):
            try:
                (words, visual, acoustic), label, segment_id = sample
                if not isinstance(words, (list, tuple, np.ndarray)) or len(words) == 0:
                    raise ValueError("words must be a non-empty sequence")
                if not all(isinstance(word, str) for word in words):
                    raise ValueError("each word must be a string")
                segment_id = str(segment_id)
                if not segment_id or segment_id in seen:
                    raise ValueError(f"empty or duplicate segment ID: {segment_id!r}")
                seen.add(segment_id)
                for name, value, width in (("visual", visual, visual_dim),
                                            ("acoustic", acoustic, acoustic_dim)):
                    array = np.asarray(value)
                    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != width:
                        raise ValueError(f"{name}: expected [frames, {width}], got {array.shape}")
                    if not np.isfinite(array).all():
                        raise ValueError(f"{name}: contains non-finite values")
                    maxima[f"{name}_frames"] = max(maxima[f"{name}_frames"], len(array))
                label_array = np.asarray(label)
                if label_array.size != 1:
                    raise ValueError("label must contain exactly one value")
                number = float(label_array.reshape(-1)[0])
                if not np.isfinite(number):
                    raise ValueError("label must be finite")
                if classes is None:
                    if not -3 <= number <= 3:
                        raise ValueError("MOSI sentiment score must be in [-3, 3]")
                elif number != int(number) or not 0 <= number < classes:
                    raise ValueError(f"label must be an integer in [0, {classes - 1}]")
                labels[str(number)] = labels.get(str(number), 0) + 1
                maxima["words"] = max(maxima["words"], len(words))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{split}[{index}]: {exc}") from exc
        report[split] = {"samples": len(samples), "max_lengths": maxima, "labels": labels}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=SPECS)
    parser.add_argument("--path", required=True, type=Path,
                        help="Only load trusted pickle files")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with args.path.open("rb") as handle:
        data = pickle.load(handle)
    report = {"dataset": args.dataset, "splits": validate(data, args.dataset)}
    digest = hashlib.sha256()
    with args.path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    report["sha256"] = digest.hexdigest()
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
