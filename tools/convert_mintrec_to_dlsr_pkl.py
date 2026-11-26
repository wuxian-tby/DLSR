import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
import torch


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def normalize_video(value):
    if isinstance(value, list):
        frames = [to_numpy(item).reshape(-1, to_numpy(item).shape[-1]) for item in value]
        if not frames:
            raise ValueError("Empty video feature list")
        return np.concatenate(frames, axis=0).astype(np.float32)
    return to_numpy(value).astype(np.float32)


def normalize_audio(value):
    return to_numpy(value).astype(np.float32)


def make_key(row):
    return "{}_{}_{}".format(row["season"], row["episode"], row["clip"])


def read_rows(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def build_label_map(split_rows):
    labels = sorted({row["label"] for rows in split_rows.values() for row in rows})
    return {label: idx for idx, label in enumerate(labels)}


def convert_split(rows, audio_feats, video_feats, label_map, split_name):
    samples = []
    missing_audio = []
    missing_video = []

    for row in rows:
        key = make_key(row)
        if key not in audio_feats:
            missing_audio.append(key)
            continue
        if key not in video_feats:
            missing_video.append(key)
            continue

        words = row["text"].strip().split()
        acoustic = normalize_audio(audio_feats[key])
        visual = normalize_video(video_feats[key])
        label = np.array([[label_map[row["label"]]]], dtype=np.float32)
        segment = key
        samples.append(((words, visual, acoustic), label, segment))

    if missing_audio or missing_video:
        print(
            "{} skipped: missing_audio={}, missing_video={}".format(
                split_name, len(missing_audio), len(missing_video)
            )
        )
        if missing_audio[:3]:
            print("  missing_audio examples:", missing_audio[:3])
        if missing_video[:3]:
            print("  missing_video examples:", missing_video[:3])

    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mintrec_dir",
        type=Path,
        required=True,
    )
    parser.add_argument("--output", type=Path, default=Path("datasets/mintrec/mintrec.pkl"))
    parser.add_argument(
        "--label_map_output",
        type=Path,
        default=Path("datasets/mintrec/mintrec_label_map.json"),
    )
    args = parser.parse_args()

    split_rows = {
        "train": read_rows(args.mintrec_dir / "train.tsv"),
        "dev": read_rows(args.mintrec_dir / "dev.tsv"),
        "test": read_rows(args.mintrec_dir / "test.tsv"),
    }
    label_map = build_label_map(split_rows)

    with (args.mintrec_dir / "audio_feats.pkl").open("rb") as handle:
        audio_feats = pickle.load(handle)
    with (args.mintrec_dir / "video_feats.pkl").open("rb") as handle:
        video_feats = pickle.load(handle)

    converted = {
        split: convert_split(rows, audio_feats, video_feats, label_map, split)
        for split, rows in split_rows.items()
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        pickle.dump(converted, handle, protocol=pickle.HIGHEST_PROTOCOL)

    args.label_map_output.parent.mkdir(parents=True, exist_ok=True)
    with args.label_map_output.open("w", encoding="utf-8") as handle:
        json.dump(label_map, handle, ensure_ascii=False, indent=2)

    print("Saved:", args.output)
    print("Saved:", args.label_map_output)
    print("label_count:", len(label_map))
    for split, samples in converted.items():
        first = samples[0]
        print(
            "{}: {}, visual_dim={}, acoustic_dim={}, first_label={}".format(
                split,
                len(samples),
                first[0][1].shape,
                first[0][2].shape,
                first[1].tolist(),
            )
        )


if __name__ == "__main__":
    main()
