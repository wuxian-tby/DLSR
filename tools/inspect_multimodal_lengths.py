import argparse
import pickle
from pathlib import Path

import numpy as np
from transformers import BertTokenizer


def describe(values):
    values = np.asarray(values)
    return {
        "min": int(values.min()),
        "max": int(values.max()),
        "mean": float(values.mean()),
        "p95": float(np.percentile(values, 95)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--bert_path", default="./BERT_EN")
    args = parser.parse_args()

    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    for dataset in args.datasets:
        path = Path("datasets") / dataset / f"{dataset}.pkl"
        with path.open("rb") as handle:
            data = pickle.load(handle)

        token_lengths = []
        audio_lengths = []
        video_lengths = []
        for split in ("train", "dev", "test"):
            for (words, visual, acoustic), _, _ in data[split]:
                token_lengths.append(
                    sum(len(tokenizer.tokenize(word)) for word in words)
                )
                video_lengths.append(len(visual))
                audio_lengths.append(len(acoustic))

        print(f"{dataset}: {path}")
        print(f"  text wordpieces: {describe(token_lengths)}")
        print(f"  acoustic frames: {describe(audio_lengths)}")
        print(f"  visual frames:   {describe(video_lengths)}")
        print(
            "  required padded lengths: "
            f"text={max(token_lengths) + 2}, "
            f"acoustic={max(audio_lengths)}, "
            f"visual={max(video_lengths)}"
        )


if __name__ == "__main__":
    main()
