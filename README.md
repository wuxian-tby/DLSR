# Dual-Level Semantic Recalibration for Multimodal Intent Recognition

To address the heavy reliance on textual semantics in existing methods, **Dual-Level Semantic Recalibration (DLSR)** reformulates multimodal intent recognition as a **sample-wise allocation of modality contributions**. The framework dynamically adjusts the contributions of text, audio, and vision to improve the robustness of intent prediction. DLSR first constructs a joint global semantic state and uses it to guide the recalibration of token-level evidence within each modality. It then estimates each modality's contribution from the globally conditioned representations and combines the weighted modality representations with the global semantic state through residual fusion. By coupling evidence recalibration with modality contribution estimation, DLSR allocates multimodal evidence for each input sample.


## Installation

Run the commands from the repository root in a Python 3.10 environment. For GPU training, use a PyTorch build compatible with your GPU and CUDA setup.

```bash
python -m pip install -r requirements.txt
python train.py --help
```

Download [BERT-large-uncased](https://huggingface.co/google-bert/bert-large-uncased) and place its `config.json`, PyTorch weights, and `vocab.txt` in `BERT_LARGE_EN/`. The experiment launchers look for this directory. When running `train.py` directly, use `--model bert-large-uncased --bert_path ./BERT_LARGE_EN`.

## Prepare the data

Put `train.tsv`, `dev.tsv`, and `test.tsv` in the input directory for each dataset, alongside its audio and visual feature files.

| Dataset source | Feature inputs | Prepared data |
| --- | --- | --- |
| [MIntRec](https://github.com/thuiar/MIntRec#4-usage) | `audio_feats.pkl`, `video_feats.pkl` | `datasets/mintrec/mintrec.pkl` |
| [MIntRec2.0](https://github.com/thuiar/MIntRec2.0#download), in-scope splits | `wavlm_feats.pkl`, `swin_roi.pkl` | `datasets/mintrec2_30/mintrec2_30.pkl` |

The MIntRec2.0 converter expects precomputed WavLM audio and Swin ROI visual features keyed as `dia<Dialogue_id>_utt<Utterance_id>`. Run the converter for your dataset and keep the accompanying label-map JSON. The converters skip samples with missing features, so compare the converted split counts with the source TSV files.

```bash
python tools/convert_mintrec_to_dlsr_pkl.py --mintrec_dir "path/to/mintrec"
python tools/convert_mintrec2_30_to_dlsr_pkl.py --mintrec2_in_dir "path/to/mintrec2_in_scope"
```

To validate the prepared files, run the following commands.

```bash
python tools/validate_dataset.py --dataset mintrec --path datasets/mintrec/mintrec.pkl
python tools/validate_dataset.py --dataset mintrec2_30 --path datasets/mintrec2_30/mintrec2_30.pkl
```

## Train the intent model

The following launchers run the full-model configuration from each dataset's ablation suite. Their default settings are defined in the corresponding `common.py` files. Use the run configuration associated with a reported result when comparing with the paper.

```bash
python experiments/mintrec/module_ablation/run_A_full_ce.py
python experiments/mintrec2_30/module_ablation/run_A_full_ce.py
```

MIntRec runs seeds 0-9 by default. MIntRec2.0 runs seed 0. The launchers write run logs and test metrics under `outputs/<dataset>/module_ablation/A_full_ce/seed_<seed>/logs/`. For direct runs with `train.py`, use `--save_strategy best` to save the checkpoint selected on the validation set and `--save_test_predictions true` to export per-sample predictions.

See the [MIntRec ablations](experiments/mintrec/module_ablation/README.md) and [MIntRec2.0 in-scope ablations](experiments/mintrec2_30/module_ablation/README.md) for the other configurations.

## Additional experiments

- [MIntRec2.0 with out-of-scope samples](experiments/mintrec2/module_ablation/README.md) uses 31 labels, including `UNK`. Prepare the splits with `python tools/convert_mintrec2_to_dlsr_pkl.py --mintrec2_dir "path/to/mintrec2_with_oos"`. This converter expects `audio_feats.pkl` and `video_feats.pkl` alongside the TSV files.
- [MIntRec2.0-Directive9](experiments/mintrec2_30_9/train.py) trains on the nine-class directive-intent subset. Prepare this subset at `datasets/mintrec2_30_9/mintrec2_30_9.pkl` before running the launcher.
- The paper also evaluates sentiment regression on CMU-MOSI. The repository provides [CMU-MOSI classification launchers](experiments/mosi/README.md) for the two- and seven-class settings.

## Acknowledgments

Parts of the code are adapted from [CMAD](https://github.com/YetZzzzzz/CMAD). The alignment and fusion implementations draw on MVCL-DAF. See [LICENSE](LICENSE) for the MIT notice.
