# SMR

Semantic-Guided Modality Recalibration (SMR) for multimodal intent recognition and sentiment classification. The model uses BERT for text encoding, CTC-style soft alignment for audio and video, and Perceiver encoders for the three modality views and the global view. The global representation guides modality recalibration before four-view Transformer fusion.

## 1. Installation

Run the commands below from the repository root in a Python 3.10 environment. For GPU training, use a PyTorch build compatible with your GPU and CUDA environment. Initial small-sample checks used PyTorch 2.9.1 and Transformers 4.30.2. The dependency list allows other PyTorch versions.

```bash
python -m pip install -r requirements.txt
python train.py --help
```

Download [BERT-large-uncased](https://huggingface.co/google-bert/bert-large-uncased). Place its `config.json`, PyTorch weights, and `vocab.txt` in `BERT_LARGE_EN/`. The experiment launchers use this directory. When calling `train.py` directly, use `--bert_path` to select a different model directory. The default directory for BERT-base is `BERT_EN/`.

## 2. Data preparation

### 2.1 Download the data and features

| Dataset | Official source | Inputs for SMR |
| --- | --- | --- |
| MIntRec, 20 classes | [MIntRec](https://github.com/thuiar/MIntRec#4-usage) | `train.tsv`, `dev.tsv`, `test.tsv`, `audio_feats.pkl`, and `video_feats.pkl` |
| MIntRec2.0, 30 in-scope classes | [MIntRec2.0](https://github.com/thuiar/MIntRec2.0#download) | The three in-scope TSV splits, `wavlm_feats.pkl`, and `swin_roi.pkl`. Prepare the WavLM and Swin ROI features separately and match them to the TSV utterance IDs. |
| MIntRec2.0, 31 classes including `UNK` | [MIntRec2.0](https://github.com/thuiar/MIntRec2.0#download) | A TSV for each split containing both in-scope and out-of-scope samples, plus `audio_feats.pkl` and `video_feats.pkl` keyed by utterance ID |
| CMU-MOSI | [CMU-MOSI](https://multicomp.cs.cmu.edu/resources/cmu-mosi-dataset/), [CMU Multimodal SDK](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK) | Transcripts, original sentiment scores, 47-dimensional visual features, 74-dimensional audio features, and the official video-level splits |

For each intent dataset, put the named TSV and feature files in the same input directory. Preserve the dataset's split membership and record the feature extractor version and preprocessing. The converters report and skip samples with missing features, so compare the resulting counts with the intended splits.

### 2.2 Convert to the training format

Run the command for the dataset you want to use. Replace the example path with the directory containing your input files.

```bash
python tools/convert_mintrec_to_smr_pkl.py --mintrec_dir "path/to/mintrec"
python tools/convert_mintrec2_30_to_smr_pkl.py --mintrec2_in_dir "path/to/mintrec2_in_scope"
python tools/convert_mintrec2_to_smr_pkl.py --mintrec2_dir "path/to/mintrec2_with_oos"
```

Each converter writes `datasets/<dataset>/<dataset>.pkl` and a label-map JSON in the same directory. Keep the label map with the prepared data. The converters use alphabetically sorted intent labels, which the trainer remaps to its internal class order. Use `--dataset_path` with `train.py` to read a pickle stored elsewhere.

For MOSI, prepare `datasets/mosi/mosi.pkl` using the official SDK and the sample format below. For the 30-class MIntRec2.0 variant, the converter starts from the prepared WavLM and Swin ROI feature files.

```text
{"train": [sample, ...], "dev": [sample, ...], "test": [sample, ...]}
sample = ((words, visual, acoustic), label, segment_id)
```

`words` is a sequence of strings. Visual and acoustic arrays have shape `[frames, feature_dimension]`. Load pickle files from sources you trust. Keep the original MOSI sentiment scores in `[-3, 3]`. The two-class trainer splits scores at zero and includes zero in the non-negative class. The seven-class trainer rounds and clips the scores to the seven integer bins.

| `--dataset` | Labels or scores | Visual / audio feature dimensions | Padded lengths (text / audio / visual) |
| --- | --- | --- | --- |
| `mintrec` | 20 classes | 256 / 768 | 37 / 479 / 225 |
| `mintrec2_30` | 30 in-scope classes | 256 / 768 | 65 / 992 / 475 |
| `mintrec2` | 30 in-scope classes plus `UNK` | 256 / 768 | 76 / 992 / 475 |
| `mosi` | Original scores in `[-3, 3]` | 47 / 74 | 128 / 114 / 114 |

### 2.3 Check the prepared data

```bash
python tools/validate_dataset.py --dataset mintrec --path datasets/mintrec/mintrec.pkl --output outputs/mintrec-data-report.json
python tools/inspect_multimodal_lengths.py mintrec --bert_path ./BERT_LARGE_EN
```

Use the corresponding dataset name and path for the other datasets. The validator checks the split structure, duplicate sample IDs, labels, and feature arrays. It writes sample counts, label counts, maximum sequence lengths, and the input file's SHA-256. The length inspection also reports BERT wordpiece counts. The trainer raises an error if the configured lengths would truncate a sample with `--require_full_sequences true`.

## 3. Run the experiments

### 3.1 Train the full MIntRec model

This example uses the repository's full-model cross-entropy configuration for seed `0`. It selects the checkpoint by validation macro-F1, evaluates that checkpoint on the test set, and saves the predictions and weights.

```bash
python train.py --dataset mintrec --model bert-large-uncased --bert_path ./BERT_LARGE_EN --d_l 1024 --num_heads 8 --num_latents 32 --depth 5 --n_epochs 100 --train_batch_size 16 --dev_batch_size 8 --test_batch_size 8 --learning_rate 1e-5 --dropout_prob 0.1 --wd 0.05 --prototype_loss_weight 0 --gdaf_aux_loss_weight 0 --seed 0 --save_strategy best --best_metric valid_f1 --early_stop_patience 10 --save_test_predictions true --record_training_efficiency true
```

### 3.2 Use the dataset and ablation launchers

Choose the command for the prepared dataset. These commands start training with the configuration in each launcher's `common.py`. Use the exact saved configuration and dataset files when matching a reported run.

| Experiment | Training command | Default seeds |
| --- | --- | --- |
| MIntRec full model | `python experiments/mintrec/module_ablation/run_A_full_ce.py` | 0–9 |
| MIntRec module and loss ablations | `python experiments/mintrec/module_ablation/run_all.py` | 0–9 per variant |
| MIntRec2.0, 30 in-scope classes | `python experiments/mintrec2_30/module_ablation/run_A_full_ce.py` | 0 |
| MIntRec2.0, 31 classes including `UNK` | `python experiments/mintrec2/module_ablation/run_A_full_ce.py` | 0–9 |
| CMU-MOSI, two-class classification | `python experiments/mosi/train_2class.py` | 0 |
| CMU-MOSI, seven-class classification | `python experiments/mosi/train_7class.py` | 0 |

The `experiments/` directory also contains parameter sweeps, MOSEI classification, Directive9, cross-dataset transfer, and modality-combination launchers. Prepare the corresponding derived splits before using the Directive9, transfer, and ASR-based launchers. The modality-combination launcher uses `mintrec_va` for its ASR-assisted `A` and `AV` settings.

## 4. Find the outputs

For direct training with `train.py`, the default directories are `outputs/<dataset>/logs/` for logs and `outputs/<dataset>/checkpoints/` for saved weights. Override them with `--log_dir` and `--save_path`.

| File | Contents |
| --- | --- |
| `smr_<dataset>_seed<seed>_<timestamp>.json` | Run configuration, epoch metrics, validation selection, final test metrics, and confusion matrix. Add `--record_training_efficiency true` to record runtime and parameter counts. |
| `smr_<dataset>_seed<seed>_<timestamp>_test.csv` | Selected validation metrics and final test metrics in one row |
| `smr_<dataset>_seed<seed>_<timestamp>_test_predictions.csv` | Predicted labels, true labels, and confidence scores. Enable with `--save_test_predictions true`. |
| `state_dict_<dataset>.pt` | Model weights. Use `--save_strategy best` to save the best validation checkpoint. The default save strategy is `none`. |

A run with prototype loss adds `_cbproto` to the log names. The MIntRec full-model launcher writes logs under `outputs/mintrec/module_ablation/A_full_ce/seed_<seed>/logs/`. The MOSI launchers write logs under `outputs/mosi/2class/logs/` and `outputs/mosi/7class/logs/`.

To record the environment used for a run, save the environment report and package versions alongside the logs.

```bash
python tools/capture_environment.py --output outputs/environment.json
python -m pip freeze > outputs/environment-packages.txt
```

## Attribution

Parts of SMR are adapted from [CMAD](https://github.com/YetZzzzzz/CMAD). See [LICENSE](LICENSE) for its MIT notice. GDAF and CTC-style alignment draw on MVCL-DAF. Dataset and pretrained model access is governed by the respective providers' terms.
