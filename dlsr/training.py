from __future__ import absolute_import, division, print_function

import argparse
import csv
import json
import os
import random
import pickle
from collections import defaultdict
import numpy as np
from typing import *
import time
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from .model import DLSRModel
from torch.nn import CrossEntropyLoss
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from .modules.prototype_loss import class_balanced_prototype_loss

# Respect the caller's device selection, including CUDA_VISIBLE_DEVICES.
DEVICE = None
args = None

OFFICIAL_LABEL_ORDERS = {
    "mintrec": [
        "Complain", "Praise", "Apologise", "Thank", "Criticize",
        "Care", "Agree", "Taunt", "Flaunt", "Joke", "Oppose",
        "Comfort", "Inform", "Advise", "Arrange", "Introduce", "Leave",
        "Prevent", "Greet", "Ask for help",
    ],
    "mintrec2": [
        "Introduce", "Inform", "Explain", "Greet", "Ask for help",
        "Thank", "Confirm", "Agree", "Apologise", "Arrange", "Complain",
        "Advise", "Acknowledge", "Warn", "Taunt", "Criticize", "Care",
        "Invite", "Comfort", "Praise", "Flaunt", "Emphasize", "Leave",
        "Prevent", "Oppose", "Plan", "Doubt", "Joke",
        "Asking for opinions", "Refuse", "UNK",
    ],
}
OFFICIAL_LABEL_ORDERS["mintrec2_30"] = [
    label for label in OFFICIAL_LABEL_ORDERS["mintrec2"] if label != "UNK"
]
OFFICIAL_LABEL_ORDERS["mintrec2_30_9"] = [
    "Advise",
    "Arrange",
    "Prevent",
    "Ask for help",
    "Invite",
    "Plan",
    "Asking for opinions",
    "Confirm",
    "Warn",
]
OFFICIAL_LABEL_ORDERS["mintrec_va"] = OFFICIAL_LABEL_ORDERS["mintrec"]
OFFICIAL_LABEL_ORDERS["mintrec_to_mintrec2"] = OFFICIAL_LABEL_ORDERS["mintrec"]
OFFICIAL_LABEL_ORDERS["mintrec2_to_mintrec"] = OFFICIAL_LABEL_ORDERS["mintrec"]


def convert_label_id(label_id):
    if args.dataset in ("mosi", "mosei"):
        score = float(np.asarray(label_id).reshape(-1)[0])
        if args.sentiment_classes == 2:
            return int(score >= 0.0)
        rounded_score = int(np.clip(np.rint(score), -3, 3))
        return rounded_score + 3

    """Map the alphabetically encoded PKL labels to the official class order."""
    official_order = OFFICIAL_LABEL_ORDERS[args.dataset]
    legacy_order = sorted(official_order)
    legacy_id = int(np.asarray(label_id).reshape(-1)[0])
    if not 0 <= legacy_id < len(legacy_order):
        raise ValueError(
            f"Label id {legacy_id} is outside the {args.dataset} label range."
        )
    class_name = legacy_order[legacy_id]
    return official_order.index(class_name)


def str2bool(s):
    if isinstance(s, bool):
        return s
    if s.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif s.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError(
            "Boolean value expected. Recieved {0}".format(s)
        )


def modality_combination(s):
    aliases = {
        "text": "l",
        "language": "l",
        "audio": "a",
        "acoustic": "a",
        "video": "v",
        "visual": "v",
        "all": "lav",
        "full": "lav",
    }
    value = aliases.get(str(s).strip().lower(), str(s).strip().lower())
    value = value.replace(",", "").replace("+", "").replace("_", "").replace("-", "")
    if not value:
        raise argparse.ArgumentTypeError("At least one modality must be available.")
    invalid = sorted(set(value) - set("lav"))
    if invalid:
        raise argparse.ArgumentTypeError(
            "available_modalities only accepts l, a, v, or aliases text/audio/visual. "
            f"Received invalid value: {s}"
        )
    return "".join(modality for modality in "lav" if modality in value)


def seed(s):
    if isinstance(s, int):
        if 0 <= s <= 9999:
            return s
        else:
            raise argparse.ArgumentTypeError(
                "Seed must be between 0 and 2**32 - 1. Received {0}".format(s)
            )
    elif s == "random":
        return random.randint(0, 9999)
    else:
        raise argparse.ArgumentTypeError(
            "Integer value is expected. Recieved {0}".format(s)
        )


def return_unk():
    return 0


class InputFeatures(object):
    """A single set of features of data."""

    def __init__(self, input_ids, visual, acoustic, input_mask, segment_ids, label_id):
        self.input_ids = input_ids
        self.visual = visual
        self.acoustic = acoustic
        self.input_mask = input_mask
        self.segment_ids = segment_ids
        self.label_id = label_id


class MultimodalFeatureDataset(Dataset):
    def __init__(self, features):
        self.features = features

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index]


def pad_feature_sequence(sequence, target_length):
    sequence = torch.as_tensor(sequence, dtype=torch.float)
    if sequence.size(0) > target_length:
        raise ValueError(
            f"Feature length {sequence.size(0)} exceeds configured length {target_length}."
        )
    if sequence.size(0) == target_length:
        return sequence
    padding = sequence.new_zeros(target_length - sequence.size(0), sequence.size(1))
    return torch.cat([sequence, padding], dim=0)


def collate_multimodal_features(features):
    return (
        torch.tensor([f.input_ids for f in features], dtype=torch.long),
        torch.stack(
            [pad_feature_sequence(f.visual, args.visual_length) for f in features]
        ),
        torch.stack(
            [pad_feature_sequence(f.acoustic, args.acoustic_length) for f in features]
        ),
        torch.tensor([f.input_mask for f in features], dtype=torch.long),
        torch.tensor([f.segment_ids for f in features], dtype=torch.long),
        torch.tensor(
            [int(np.asarray(f.label_id).reshape(-1)[0]) for f in features],
            dtype=torch.long,
        ),
    )


def convert_to_features(args, examples, max_seq_length, tokenizer):
    features = []

    for (ex_index, example) in enumerate(examples):

        (words, visual, acoustic), label_id, segment = example  #
        acoustic = np.nan_to_num(
            np.asarray(acoustic), nan=0.0, posinf=0.0, neginf=0.0
        )
        visual = np.nan_to_num(
            np.asarray(visual), nan=0.0, posinf=0.0, neginf=0.0
        )
        sentence = " ".join(str(word) for word in words)
        tokens = tokenizer.tokenize(sentence)
        limits = {
            "text": (len(tokens), args.text_length - 2),
            "acoustic": (len(acoustic), args.acoustic_length),
            "visual": (len(visual), args.visual_length),
        }
        exceeded = [
            f"{name}={length}>{limit}"
            for name, (length, limit) in limits.items()
            if length > limit
        ]
        if exceeded and args.require_full_sequences:
            raise ValueError(
                "Configured lengths would truncate a sample: " + ", ".join(exceeded)
            )
        tokens = tokens[: args.text_length - 2]
        acoustic = acoustic[: args.acoustic_length]
        visual = visual[: args.visual_length]

        if args.model in ("bert-base-uncased", "bert-large-uncased"):
            prepare_input = prepare_bert_input

        input_ids, visual, acoustic, input_mask, segment_ids = prepare_input(
            args, tokens, visual, acoustic, tokenizer
        )

        # Check input length
        assert len(input_ids) == args.max_seq_length
        assert len(input_mask) == args.max_seq_length
        assert len(segment_ids) == args.max_seq_length
        assert acoustic.shape[0] <= args.acoustic_length
        assert visual.shape[0] <= args.visual_length

        features.append(
            InputFeatures(
                input_ids=input_ids,
                input_mask=input_mask,
                segment_ids=segment_ids,
                visual=visual,
                acoustic=acoustic,
                label_id=convert_label_id(label_id),
            )
        )
    return features


def prepare_bert_input(args, tokens, visual, acoustic, tokenizer):  # include the text or not
    CLS = tokenizer.cls_token
    SEP = tokenizer.sep_token
    tokens = [CLS] + tokens + [SEP]

    input_ids = tokenizer.convert_tokens_to_ids(tokens)
    segment_ids = [0] * len(input_ids)
    input_mask = [1] * len(input_ids)

    pad_length = args.text_length - len(input_ids)

    padding = [0] * pad_length

    # Pad inputs
    input_ids += padding
    input_mask += padding
    segment_ids += padding

    return input_ids, visual, acoustic, input_mask, segment_ids


def get_tokenizer(model):
    if model in ("bert-base-uncased", "bert-large-uncased"):
        return BertTokenizer.from_pretrained(args.bert_path)
    raise ValueError(f"Unsupported BERT model: {model}")


def get_appropriate_dataset(data):
    tokenizer = get_tokenizer(args.model)

    features = convert_to_features(args, data, args.max_seq_length, tokenizer)
    return MultimodalFeatureDataset(features)


def get_dataset_pkl_path():
    if args.dataset_path is not None:
        if not os.path.isfile(args.dataset_path):
            raise FileNotFoundError(f"Dataset file does not exist: {args.dataset_path}")
        return args.dataset_path
    candidates = [
        os.path.join("./datasets", args.dataset, f"{args.dataset}.pkl"),
        os.path.join("./datasets", f"{args.dataset}.pkl"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Could not find dataset pkl. Tried: {}".format(", ".join(candidates))
    )


def set_up_data_loader():
    dataset_path = get_dataset_pkl_path()
    print(f"Loading dataset: {dataset_path}")
    with open(dataset_path, "rb") as handle:  #
        data = pickle.load(handle)

    train_data = data["train"]
    dev_data = data["dev"]
    test_data = data["test"]

    train_dataset = get_appropriate_dataset(train_data)
    dev_dataset = get_appropriate_dataset(dev_data)
    test_dataset = get_appropriate_dataset(test_data)

    num_train_optimization_steps = (
            int(
                len(train_dataset) / args.train_batch_size /
                args.gradient_accumulation_step
            )
            * args.n_epochs
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=collate_multimodal_features,
    )

    dev_dataloader = DataLoader(
        dev_dataset,
        batch_size=args.dev_batch_size,
        shuffle=False,
        collate_fn=collate_multimodal_features,
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.test_batch_size,
        shuffle=False,
        collate_fn=collate_multimodal_features,
    )

    return (
        train_dataloader,
        dev_dataloader,
        test_dataloader,
        num_train_optimization_steps,
    )


def prep_for_training(num_train_optimization_steps: int):
    model = DLSRModel.from_pretrained(
        args.bert_path,
        num_labels=args.num_labels,
        args=args,
    )
    if hasattr(model, "classifier"):
        model.classifier = nn.Linear(args.d_l, args.num_labels)

    total_para = 0
    for param in model.parameters():
        total_para += np.prod(param.size())
    print('total parameter for the model: ', total_para)

    if args.load:
        model.load_state_dict(torch.load(args.model_path, map_location=DEVICE))

    model.to(DEVICE)

    return model


def set_random_seed(seed: int):
    """
    Helper function to seed experiment for reproducibility.
    If -1 is provided as seed, experiment uses random seed from 0~9999

    Args:
        seed (int): integer to be used as seed, use -1 to randomly seed experiment
    """

    print("Seed: {}".format(seed))

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.deterministic = True

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


parser = argparse.ArgumentParser(description="Train DLSR on a multimodal classification dataset")
parser.add_argument("--dataset", type=str,
                    choices=[
                        "mintrec", "mintrec2", "mintrec2_30", "mintrec2_30_9",
                        "mintrec_va",
                        "mintrec_to_mintrec2", "mintrec2_to_mintrec",
                        "mosi", "mosei",
                    ],
                    default="mintrec")
parser.add_argument("--dataset_path", help="path to a dataset pickle file")
parser.add_argument("--device", default="auto",
                    help="device for training or inference (auto, cpu, cuda, cuda:0, ...)")
parser.add_argument("--num_labels", type=int, default=None)
parser.add_argument(
    "--sentiment_classes",
    type=int,
    choices=[2, 7],
    default=None,
    help="classification target for MOSI/MOSEI: 2 uses <0 vs >=0; 7 uses rounded -3..3",
)
parser.add_argument("--max_seq_length", type=int, default=60)
parser.add_argument("--text_length", type=int, default=None)
parser.add_argument("--acoustic_length", type=int, default=None)
parser.add_argument("--visual_length", type=int, default=None)
parser.add_argument("--train_batch_size", type=int, default=64)
parser.add_argument("--dev_batch_size", type=int, default=128)
parser.add_argument("--test_batch_size", type=int, default=128)
parser.add_argument("--n_epochs", type=int, default=60)
parser.add_argument("--dropout_prob", type=float, default=0.3)
parser.add_argument(
    "--model",
    type=str,
    choices=["bert-base-uncased", "bert-large-uncased"],
    default="bert-base-uncased",
)
parser.add_argument(
    "--bert_path",
    type=str,
    default=None,
    help="local pretrained BERT directory",
)
parser.add_argument("--learning_rate", type=float, default=2e-5)  # 2E-5
parser.add_argument("--gradient_accumulation_step", type=int, default=1)  # don't need this
parser.add_argument("--d_l", type=int, default=96)  # 80
parser.add_argument("--seed", type=int, default=5576)

parser.add_argument("--attn_dropout", type=float, default=0.5)  # attn_dropout
parser.add_argument("--num_heads", type=int, default=16)  # 5
parser.add_argument("--relu_dropout", type=float, default=0.3)
parser.add_argument("--res_dropout", type=float, default=0.3)
parser.add_argument("--embed_dropout", type=float, default=0.2)
parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')  # 0.01
parser.add_argument('--schedule', default=[80, 100], nargs='*', type=int,
                    help='legacy option retained for CLI compatibility; ignored')
parser.add_argument("--adam_epsilon", default=1e-8, type=float, help="Epsilon for Adam optimizer.")
parser.add_argument("--warmup_ratio", default=0.1, type=float,
                    help="fraction of optimizer steps used for linear warmup")
parser.add_argument("--load", type=int, default=0)
parser.add_argument("--test", type=int, default=0)  ####test or not
parser.add_argument("--model_path", type=str, default='dlsr.pt')
parser.add_argument('--cos', action='store_true',
                    help='legacy option retained for CLI compatibility; ignored')
parser.add_argument("--alignment", type=str,
                    choices=["align", "unalign"], default="align")
parser.add_argument("--use_ctc_align", type=str2bool, default=True)
parser.add_argument("--require_full_sequences", type=str2bool, default=True)
parser.add_argument(
    "--available_modalities",
    type=modality_combination,
    default="lav",
    help=(
        "available input modalities for missing-modality experiments. "
        "Use any non-empty combination of l/a/v, for example l, av, or lav."
    ),
)
parser.add_argument(
    "--print_test_confusion_matrix",
    type=str2bool,
    default=False,
    help="print the final test confusion matrix after loading the best validation model",
)
parser.add_argument(
    "--print_normalized_test_confusion_matrix",
    type=str2bool,
    default=False,
    help="print the row-normalized final test confusion matrix",
)
parser.add_argument(
    "--print_test_classification_report",
    type=str2bool,
    default=False,
    help="print and save per-class precision, recall, F1, and support",
)
parser.add_argument(
    "--print_gdaf_weight_distribution",
    type=str2bool,
    default=False,
    help="print final test DLSR-AF weight distribution over text, acoustic, and visual branches",
)
parser.add_argument(
    "--save_test_predictions",
    type=str2bool,
    default=False,
    help="save final test predictions, labels, class names, and confidence to CSV",
)
parser.add_argument(
    "--record_training_efficiency",
    type=str2bool,
    default=False,
    help="record runtime, parameter count, and peak CUDA memory",
)

# new
parser.add_argument('--p_attn_dropout', type=float, default=0.0,
                    help='feedforward layer dropout in perceiver')
parser.add_argument('--p_ff_dropout', type=float, default=0.0,
                    help='feedforward layer dropout in perceiver')
parser.add_argument('--te_layers', type=int, default=2,
                    help='layers of the transformer encoders')
parser.add_argument('--depth', type=int, default=2,
                    help='layers of the perceiver')
parser.add_argument('--num_latents', type=int, default=5,
                    help='number of learnable latents')
parser.add_argument('--latent_dim', type=int, default=96,
                    help='hidden_dimensions of the learnable units')
parser.add_argument('--save_path', type=str, default=None,
                    help='directory for storing checkpoints')
parser.add_argument('--log_dir', type=str, default=None,
                    help='directory for storing training logs')
parser.add_argument('--save_strategy', type=str, default='none',
                    choices=['best', 'last', 'all', 'none'],
                    help='checkpoint policy: best, last, all, or none')
parser.add_argument('--best_metric', type=str, default='valid_f1',
                    choices=['valid_loss', 'valid_acc', 'valid_f1', 'valid_macro_f1',
                             'valid_weighted_f1'],
                    help='validation metric used for best-model selection and early stopping')
parser.add_argument('--early_stop_patience', type=int, default=10,
                    help='stop if best_metric does not improve for this many epochs')

parser.add_argument('--clip', type=float, default=1.0,
                    help='gradient clip value (default: 0.8)')
parser.add_argument('--prototype_loss_weight', type=float, default=0.1,
                    help='weight of the class-balanced prototype loss')
parser.add_argument('--prototype_temperature', type=float, default=0.1,
                    help='temperature used by the prototype contrastive loss')
parser.add_argument('--class_balance_beta', type=float, default=0.999,
                    help='effective-number beta used for class balancing')
parser.add_argument('--gdaf_aux_loss_weight', type=float, default=0.0,
                    help='weight of the auxiliary classifier on the pooled fused view')
parser.add_argument('--use_perceiver', type=str2bool, default=True,
                    help='use learnable Perceivers; false uses adaptive average pooling')
parser.add_argument('--use_gdaf', type=str2bool, default=True,
                    help='use DLSR-AF; false uses an unweighted mean of the four latent views')
parser.add_argument('--use_four_view_fusion', type=str2bool, default=True,
                    help='use four-view Transformer fusion; false classifies pooled fused_z')

def configure(argv=None):
    global args, DEVICE
    args = parser.parse_args(argv)
    if args.bert_path is None:
        args.bert_path = (
            "./BERT_LARGE_EN/"
            if args.model == "bert-large-uncased"
            else "./BERT_EN/"
        )
    if args.dataset in ('mintrec', 'mintrec_va'):
        args.TEXT_DIM = 1024 if args.model == "bert-large-uncased" else 768
        args.ACOUSTIC_DIM = 768
        args.VISUAL_DIM = 256
        if args.num_labels is None:
            args.num_labels = 20
        default_lengths = (37, 479, 225)
    elif args.dataset == 'mintrec2':
        args.TEXT_DIM = 1024 if args.model == "bert-large-uncased" else 768
        args.ACOUSTIC_DIM = 768
        args.VISUAL_DIM = 256
        if args.num_labels is None:
            args.num_labels = 31
        default_lengths = (76, 992, 475)
    elif args.dataset == 'mintrec2_30':
        args.TEXT_DIM = 1024 if args.model == "bert-large-uncased" else 768
        args.ACOUSTIC_DIM = 768
        args.VISUAL_DIM = 256
        if args.num_labels is None:
            args.num_labels = 30
        default_lengths = (65, 992, 475)
    elif args.dataset == 'mintrec2_30_9':
        args.TEXT_DIM = 1024 if args.model == "bert-large-uncased" else 768
        args.ACOUSTIC_DIM = 768
        args.VISUAL_DIM = 256
        if args.num_labels is None:
            args.num_labels = 9
        default_lengths = (65, 992, 475)
    elif args.dataset in ('mintrec_to_mintrec2', 'mintrec2_to_mintrec'):
        args.TEXT_DIM = 1024 if args.model == "bert-large-uncased" else 768
        args.ACOUSTIC_DIM = 768
        args.VISUAL_DIM = 256
        if args.num_labels is None:
            args.num_labels = 20
        default_lengths = (76, 992, 475)
    elif args.dataset == 'mosi':
        if args.sentiment_classes not in (2, 7):
            raise ValueError("--sentiment_classes must be 2 or 7 for MOSI.")
        args.TEXT_DIM = 1024 if args.model == "bert-large-uncased" else 768
        args.ACOUSTIC_DIM = 74
        args.VISUAL_DIM = 47
        args.num_labels = args.sentiment_classes
        default_lengths = (128, 114, 114)
    elif args.dataset == 'mosei':
        if args.sentiment_classes not in (2, 7):
            raise ValueError("--sentiment_classes must be 2 or 7 for MOSEI.")
        args.TEXT_DIM = 1024 if args.model == "bert-large-uncased" else 768
        args.ACOUSTIC_DIM = 74
        args.VISUAL_DIM = 35
        args.num_labels = args.sentiment_classes
        default_lengths = (64, 50, 50)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    args.text_length = args.text_length or default_lengths[0]
    args.acoustic_length = args.acoustic_length or default_lengths[1]
    args.visual_length = args.visual_length or default_lengths[2]
    args.max_seq_length = args.text_length
    if args.dataset in ("mosi", "mosei"):
        args.label_order = (
            ["negative", "non_negative"]
            if args.sentiment_classes == 2
            else ["-3", "-2", "-1", "0", "1", "2", "3"]
        )
        args.label_remap = (
            "score_lt_0_vs_ge_0"
            if args.sentiment_classes == 2
            else "round_clip_minus3_to3"
        )
    else:
        args.label_order = OFFICIAL_LABEL_ORDERS[args.dataset]
        args.label_remap = "legacy_alphabetical_to_official"
    args.optimizer_name = "torch.optim.AdamW"
    args.lr_scheduler = "linear_with_warmup"
    args.weight_decay_scope = "all_parameters"
    args.classifier_initialization = "pytorch_default_after_pretrained_load"
    args.test_set_used_for_model_selection = False
    args.test_evaluated_each_epoch = False
    args.model_variant = "dlsr"

    if args.save_path is None:
        args.save_path = os.path.join("./outputs", args.dataset, "checkpoints")
    if args.log_dir is None:
        args.log_dir = os.path.join("./outputs", args.dataset, "logs")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    DEVICE = torch.device(device_name)
    return args


def get_train_class_counts(train_dataloader):
    counts = np.zeros(args.num_labels, dtype=np.int64)
    for feature in train_dataloader.dataset.features:
        label = int(np.asarray(feature.label_id).reshape(-1)[0])
        counts[label] += 1
    return counts


def unpack_model_outputs(outputs):
    if len(outputs) == 3:
        logits, features, aux_logits = outputs
    else:
        logits, features = outputs
        aux_logits = None
    return logits, features, aux_logits


def train_epoch(model, train_dataloader, optimizer, scheduler):
    model.train()
    tr_loss = 0
    tr_ce_loss = 0
    tr_prototype_loss = 0
    tr_aux_loss = 0
    nb_tr_steps = 0
    embeddings = []
    mm_labels = []
    class_counts = get_train_class_counts(train_dataloader)

    optimizer.zero_grad()
    accumulation_steps = max(args.gradient_accumulation_step, 1)
    for step, batch in enumerate(tqdm(train_dataloader, desc="Iteration")):
        batch = tuple(t.to(DEVICE) for t in batch)
        input_ids, visual, acoustic, input_mask, segment_ids, label_ids = batch
        visual = torch.squeeze(visual, 1)
        acoustic = torch.squeeze(acoustic, 1)
        model_outputs = model(
            input_ids,
            visual,
            acoustic,
            label_ids,
            token_type_ids=segment_ids,
            attention_mask=input_mask,
            labels=None,
        )

        logits, h, aux_logits = unpack_model_outputs(model_outputs)

        loss_fct = CrossEntropyLoss()
        loss_ce = loss_fct(logits, label_ids.view(-1))
        if aux_logits is not None and args.gdaf_aux_loss_weight > 0:
            loss_aux = loss_fct(aux_logits, label_ids.view(-1))
        else:
            loss_aux = loss_ce.new_zeros(())
        if args.prototype_loss_weight > 0:
            loss_prototype = class_balanced_prototype_loss(
                h,
                label_ids.view(-1),
                model.class_prototypes,
                class_counts,
                temperature=args.prototype_temperature,
                beta=args.class_balance_beta,
            )
        else:
            loss_prototype = loss_ce.new_zeros(())
        loss_all = (
                loss_ce
                + args.prototype_loss_weight * loss_prototype
                + args.gdaf_aux_loss_weight * loss_aux
        )

        (loss_all / accumulation_steps).backward()

        should_step = (
                (step + 1) % accumulation_steps == 0
                or step + 1 == len(train_dataloader)
        )
        if should_step:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        embeddings.append(h.detach().cpu().numpy())
        mm_labels.append(label_ids.detach().cpu().numpy())

        tr_loss += loss_all.item()
        tr_ce_loss += loss_ce.item()
        tr_prototype_loss += loss_prototype.item()
        tr_aux_loss += loss_aux.item()
        nb_tr_steps += 1
    embeddings = np.concatenate(embeddings)
    mm_labels = np.concatenate(mm_labels)
    return (
        tr_loss / nb_tr_steps,
        tr_ce_loss / nb_tr_steps,
        tr_prototype_loss / nb_tr_steps,
        tr_aux_loss / nb_tr_steps,
        embeddings,
        mm_labels,
    )


def eval_epoch(model: nn.Module, dev_dataloader: DataLoader):
    model.eval()
    eval_loss = 0
    nb_eval_steps = 0
    preds = []
    labels = []
    with torch.no_grad():
        for step, batch in enumerate(tqdm(dev_dataloader, desc="Iteration")):
            batch = tuple(t.to(DEVICE) for t in batch)

            input_ids, visual, acoustic, input_mask, segment_ids, label_ids = batch
            visual = torch.squeeze(visual, 1)
            acoustic = torch.squeeze(acoustic, 1)
            model_outputs = model.test(
                input_ids,
                visual,
                acoustic,
                token_type_ids=segment_ids,
                attention_mask=input_mask,
            )

            logits, h, _ = unpack_model_outputs(model_outputs)

            loss_fct = CrossEntropyLoss()
            loss = loss_fct(logits, label_ids.view(-1))
            preds.extend(torch.argmax(logits, dim=1).detach().cpu().numpy().tolist())
            labels.extend(label_ids.view(-1).detach().cpu().numpy().tolist())

            if args.gradient_accumulation_step > 1:
                loss = loss / args.gradient_accumulation_step

            eval_loss += loss.item()
            nb_eval_steps += 1
    return build_eval_metrics(np.array(preds), np.array(labels), eval_loss / nb_eval_steps, prefix="valid_")


def get_gdaf_module(model):
    candidate = model.module if hasattr(model, "module") else model
    return getattr(candidate, "gdaf", None)


def get_last_gdaf_weight_distribution(model):
    gdaf = get_gdaf_module(model)
    if gdaf is None:
        return None
    distribution = getattr(gdaf, "last_weight_distribution", None)
    if distribution is None:
        return None
    return {
        name: tensor.detach().cpu().squeeze(-1).numpy()
        for name, tensor in distribution.items()
    }


def summarize_values(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "max": float(np.max(values)),
    }


def summarize_gdaf_weight_distribution(weight_batches):
    summary = {}
    for name in ("text", "acoustic", "visual"):
        batches = weight_batches.get(name, [])
        if not batches:
            continue
        summary[name] = summarize_values(np.concatenate(batches))
    return summary or None


def summarize_gdaf_weight_distribution_by_class(class_weight_batches):
    summary = {}
    for label in sorted(class_weight_batches):
        label_summary = {}
        for name in ("text", "acoustic", "visual"):
            values = class_weight_batches[label].get(name, [])
            if values:
                label_summary[name] = summarize_values(values)
        if label_summary:
            summary[str(label)] = label_summary
    return summary or None


def print_gdaf_weight_distribution(summary):
    if not summary:
        print("Final test DLSR-AF weight distribution: unavailable")
        return
    print("Final test DLSR-AF weight distribution:")
    print("values are alpha weights aggregated over all final test samples and latents")
    for name in ("text", "acoustic", "visual"):
        stats = summary.get(name)
        if not stats:
            continue
        print(
            "  {name}: mean={mean:.6f}, std={std:.6f}, min={min:.6f}, "
            "p25={p25:.6f}, median={median:.6f}, p75={p75:.6f}, "
            "max={max:.6f}, count={count}".format(name=name, **stats)
        )


def print_gdaf_weight_distribution_by_class(summary, label_names):
    if not summary:
        print("Final test DLSR-AF weight distribution by true class: unavailable")
        return
    print("Final test DLSR-AF weight distribution by true class:")
    print("values are per-sample alpha means over latents")
    for label in range(args.num_labels):
        class_summary = summary.get(str(label))
        if not class_summary:
            continue
        name = label_names[label] if label < len(label_names) else str(label)
        parts = []
        count = 0
        for modality in ("text", "acoustic", "visual"):
            stats = class_summary.get(modality)
            if stats:
                parts.append(
                    "{modality}={mean:.6f}+/-{std:.6f}".format(
                        modality=modality,
                        mean=stats["mean"],
                        std=stats["std"],
                    )
                )
                count = max(count, stats["count"])
        print(f"  {label:2d} {name}: " + ", ".join(parts) + f", samples={count}")


def test_epoch(model: nn.Module, test_dataloader: DataLoader, collect_gdaf_weights=False):
    model.eval()
    preds = []
    labels = []
    confidences = []
    gdaf_weight_batches = {"text": [], "acoustic": [], "visual": []}
    gdaf_class_weight_batches = defaultdict(lambda: {"text": [], "acoustic": [], "visual": []})

    with torch.no_grad():
        for batch in tqdm(test_dataloader):
            batch = tuple(t.to(DEVICE) for t in batch)

            input_ids, visual, acoustic, input_mask, segment_ids, label_ids = batch
            visual = torch.squeeze(visual, 1)
            acoustic = torch.squeeze(acoustic, 1)
            model_outputs = model.test(
                input_ids,
                visual,
                acoustic,
                token_type_ids=segment_ids,
                attention_mask=input_mask,
                labels=None,
            )

            logits, h, _ = unpack_model_outputs(model_outputs)

            probabilities = torch.softmax(logits, dim=1)
            batch_confidences, batch_preds = torch.max(probabilities, dim=1)
            preds.extend(batch_preds.detach().cpu().numpy().tolist())
            confidences.extend(batch_confidences.detach().cpu().numpy().tolist())
            labels.extend(label_ids.view(-1).detach().cpu().numpy().tolist())
            if collect_gdaf_weights:
                batch_weights = get_last_gdaf_weight_distribution(model)
                if batch_weights is not None:
                    batch_labels = label_ids.view(-1).detach().cpu().numpy()
                    for name, values in batch_weights.items():
                        gdaf_weight_batches[name].append(values.reshape(-1))
                        sample_values = values.reshape(values.shape[0], -1).mean(axis=1)
                        for label, value in zip(batch_labels, sample_values):
                            gdaf_class_weight_batches[int(label)][name].append(float(value))

    preds = np.array(preds)
    labels = np.array(labels)
    confidences = np.array(confidences)
    gdaf_weight_distribution = (
        summarize_gdaf_weight_distribution(gdaf_weight_batches)
        if collect_gdaf_weights
        else None
    )
    gdaf_weight_distribution_by_class = (
        summarize_gdaf_weight_distribution_by_class(gdaf_class_weight_batches)
        if collect_gdaf_weights
        else None
    )

    return (
        preds,
        labels,
        confidences,
        gdaf_weight_distribution,
        gdaf_weight_distribution_by_class,
    )


def build_eval_metrics(preds, labels, loss=None, prefix=""):
    names = [
        "acc", "f1", "p", "r", "wf1", "wp", "wr",
        "macro_f1", "macro_precision", "macro_recall",
        "weighted_f1", "weighted_precision", "weighted_recall",
    ]
    values = {
        "acc": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average='macro', zero_division=0),
        "p": precision_score(labels, preds, average='macro', zero_division=0),
        "r": recall_score(labels, preds, average='macro', zero_division=0),
        "wf1": f1_score(labels, preds, average='weighted', zero_division=0),
        "wp": precision_score(labels, preds, average='weighted', zero_division=0),
        "wr": recall_score(labels, preds, average='weighted', zero_division=0),
        "macro_f1": f1_score(labels, preds, average='macro', zero_division=0),
        "macro_precision": precision_score(labels, preds, average='macro', zero_division=0),
        "macro_recall": recall_score(labels, preds, average='macro', zero_division=0),
        "weighted_f1": f1_score(labels, preds, average='weighted', zero_division=0),
        "weighted_precision": precision_score(labels, preds, average='weighted', zero_division=0),
        "weighted_recall": recall_score(labels, preds, average='weighted', zero_division=0),
    }
    if loss is not None:
        values["loss"] = loss
        names.insert(0, "loss")
    if prefix:
        return {prefix + name: float(values[name]) for name in names}
    return {name: float(values[name]) for name in names}


def test_score_model(
        model: nn.Module,
        test_dataloader: DataLoader,
        use_zero=False,
        collect_gdaf_weights=False,
):
    (
        test_preds,
        test_truth,
        test_confidences,
        gdaf_weight_distribution,
        gdaf_weight_distribution_by_class,
    ) = test_epoch(
        model,
        test_dataloader,
        collect_gdaf_weights=collect_gdaf_weights,
    )
    return (
        build_eval_metrics(test_preds, test_truth, prefix="test_"),
        test_preds,
        test_truth,
        test_confidences,
        gdaf_weight_distribution,
        gdaf_weight_distribution_by_class,
    )


def build_test_confusion_matrix(test_preds, test_labels):
    labels = list(range(args.num_labels))
    return confusion_matrix(test_labels, test_preds, labels=labels)


def print_label_legend(label_names):
    print("Label names:")
    print(", ".join(f"{label}={name}" for label, name in enumerate(label_names)))


def print_test_confusion_matrix(matrix, label_names):
    print("Final test confusion matrix:")
    print("rows=true labels, columns=predicted labels")
    print_label_legend(label_names)
    header = "true\\pred " + " ".join(f"{label:5d}" for label in range(args.num_labels))
    print(header)
    for label, row in enumerate(matrix):
        print(f"{label:9d} " + " ".join(f"{int(value):5d}" for value in row))


def load_label_names():
    names = args.label_order
    if names is None or len(names) != args.num_labels:
        return [str(label) for label in range(args.num_labels)]
    return list(names)


def normalize_confusion_matrix(matrix):
    row_sums = matrix.sum(axis=1, keepdims=True)
    return np.divide(
        matrix.astype(np.float64),
        row_sums,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_sums != 0,
    )


def print_normalized_test_confusion_matrix(matrix, label_names):
    print("Final normalized test confusion matrix:")
    print("rows=true labels, columns=predicted labels")
    print_label_legend(label_names)
    header = "true\\pred " + " ".join(f"{label:7d}" for label in range(args.num_labels))
    print(header)
    for label, row in enumerate(matrix):
        print(f"{label:9d} " + " ".join(f"{float(value):7.4f}" for value in row))


def write_test_predictions_csv(
        csv_path,
        test_preds,
        test_labels,
        test_confidences,
        label_names,
):
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "sample_index",
            "true_label",
            "true_class",
            "pred_label",
            "pred_class",
            "confidence",
            "correct",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, (true_label, pred_label, confidence) in enumerate(
                zip(test_labels, test_preds, test_confidences)
        ):
            true_label = int(true_label)
            pred_label = int(pred_label)
            writer.writerow(
                {
                    "sample_index": index,
                    "true_label": true_label,
                    "true_class": label_names[true_label],
                    "pred_label": pred_label,
                    "pred_class": label_names[pred_label],
                    "confidence": float(confidence),
                    "correct": int(true_label == pred_label),
                }
            )


def build_metrics(
        epoch,
        train_loss,
        train_ce_loss,
        train_prototype_loss,
        train_aux_loss,
        valid_metrics,
):
    metrics = {
        "epoch": int(epoch),
        "train_loss": float(train_loss),
        "train_ce_loss": float(train_ce_loss),
        "train_prototype_loss": float(train_prototype_loss),
        "train_aux_loss": float(train_aux_loss),
    }
    metrics.update(valid_metrics)
    return metrics


def metric_improved(current_metrics, best_metrics):
    if best_metrics is None:
        return True
    metric = args.best_metric
    if metric in ["valid_loss"]:
        return current_metrics[metric] < best_metrics[metric]
    return current_metrics[metric] > best_metrics[metric]


def checkpoint_path(suffix=None):
    filename = f"state_dict_{args.dataset}.pt"
    if suffix:
        filename = f"state_dict_{args.dataset}_{suffix}.pt"
    return os.path.join(args.save_path, filename)


def save_checkpoint(model, suffix=None):
    if args.save_strategy == "none":
        return None
    os.makedirs(args.save_path, exist_ok=True)
    save_path = checkpoint_path(suffix)
    torch.save(model.state_dict(), save_path)
    print(f"Saved model at {save_path}!")
    return save_path


def write_final_test_csv(csv_path, metrics):
    row = dict(metrics)
    row["config_json"] = json.dumps(serializable_config(), sort_keys=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def serializable_config():
    config = {}
    for key, value in vars(args).items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            config[key] = value
        elif isinstance(value, (list, tuple)):
            config[key] = list(value)
        else:
            config[key] = str(value)
    return config


def print_config():
    print("Training config:")
    for key, value in sorted(serializable_config().items()):
        print(f"  {key}: {value}")


def train(
        model,
        train_dataloader,
        validation_dataloader,
        test_data_loader
):
    training_start_time = time.time()
    if args.record_training_efficiency and DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)
    best_metrics = None
    best_state_dict = None
    epochs = []
    epochs_since_improvement = 0
    stopped_early = False
    os.makedirs(args.log_dir, exist_ok=True)
    loss_tag = "_cbproto" if args.prototype_loss_weight > 0 else ""
    run_name = "dlsr_{}{}_seed{}_{}".format(
        args.dataset,
        loss_tag,
        args.seed,
        time.strftime("%Y%m%d_%H%M%S"),
    )
    final_test_csv_path = os.path.join(args.log_dir, run_name + "_test.csv")
    test_predictions_csv_path = os.path.join(
        args.log_dir,
        run_name + "_test_predictions.csv",
    )
    json_log_path = os.path.join(args.log_dir, run_name + ".json")
    print(f"Epoch log: {json_log_path}")
    print(f"Final test csv: {final_test_csv_path}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    accumulation_steps = max(args.gradient_accumulation_step, 1)
    steps_per_epoch = max(
        (len(train_dataloader) + accumulation_steps - 1) // accumulation_steps,
        1,
    )
    total_steps = max(steps_per_epoch * int(args.n_epochs), 1)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(
        f"Optimizer: torch.optim.AdamW, total_steps={total_steps}, "
        f"warmup_steps={warmup_steps}"
    )

    for epoch_i in range(int(args.n_epochs)):
        (
            train_loss,
            train_ce_loss,
            train_prototype_loss,
            train_aux_loss,
            train_mm_embeddings,
            train_labels,
        ) = train_epoch(
            model,
            train_dataloader,
            optimizer,
            scheduler,
        )
        valid_metrics = eval_epoch(model, validation_dataloader)

        print(
            "epoch:{}, train_loss:{:.4f}, ce_loss:{:.4f}, "
            "prototype_loss:{:.4f}, aux_loss:{:.4f}, valid_loss:{:.4f}".format(
                epoch_i,
                train_loss,
                train_ce_loss,
                train_prototype_loss,
                train_aux_loss,
                valid_metrics["valid_loss"],
            )
        )

        print(
            "valid acc:{:.4f}, f1:{:.4f}, p:{:.4f}, r:{:.4f}, wf1:{:.4f}, wp:{:.4f}, wr:{:.4f}".format(
                valid_metrics["valid_acc"], valid_metrics["valid_f1"],
                valid_metrics["valid_p"], valid_metrics["valid_r"],
                valid_metrics["valid_wf1"], valid_metrics["valid_wp"],
                valid_metrics["valid_wr"]
            )
        )
        current_metrics = build_metrics(
            epoch_i,
            train_loss,
            train_ce_loss,
            train_prototype_loss,
            train_aux_loss,
            valid_metrics,
        )
        is_best = metric_improved(current_metrics, best_metrics)
        current_metrics["is_best"] = bool(is_best)
        epochs.append(current_metrics)

        if args.save_strategy == "all":
            save_checkpoint(model, suffix=f"epoch_{epoch_i}")
            save_checkpoint(model)
        elif args.save_strategy == "last":
            save_checkpoint(model)
        elif args.save_strategy == "best" and is_best:
            save_checkpoint(model)

        if is_best:
            best_metrics = current_metrics
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        print("best by {}: {}".format(args.best_metric, best_metrics))
        if args.early_stop_patience > 0 and epochs_since_improvement >= args.early_stop_patience:
            stopped_early = True
            print(
                "Early stopping at epoch {}: {} did not improve for {} epochs.".format(
                    epoch_i, args.best_metric, args.early_stop_patience
                )
            )
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    (
        test_metrics,
        test_preds,
        test_labels,
        test_confidences,
        test_gdaf_weight_distribution,
        test_gdaf_weight_distribution_by_class,
    ) = test_score_model(
        model,
        test_data_loader,
        collect_gdaf_weights=args.print_gdaf_weight_distribution,
    )
    label_names = load_label_names()
    test_confusion = build_test_confusion_matrix(test_preds, test_labels)
    if args.print_test_confusion_matrix:
        print_test_confusion_matrix(test_confusion, label_names)
    normalized_test_confusion = None
    if args.print_normalized_test_confusion_matrix:
        normalized_test_confusion = normalize_confusion_matrix(test_confusion)
        print_normalized_test_confusion_matrix(
            normalized_test_confusion,
            label_names,
        )

    if args.print_gdaf_weight_distribution:
        print_gdaf_weight_distribution(test_gdaf_weight_distribution)
        print_gdaf_weight_distribution_by_class(
            test_gdaf_weight_distribution_by_class,
            label_names,
        )

    test_classification_report = None
    if args.print_test_classification_report:
        report_labels = list(range(args.num_labels))
        print("Final test per-class classification report:")
        print(
            classification_report(
                test_labels,
                test_preds,
                labels=report_labels,
                target_names=label_names,
                digits=4,
                zero_division=0,
            )
        )
        test_classification_report = classification_report(
            test_labels,
            test_preds,
            labels=report_labels,
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        )

    saved_test_predictions_csv = None
    if args.save_test_predictions:
        write_test_predictions_csv(
            test_predictions_csv_path,
            test_preds,
            test_labels,
            test_confidences,
            label_names,
        )
        saved_test_predictions_csv = test_predictions_csv_path
        print(f"Final test predictions saved at {test_predictions_csv_path}")

    training_efficiency = None
    if args.record_training_efficiency:
        training_efficiency = {
            "total_seconds": float(time.time() - training_start_time),
            "trainable_parameters": int(
                sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
            ),
            "total_parameters": int(
                sum(parameter.numel() for parameter in model.parameters())
            ),
            "peak_cuda_memory_mb": (
                float(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2))
                if DEVICE.type == "cuda"
                else None
            ),
        }
        print(f"Training efficiency: {training_efficiency}")
    final_metrics = dict(best_metrics) if best_metrics is not None else {}
    final_metrics.update(test_metrics)
    write_final_test_csv(final_test_csv_path, final_metrics)

    summary = {
        "dataset": args.dataset,
        "config": serializable_config(),
        "best_metric": args.best_metric,
        "early_stop_patience": args.early_stop_patience,
        "stopped_early": stopped_early,
        "epochs_ran": len(epochs),
        "save_strategy": args.save_strategy,
        "epochs": epochs,
        "best_validation": best_metrics,
        "final_test": test_metrics,
        "test_confusion_matrix": test_confusion.tolist(),
        "normalized_test_confusion_matrix": (
            normalized_test_confusion.tolist()
            if normalized_test_confusion is not None
            else None
        ),
        "test_classification_report": test_classification_report,
        "test_gdaf_weight_distribution": test_gdaf_weight_distribution,
        "test_gdaf_weight_distribution_by_class": test_gdaf_weight_distribution_by_class,
        "test_predictions_csv": saved_test_predictions_csv,
        "training_efficiency": training_efficiency,
        "final": final_metrics,
        "test_csv": final_test_csv_path,
        "checkpoint": None if args.save_strategy == "none" else checkpoint_path(),
    }
    with open(json_log_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Epoch metrics saved at {json_log_path}")
    print(f"Final test metrics saved at {final_test_csv_path}")
    if test_metrics:
        print(
            "final test acc:{test_acc:.4f}, f1:{test_f1:.4f}, p:{test_p:.4f}, r:{test_r:.4f}, "
            "wf1:{test_wf1:.4f}, wp:{test_wp:.4f}, wr:{test_wr:.4f}".format(**test_metrics)
        )


def main(argv=None):
    configure(argv)
    set_random_seed(args.seed)
    print_config()
    start_time = time.time()

    (
        train_data_loader,
        dev_data_loader,
        test_data_loader,
        num_train_optimization_steps,
    ) = set_up_data_loader()

    model = prep_for_training(
        num_train_optimization_steps)  #

    train(
        model,
        train_data_loader,
        dev_data_loader,
        test_data_loader
    )
    print(f"Run completed in {time.time() - start_time:.2f} seconds.")


if __name__ == "__main__":
    main()
