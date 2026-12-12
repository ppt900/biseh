import argparse
import csv
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from fine_tuning.finetune import (
    Classifier,
    batch_loader,
    build_optimizer,
    evaluate,
    load_or_initialize_parameters,
    train_model,
)
from uer.model_saver import save_model
from uer.opts import model_opts, optimization_opts, training_opts
from uer.utils.config import load_hyperparam
from uer.utils.constants import CLS_TOKEN, PAD_ID, SEP_TOKEN
from uer.utils.seed import set_seed
from uer.utils.vocab import Vocab


SEQ_LENGTH = 128  # Includes CLS and SEP.
MAX_IPV4_LENGTH = 65535


def build_length_vocab(max_packet_length):
    vocab = {"[PAD]": PAD_ID, CLS_TOKEN: 1}
    for length in range(1, max_packet_length + 1):
        vocab[str(length)] = len(vocab)
        vocab[str(-length)] = len(vocab)
    vocab[SEP_TOKEN] = len(vocab)
    return vocab


def load_pretrained_backbone(model, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for name in ("embedding", "encoder"):
        prefix = name + "."
        weights = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
        getattr(model, name).load_state_dict(weights, strict=True)


def read_dataset(path, vocab, seen_flows=None):
    dataset = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"flow_id", "label", "packet_lengths"}.issubset(reader.fieldnames or []):
            raise ValueError("Expected a signed-length dataset in {}".format(path))
        for row in reader:
            flow_id = row["flow_id"]
            if not flow_id:
                raise ValueError("Missing flow ID in {} at row {}".format(path, reader.line_num))
            if seen_flows is not None:
                if flow_id in seen_flows:
                    raise ValueError("Duplicate flow ID in {} at row {}".format(path, reader.line_num))
                seen_flows.add(flow_id)
            lengths = row["packet_lengths"].split()[:SEQ_LENGTH - 2]
            try:
                src = [vocab[CLS_TOKEN]] + [vocab[length] for length in lengths] + [vocab[SEP_TOKEN]]
            except KeyError as exc:
                raise ValueError("Length outside the configured vocabulary in {} at row {}".format(
                    path, reader.line_num)) from exc
            padding = SEQ_LENGTH - len(src)
            seg = [1] * len(src) + [0] * padding
            src += [PAD_ID] * padding
            dataset.append((src, int(row["label"]), seg))
    if not dataset:
        raise ValueError("No flows found in {}".format(path))
    return dataset


def main():
    parser = argparse.ArgumentParser(description="Train BERT4NID on signed packet lengths.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--train_path", type=Path, required=True)
    parser.add_argument("--val_path", type=Path, required=True)
    parser.add_argument("--test_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--config_path", type=Path, default=PROJECT_ROOT / "configs/bert/medium_config.json")
    parser.add_argument("--max_packet_length", "--max_payload_length", type=int, default=MAX_IPV4_LENGTH,
                        help="Largest signed length when generating a vocabulary.")
    parser.add_argument("--length_vocab_path", type=Path,
                        help="Use this length vocabulary with its original token IDs.")
    parser.add_argument("--pretrained_length_model_path", type=Path,
                        help="Initialize embedding and encoder from a signed-length MLM checkpoint.")
    parser.add_argument("--allow_duplicate_flows", action="store_true",
                        help="Keep every row in a fixed legacy train, validation and test split.")
    model_opts(parser)
    optimization_opts(parser)
    training_opts(parser)
    parser.set_defaults(seq_length=SEQ_LENGTH, epochs_num=10, batch_size=128, seed=0,
                        pretrained_model_path=None, pooling="first", soft_targets=False, soft_alpha=0.5)
    args = load_hyperparam(parser.parse_args())
    if args.seq_length != SEQ_LENGTH or args.max_seq_length < SEQ_LENGTH:
        parser.error("This input requires exactly {} token positions and sufficient position embeddings.".format(
            SEQ_LENGTH))
    if not 1 <= args.max_packet_length <= MAX_IPV4_LENGTH:
        parser.error("max_packet_length must be a valid positive IPv4 length.")
    if min(args.epochs_num, args.batch_size, args.report_steps) < 1:
        parser.error("epochs_num, batch_size and report_steps must be positive.")
    if args.pretrained_length_model_path is not None:
        if args.length_vocab_path is None:
            parser.error("Specify the vocabulary paired with the pretrained length checkpoint.")
        args.pretrained_length_model_path = args.pretrained_length_model_path.resolve()
        if not args.pretrained_length_model_path.is_file():
            parser.error("The pretrained length checkpoint does not exist.")

    output_dir = args.output_dir.resolve()
    output_model_path = output_dir / "model.bin"
    if output_model_path.exists():
        parser.error("A model already exists. Choose a new output directory.")

    run_started = time.perf_counter()
    print("Run started: {}".format(datetime.now().astimezone().isoformat(timespec="seconds")), flush=True)
    set_seed(args.seed)
    if args.length_vocab_path is None:
        vocab = build_length_vocab(args.max_packet_length)
    else:
        loaded_vocab = Vocab()
        loaded_vocab.load(args.length_vocab_path, is_quiet=True)
        vocab = loaded_vocab.w2i
        if len(vocab) != len(loaded_vocab) or vocab.get("[PAD]") != PAD_ID or not {CLS_TOKEN, SEP_TOKEN} <= vocab.keys():
            parser.error("The length vocabulary must have unique tokens, PAD at ID 0, CLS and SEP.")
        print("Length vocabulary: {}".format(args.length_vocab_path.resolve()), flush=True)
    args.tokenizer = SimpleNamespace(vocab=vocab)
    seen_flows = None if args.allow_duplicate_flows else set()
    trainset = read_dataset(args.train_path, vocab, seen_flows)
    valset = read_dataset(args.val_path, vocab, seen_flows)
    testset = read_dataset(args.test_path, vocab, seen_flows)
    labels = {sample[1] for sample in trainset}
    args.labels_num = len(labels)
    if labels != set(range(args.labels_num)) or any(
            sample[1] not in labels for split in (valset, testset) for sample in split):
        raise ValueError("Expected contiguous training labels covering validation and test labels.")

    output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(output_dir)  # The existing evaluator writes its confusion matrix here.
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model = Classifier(args)
    load_or_initialize_parameters(args, model)
    if args.pretrained_length_model_path is not None:
        load_pretrained_backbone(model, args.pretrained_length_model_path)
        print("Length backbone initialized from {}".format(args.pretrained_length_model_path), flush=True)
    else:
        print("Length backbone initialized randomly.", flush=True)
    model = model.to(args.device)

    random.shuffle(trainset)
    src, tgt, seg = (torch.LongTensor(values) for values in zip(*trainset))
    steps_per_epoch = math.ceil(len(trainset) / args.batch_size)
    args.train_steps = steps_per_epoch * args.epochs_num
    optimizer, scheduler = build_optimizer(args, model)
    if args.fp16:
        from apex import amp
        model, optimizer = amp.initialize(model, optimizer, opt_level=args.fp16_opt_level)
        args.amp = amp
    args.model = torch.nn.DataParallel(model) if torch.cuda.device_count() > 1 else model

    print("Device: {} ({} visible GPUs), seed: {}".format(args.device, torch.cuda.device_count(), args.seed))
    print("Config: {} layers, hidden size {}, {} attention heads, sequence length {}, vocab size {}".format(
        args.layers_num, args.hidden_size, args.heads_num, SEQ_LENGTH, len(vocab)))
    print("Train/validation/test flows: {}/{}/{}; batch size {}; epochs {}; learning rate {}".format(
        len(trainset), len(valset), len(testset), args.batch_size, args.epochs_num, args.learning_rate))

    best_val_accuracy = float("-inf")
    best_epoch = 0
    training_started = time.perf_counter()
    interactive = sys.stdout.isatty()
    with tqdm(total=args.epochs_num, desc="Training", unit="epoch", file=sys.stdout,
              disable=not interactive) as progress:
        for epoch in range(1, args.epochs_num + 1):
            epoch_started = time.perf_counter()
            args.model.train()
            loss_total = 0.0
            loss_steps = 0
            for step, (src_batch, tgt_batch, seg_batch, _) in enumerate(
                    batch_loader(args.batch_size, src, tgt, seg), start=1):
                loss = train_model(args, args.model, optimizer, scheduler, src_batch, tgt_batch, seg_batch)
                loss_total += loss.item()
                loss_steps += 1
                if step % args.report_steps == 0 or step == steps_per_epoch:
                    tqdm.write("Epoch id: {}, Training steps: {}/{}, Avg loss: {:.4f}".format(
                        epoch, step, steps_per_epoch, loss_total / loss_steps), file=sys.stdout)
                    sys.stdout.flush()
                    loss_total = 0.0
                    loss_steps = 0

            progress.clear()
            print("Validation set evaluation. Epoch {}.".format(epoch), flush=True)
            val_accuracy, _, _, _ = evaluate(args, valset, print_confusion_matrix=False)
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                best_epoch = epoch
                save_model(args.model, output_model_path)
            print("Epoch {}/{} completed in {} (including validation).".format(
                epoch, args.epochs_num, tqdm.format_interval(time.perf_counter() - epoch_started)), flush=True)
            if interactive:
                progress.update()
            else:
                print(tqdm.format_meter(epoch, args.epochs_num, time.perf_counter() - training_started,
                                        prefix="Training", unit="epoch"), flush=True)

    print("Training total time (including validation): {}".format(
        tqdm.format_interval(time.perf_counter() - training_started)))
    test_started = time.perf_counter()
    model.load_state_dict(torch.load(output_model_path, map_location=args.device, weights_only=True))
    print("Best validation accuracy: {:.4f} (epoch {}).".format(best_val_accuracy, best_epoch))
    print("Test set evaluation.")
    evaluate(args, testset)
    print("Test time (including checkpoint reload): {}".format(tqdm.format_interval(time.perf_counter() - test_started)))
    print("Run finished: {}".format(datetime.now().astimezone().isoformat(timespec="seconds")))
    print("Run total time: {}".format(tqdm.format_interval(time.perf_counter() - run_started)), flush=True)


if __name__ == "__main__":
    main()
