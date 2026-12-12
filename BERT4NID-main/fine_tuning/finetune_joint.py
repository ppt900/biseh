import argparse
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from fine_tuning.finetune import (
    batch_loader,
    build_optimizer,
    evaluate,
    load_or_initialize_parameters,
    read_dataset as read_byte_dataset,
    train_model,
)
from fine_tuning.finetune_signed_lengths import (
    MAX_IPV4_LENGTH,
    SEQ_LENGTH,
    build_length_vocab,
    read_dataset as read_length_dataset,
)
from fine_tuning.length_gated_fusion import LengthGatedFusion
from uer.encoders import str2encoder
from uer.layers import str2embedding
from uer.model_saver import save_model
from uer.opts import model_opts, optimization_opts, training_opts
from uer.utils.config import load_hyperparam
from uer.utils.seed import set_seed
from uer.utils.tokenizers import BertTokenizer


RESIDUAL_LENGTH_WEIGHT = 0.1


class JointClassifier(nn.Module):
    def __init__(self, args, length_vocab_size):
        super().__init__()
        embedding = str2embedding[args.embedding]
        encoder = str2encoder[args.encoder]
        self.fusion = args.fusion
        self.byte_embedding = embedding(args, len(args.tokenizer.vocab))
        self.byte_encoder = encoder(args)
        if self.fusion != "byte_only":
            self.length_embedding = embedding(args, length_vocab_size)
            self.length_encoder = encoder(args)
        if self.fusion == "residual":
            self.length_projection = nn.Linear(args.hidden_size, args.hidden_size, bias=False)
        elif self.fusion == "length_gated":
            self.length_fusion = LengthGatedFusion(args.hidden_size)
        fused_size = 2 * args.hidden_size if self.fusion == "concat" else args.hidden_size
        self.output_layer_1 = nn.Linear(fused_size, args.hidden_size)
        self.output_layer_2 = nn.Linear(args.hidden_size, args.labels_num)

    def forward(self, src, tgt, seg, soft_tgt=None):
        # The modality dimension is byte tokens followed by signed IP lengths.
        byte_ids, length_ids = src.unbind(dim=1)
        byte_seg, length_seg = seg.unbind(dim=1)
        byte_cls = self.byte_encoder(self.byte_embedding(byte_ids, byte_seg), byte_seg)[:, 0, :]
        combined = byte_cls
        if self.fusion != "byte_only":
            length_hidden = self.length_encoder(self.length_embedding(length_ids, length_seg), length_seg)
            if self.fusion == "length_gated":
                # The active prefix is [CLS], packet tokens, then [SEP].
                positions = torch.arange(length_seg.size(1), device=length_seg.device)
                sep_position = length_seg.ne(0).sum(dim=1, keepdim=True) - 1
                packet_mask = (positions > 0) & (positions < sep_position)
                combined = self.length_fusion(byte_cls, length_hidden, packet_mask)
            elif self.fusion == "concat":
                combined = torch.cat((byte_cls, length_hidden[:, 0, :]), dim=-1)
            else:
                direction = F.normalize(self.length_projection(length_hidden[:, 0, :]), dim=-1, eps=1e-6)
                length_update = direction * byte_cls.norm(dim=-1, keepdim=True)
                combined = byte_cls + RESIDUAL_LENGTH_WEIGHT * length_update
        logits = self.output_layer_2(torch.tanh(self.output_layer_1(combined)))
        loss = F.cross_entropy(logits, tgt.view(-1)) if tgt is not None else None
        return loss, logits


def read_paired_dataset(args, path, length_vocab, seen_flows=None):
    byte_rows = read_byte_dataset(args, path)
    length_rows = read_length_dataset(path, length_vocab, seen_flows)
    if len(byte_rows) != len(length_rows):
        raise ValueError("Byte and length row counts differ in {}".format(path))

    dataset = []
    for index, ((byte_ids, label, byte_seg), (length_ids, length_label, length_seg)) in enumerate(
            zip(byte_rows, length_rows), start=2):
        if label != length_label:
            raise ValueError("Byte and length labels differ in {} at row {}".format(path, index))
        dataset.append(((byte_ids, length_ids), label, (byte_seg, length_seg)))
    return dataset


def main():
    parser = argparse.ArgumentParser(description="Train BERT4NID jointly on bytes and signed IP packet lengths.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--train_path", type=Path, required=True)
    parser.add_argument("--val_path", type=Path, required=True)
    parser.add_argument("--test_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--vocab_path", type=Path, default=PROJECT_ROOT / "vocab/vocab.txt")
    parser.add_argument("--config_path", type=Path, default=PROJECT_ROOT / "configs/bert/medium_config.json")
    parser.add_argument("--max_packet_length", type=int, default=1500)
    parser.add_argument("--fusion", choices=["concat", "residual", "byte_only", "length_gated"], default="concat",
                        help="Choose CLS concatenation, fixed length residual, byte-only, or gated length modulation.")
    model_opts(parser)
    optimization_opts(parser)
    training_opts(parser)
    parser.set_defaults(seq_length=SEQ_LENGTH, epochs_num=20, batch_size=128, seed=0)
    args = load_hyperparam(parser.parse_args())
    args.soft_targets = False
    args.spm_model_path = None
    args.pretrained_model_path = None
    if args.seq_length != SEQ_LENGTH or args.max_seq_length < SEQ_LENGTH:
        parser.error("Each branch requires {} token positions and sufficient position embeddings.".format(
            SEQ_LENGTH))
    if not 1 <= args.max_packet_length <= MAX_IPV4_LENGTH:
        parser.error("max_packet_length must be a valid positive IPv4 length.")
    if min(args.epochs_num, args.batch_size, args.report_steps) < 1:
        parser.error("epochs_num, batch_size and report_steps must be positive.")

    output_dir = args.output_dir.resolve()
    checkpoint = output_dir / "model.bin"
    if checkpoint.exists():
        parser.error("A model already exists. Choose a new output directory.")

    run_started = time.perf_counter()
    print("Run started: {}".format(datetime.now().astimezone().isoformat(timespec="seconds")), flush=True)
    set_seed(args.seed)
    args.tokenizer = BertTokenizer(args)
    length_vocab = build_length_vocab(args.max_packet_length)
    # The legacy MQTT splits contain repeated captures. Preserve every input row.
    trainset = read_paired_dataset(args, args.train_path, length_vocab)
    valset = read_paired_dataset(args, args.val_path, length_vocab)
    testset = read_paired_dataset(args, args.test_path, length_vocab)
    labels = {sample[1] for sample in trainset}
    args.labels_num = len(labels)
    if labels != set(range(args.labels_num)) or any(
            sample[1] not in labels for split in (valset, testset) for sample in split):
        raise ValueError("Expected contiguous training labels covering validation and test labels.")

    output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(output_dir)  # The shared evaluator writes the test confusion matrix here.
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model = JointClassifier(args, len(length_vocab))
    load_or_initialize_parameters(args, model)
    if args.fusion == "length_gated":
        model.length_fusion.init_identity()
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
    args.model = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model

    print("Device: {} ({} visible GPUs), seed: {}".format(args.device, torch.cuda.device_count(), args.seed))
    print("Encoder config from scratch: {} layers, hidden size {}, {} heads, {} positions per branch".format(
        args.layers_num, args.hidden_size, args.heads_num, SEQ_LENGTH))
    print("Fusion: {}{}; byte vocabulary size: {}".format(
        args.fusion, " (length weight: {})".format(RESIDUAL_LENGTH_WEIGHT) if args.fusion == "residual" else "",
        len(args.tokenizer.vocab)))
    if args.fusion != "byte_only":
        print("Packet length vocabulary size: {}".format(len(length_vocab)))
    print("Train/validation/test flows: {}/{}/{}; batch size {}; epochs {}; learning rate {}".format(
        len(trainset), len(valset), len(testset), args.batch_size, args.epochs_num, args.learning_rate))

    best_val_accuracy = float("-inf")
    best_epoch = 0
    print("Start training.", flush=True)
    training_started = time.perf_counter()
    interactive = sys.stdout.isatty()
    with tqdm(total=args.epochs_num, desc="Training", unit="epoch", file=sys.stdout,
              disable=not interactive) as progress:
        for epoch in range(1, args.epochs_num + 1):
            epoch_started = time.perf_counter()
            args.model.train()
            loss_total = 0.0
            loss_steps = 0
            batches = batch_loader(args.batch_size, src, tgt, seg)
            for step, (src_batch, tgt_batch, seg_batch, _) in enumerate(batches, start=1):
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
            accuracy, _, _, _ = evaluate(args, valset, print_confusion_matrix=False)
            if accuracy > best_val_accuracy:
                best_val_accuracy = accuracy
                best_epoch = epoch
                save_model(args.model, checkpoint)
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
    model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))
    print("Best validation accuracy: {:.4f} (epoch {}).".format(best_val_accuracy, best_epoch))
    print("Test set evaluation.")
    evaluate(args, testset)
    print("Test time (including checkpoint reload): {}".format(
        tqdm.format_interval(time.perf_counter() - test_started)))
    print("Run finished: {}".format(datetime.now().astimezone().isoformat(timespec="seconds")))
    print("Run total time: {}".format(tqdm.format_interval(time.perf_counter() - run_started)), flush=True)


if __name__ == "__main__":
    main()
