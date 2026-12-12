import argparse
import json
import os
import pickle
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from scapy.error import Scapy_Exception
from scapy.utils import PcapReader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from fine_tuning.finetune_signed_lengths import SEQ_LENGTH, build_length_vocab
from preprocess.signed_length_dataset import signed_packet_lengths
from uer.utils.constants import CLS_TOKEN, MASK_TOKEN, PAD_ID, SEP_TOKEN


def capture_entries(folder):
    children = []
    captures = []
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                children.append(entry.path)
            elif entry.name.lower().endswith((".pcap", ".pcapng")):
                captures.append((entry.path, entry.inode()))
    yield from sorted(captures)
    for child in sorted(children):
        yield from capture_entries(child)


def sample_pcaps(root, cap, seed):
    rng = random.Random(seed)
    selected = []
    counts = {}
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        entries = list(capture_entries(folder))
        picked = rng.sample(entries, cap) if len(entries) > cap else entries
        counts[folder.name] = {"available": len(entries), "sampled": len(picked)}
        # Read nearby files together and shuffle the extracted examples before training.
        selected.extend(path for path, _ in sorted(picked, key=lambda item: item[1]))
    return selected, counts


def extract_sequence(path):
    try:
        with PcapReader(path) as packets:
            lengths = signed_packet_lengths(packets, "ip")
    except (OSError, Scapy_Exception, ValueError):
        return None
    return (lengths or [])[:SEQ_LENGTH - 2]


def write_corpus(paths, corpus, workers):
    counts = Counter()
    observed = set()
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool, corpus.open("w", encoding="utf-8") as out:
        lengths = pool.map(extract_sequence, paths, chunksize=128)
        for count, sequence in enumerate(lengths, 1):
            if sequence is None:
                counts["unreadable"] += 1
            elif len(sequence) < 2:
                counts["fewer_than_two_packets"] += 1
            else:
                out.write(" ".join(map(str, sequence)) + "\n")
                observed.update(map(abs, sequence))
                counts["sequences"] += 1
                counts["packet_length_tokens"] += len(sequence)
            if count % 50000 == 0 or count == len(paths):
                print(tqdm.format_meter(count, len(paths), time.perf_counter() - started,
                                        prefix="Read PCAPs", unit="flow"), flush=True)
    return counts, observed


def build_pretraining_vocab(observed):
    # Preserve the existing USTC input IDs and cover larger values from the pretraining corpus.
    vocab = build_length_vocab(10260)
    for size in sorted(observed):
        if str(size) not in vocab:
            vocab[str(size)] = len(vocab)
            vocab[str(-size)] = len(vocab)
    for token in ("[UNK]", MASK_TOKEN):
        vocab[token] = len(vocab)
    return vocab


def write_instances(corpus, target, vocab):
    with corpus.open(encoding="utf-8") as source, target.open("wb") as dataset:
        for line in source:
            src = [vocab[CLS_TOKEN]] + [vocab[token] for token in line.split()] + [vocab[SEP_TOKEN]]
            valid_positions = len(src)
            src.extend([PAD_ID] * (SEQ_LENGTH - valid_positions))
            # The UER MLM loader masks these unmasked instances on each read.
            pickle.dump((src, [valid_positions]), dataset, protocol=pickle.HIGHEST_PROTOCOL)


def shuffle_corpus(corpus, seed):
    lines = corpus.read_text(encoding="utf-8").splitlines(keepends=True)
    random.Random(seed).shuffle(lines)
    with corpus.open("w", encoding="utf-8") as stream:
        stream.writelines(lines)


def main():
    parser = argparse.ArgumentParser(description="Build UER MLM examples from signed IPv4 flow lengths.")
    parser.add_argument("--pcap_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "datasets/signed_length_pretrain")
    parser.add_argument("--max_flows_per_directory", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not args.pcap_root.is_dir() or min(args.max_flows_per_directory, args.workers) < 1:
        parser.error("Provide a PCAP directory and positive sample and worker counts.")
    if args.output_dir.exists():
        parser.error("Output directory already exists. Choose a new directory.")

    started = time.perf_counter()
    paths, folders = sample_pcaps(args.pcap_root, args.max_flows_per_directory, args.seed)
    print("Selected {} flows from {} directories (seed {}).".format(len(paths), len(folders), args.seed), flush=True)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".signed-length-pretrain-", dir=str(args.output_dir.parent)) as workspace:
        output = Path(workspace) / "dataset"
        output.mkdir()
        corpus = output / "corpus.txt"
        counts, observed = write_corpus(paths, corpus, args.workers)
        if not counts["sequences"]:
            raise ValueError("No flows contained at least two eligible packets.")
        shuffle_corpus(corpus, args.seed)
        vocab = build_pretraining_vocab(observed)
        with (output / "vocab.txt").open("w", encoding="utf-8") as stream:
            stream.write("\n".join(vocab) + "\n")
        print("Writing {} dynamic MLM examples.".format(counts["sequences"]), flush=True)
        write_instances(corpus, output / "dataset.pt", vocab)
        summary = {
            "pcap_root": str(args.pcap_root.resolve()), "seed": args.seed,
            "max_flows_per_directory": args.max_flows_per_directory, "sampled_flows": len(paths),
            "by_directory": folders, "minimum_packets": 2, "sequence_length": SEQ_LENGTH,
            "length_type": "signed_ipv4_total_length", "dynamic_masking": True,
            "counts": dict(counts), "observed_length_magnitudes": len(observed),
            "maximum_packet_length": max(observed), "vocabulary_size": len(vocab),
            "build_seconds": round(time.perf_counter() - started, 2),
        }
        with (output / "summary.json").open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")
        if args.output_dir.exists():
            raise FileExistsError(args.output_dir)
        output.rename(args.output_dir)
    print("Saved dataset, length vocabulary and corpus to {}.".format(args.output_dir.resolve()), flush=True)


if __name__ == "__main__":
    main()
