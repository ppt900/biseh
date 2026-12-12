import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from scapy.utils import PcapReader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from preprocess.finetune_dataset import pad_flow
from preprocess.signed_length_dataset import COLUMNS, flow_id_for_path, signed_packet_lengths
from utils.constants import MQTT_IoT_MAPPER


SPLITS = ("train", "val", "test")
PAIRED_COLUMNS = ("flow_id", "label", "text_a", "packet_lengths")


def read_splits(length_dir):
    splits = {}
    labels = {}
    for split in SPLITS:
        path = length_dir / (split + ".tsv")
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if not set(COLUMNS).issubset(reader.fieldnames or []):
                raise ValueError("Expected flow IDs, labels and IP lengths in {}".format(path))
            rows = list(reader)
        if not rows:
            raise ValueError("Empty split: {}".format(path))
        for row in rows:
            flow_id = row["flow_id"]
            if not flow_id or flow_id in labels:
                raise ValueError("Missing or duplicate flow ID in {}".format(path))
            labels[flow_id] = int(row["label"])
        splits[split] = rows
    return splits, labels


def find_pcap_paths(root, labels):
    paths = {}
    for name, label in MQTT_IoT_MAPPER.items():
        directory = root / name
        if not directory.is_dir():
            directory = root / (name + ".pcap")
        for path in directory.glob("*.pcap"):
            flow_id = flow_id_for_path(path, root)
            if flow_id not in labels or not path.is_file():
                continue
            if label != labels[flow_id]:
                raise ValueError("PCAP label differs from saved label for flow {}".format(flow_id))
            paths[flow_id] = path
    if len(paths) != len(labels):
        raise ValueError("Could not locate {} of {} reference PCAP files under {}".format(
            len(labels) - len(paths), len(labels), root))
    return paths


def extract_bytes(job):
    path, flow_id, stored_lengths = job
    with PcapReader(str(path)) as packets:
        lengths = signed_packet_lengths(packets, "ip")
    if lengths != [int(length) for length in stored_lengths.split()]:
        raise ValueError("IP lengths differ from the reference split for flow {}".format(flow_id))

    # pad_flow masks addresses and ports in the packets it reads.
    with PcapReader(str(path)) as packets:
        text_a, _ = pad_flow(packets, max_packet_num=3, packet_len=128)
    if not text_a:
        raise ValueError("No byte tokens extracted for flow {}".format(flow_id))
    return text_a


def main():
    parser = argparse.ArgumentParser(description="Add BERT4NID byte features to locked MQTT IP-length splits.")
    parser.add_argument("--split_session_folder", type=Path, required=True)
    parser.add_argument("--length_dir", type=Path, default=PROJECT_ROOT / "datasets/mqtt_ip_lengths")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "datasets/mqtt_paired")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive.")
    if args.output_dir.exists():
        parser.error("Output directory already exists. Choose a new directory.")

    splits, labels = read_splits(args.length_dir)
    paths = find_pcap_paths(args.split_session_folder, labels)
    print("Matched {} flows to reference PCAP files.".format(len(paths)), flush=True)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mqtt_paired-", dir=str(args.output_dir.parent)) as temporary:
        output = Path(temporary) / "dataset"
        output.mkdir()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for split, rows in splits.items():
                jobs = ((paths[row["flow_id"]], row["flow_id"], row["packet_lengths"]) for row in rows)
                with (output / (split + ".tsv")).open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle, delimiter="\t")
                    writer.writerow(PAIRED_COLUMNS)
                    for row, text_a in zip(rows, pool.map(extract_bytes, jobs, chunksize=32)):
                        writer.writerow((row["flow_id"], row["label"], text_a, row["packet_lengths"]))
                print("{}: {} paired flows".format(split, len(rows)), flush=True)
        output.rename(args.output_dir)
    print("Paired splits written to {}".format(args.output_dir.resolve()))


if __name__ == "__main__":
    main()
