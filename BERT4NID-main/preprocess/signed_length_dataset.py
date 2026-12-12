import argparse
import csv
import hashlib
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

from scapy.error import Scapy_Exception
from scapy.layers.inet import IP, TCP, UDP
from scapy.utils import PcapReader
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from utils.constants import MQTT_IoT_MAPPER


MAX_PACKETS = 128
COLUMNS = ("flow_id", "label", "packet_lengths")


def signed_packet_lengths(packets, length_type):
    origin = None
    peer = None
    saw_payload = False
    lengths = []
    for packet in packets:
        ip = packet.getlayer(IP)
        if ip is None or ip.frag or ip.flags.MF:
            continue

        transport = ip.payload
        ip_payload_size = ip.len - 4 * ip.ihl
        if isinstance(transport, TCP):
            payload_size = ip_payload_size - 4 * transport.dataofs
            starts_connection = transport.flags.S and not transport.flags.A
        elif isinstance(transport, UDP):
            if transport.len > ip_payload_size:
                continue
            payload_size = transport.len - 8
            starts_connection = False
        else:
            continue
        if payload_size < 0:
            continue

        source = (ip.src, transport.sport)
        destination = (ip.dst, transport.dport)
        if origin is None:
            origin, peer = source, destination
        if (source, destination) != (origin, peer) and (source, destination) != (peer, origin):
            continue
        if starts_connection and not saw_payload and source != origin:
            origin, peer = source, destination
            # Keep buffered header-only packets oriented to the same endpoint.
            lengths = [-length for length in lengths]
        if payload_size:
            saw_payload = True

        size = ip.len if length_type == "ip" else payload_size
        if size:
            lengths.append(size if source == origin else -size)
            if len(lengths) == MAX_PACKETS:
                break

    return lengths if origin is not None else None


def read_flow(sample, length_type, keep_empty=False):
    path, flow_id, label = sample
    try:
        with PcapReader(str(path)) as packets:
            lengths = signed_packet_lengths(packets, length_type)
    except (OSError, Scapy_Exception):
        return None
    if lengths is None and not keep_empty:
        return None
    return flow_id, label, lengths or []


def flow_id_for_path(path, root):
    return hashlib.sha256(path.relative_to(root).as_posix().encode("utf-8")).hexdigest()


def sample_flows(root, samples_per_class, seed):
    rng = random.Random(seed)
    samples = []
    for name, label in MQTT_IoT_MAPPER.items():
        directory = root / name
        if not directory.is_dir():
            directory = root / (name + ".pcap")
        files = sorted(path for path in directory.glob("*.pcap") if path.is_file())
        if not files:
            raise ValueError("No PCAP files found for MQTT class {} in {}".format(name, root))
        selected = rng.sample(files, min(samples_per_class, len(files)))
        for path in selected:
            flow_id = flow_id_for_path(path, root)
            samples.append((path, flow_id, label))
    return samples


def write_split(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(COLUMNS)
        writer.writerows((flow_id, label, " ".join(map(str, lengths))) for flow_id, label, lengths in rows)


def main():
    parser = argparse.ArgumentParser(description="Build MQTT flow datasets from signed packet lengths.")
    parser.add_argument("--split_session_folder", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path,
                        help="Output directory (defaults to datasets/mqtt_<length_type>_lengths in the project).")
    parser.add_argument("--num_samples_per_class", type=int, default=7000)
    parser.add_argument("--test_size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--length_type", choices=["ip", "payload"], default="ip",
                        help="IPv4 total length (including header-only packets), or nonzero transport payload length.")
    args = parser.parse_args()

    if args.num_samples_per_class < 1 or args.workers < 1 or not 0 < args.test_size < 1:
        parser.error("Sample count and workers must be positive and test_size must be between zero and one.")
    if args.output_dir is None:
        args.output_dir = PROJECT_ROOT / "datasets" / "mqtt_{}_lengths".format(args.length_type)
    output_paths = {name: args.output_dir / (name + ".tsv") for name in ("train", "val", "test")}
    if any(path.exists() for path in output_paths.values()):
        parser.error("An output TSV already exists. Choose a new output directory.")

    samples = sample_flows(args.split_session_folder, args.num_samples_per_class, args.seed)
    print("Reading {} MQTT session PCAP files with length_type={}.".format(len(samples), args.length_type), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for row in pool.map(read_flow, samples, repeat(args.length_type), chunksize=32)
                if row is not None]
    present_labels = {row[1] for row in rows}
    if present_labels != set(MQTT_IoT_MAPPER.values()):
        raise ValueError("MQTT classes missing after PCAP parsing: {}".format(
            sorted(set(MQTT_IoT_MAPPER.values()) - present_labels)))

    print("Retained {} flows; skipped {} unreadable or unsupported flows.".format(
        len(rows), len(samples) - len(rows)))
    max_length = max((abs(length) for row in rows for length in row[2]), default=0)
    print("Largest absolute packet length: {} bytes.".format(max_length))

    train, test = train_test_split(rows, test_size=args.test_size, random_state=args.seed)
    train, val = train_test_split(train, test_size=args.test_size, random_state=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train), ("val", val), ("test", test)):
        write_split(output_paths[name], split)
        counts = dict(sorted(Counter(row[1] for row in split).items()))
        print("{}: {} flows, {} empty sequences, labels {}".format(
            name, len(split), sum(not row[2] for row in split), counts))


if __name__ == "__main__":
    main()
