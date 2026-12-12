import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from tempfile import TemporaryDirectory

from scapy.error import Scapy_Exception
from scapy.utils import PcapReader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from preprocess.finetune_dataset import pad_flow
from preprocess.paired_mqtt_dataset import PAIRED_COLUMNS, SPLITS
from preprocess.signed_length_dataset import flow_id_for_path, read_flow
from uer.utils.seed import set_seed
from utils.constants import Kitsune_Mapper, MQTT_IoT_MAPPER, MedBIoT_MAPPER, UTSC_MAPPER
from utils.preprocess_utils import PcapDict


DATASET_MAPPERS = {
    "mqtt": MQTT_IoT_MAPPER,
    "med": MedBIoT_MAPPER,
    "kitsune": Kitsune_Mapper,
    "ustc": UTSC_MAPPER,
}


def read_legacy_splits(directory, dataset="mqtt"):
    splits = {}
    for split in SPLITS:
        path = directory / "finetune_dataset_{}_{}.tsv".format(dataset, split)
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if not {"label", "text_a"}.issubset(reader.fieldnames or []):
                raise ValueError("Expected label and text_a in {}".format(path))
            splits[split] = [(int(row["label"]), row["text_a"]) for row in reader]
        if not splits[split]:
            raise ValueError("Empty legacy split: {}".format(path))
    return splits


def original_byte_key(job):
    path, label = job
    try:
        with PcapReader(str(path)) as packets:
            text, _ = pad_flow(packets, max_packet_num=3, packet_len=128)
    except (OSError, Scapy_Exception, ValueError):
        return None
    return (label, text) if text else None


def scan_candidates(pool, jobs, wanted, candidates, stage):
    counts = Counter()
    for index, (job, key) in enumerate(zip(jobs, pool.map(original_byte_key, jobs, chunksize=32)), 1):
        if key in wanted:
            candidates[key].append(job[0])
            counts["matched_keys"] += 1
        else:
            counts["unreadable_or_empty" if key is None else "other_keys"] += 1
        if index % 10000 == 0 or index == len(jobs):
            print("{}: {}/{} PCAPs checked; {} matching byte keys.".format(
                stage, index, len(jobs), counts["matched_keys"]), flush=True)
    return counts


def remaining_sources(root, replay_paths, mapper):
    jobs = []
    for name, label in mapper.items():
        directory = root / name
        if not directory.is_dir():
            directory = root / (name + ".pcap")
        jobs.extend((path, label) for path in sorted(directory.glob("*.pcap"))
                    if path not in replay_paths and path.is_file())
    return jobs


def write_alignment(output, splits, candidates, seed_candidate_counts, lengths):
    audit_columns = ("split", "old_row", "label", "status", "candidate_count",
                     "seed_candidate_count", "flow_id", "paired_row")
    summary = {}
    with (output / "alignment.tsv").open("w", encoding="utf-8", newline="") as handle:
        audit = csv.writer(handle, delimiter="\t")
        audit.writerow(audit_columns)
        for split, rows in splits.items():
            counts = Counter()
            written = 0
            filename = split + ".tsv"
            with (output / filename).open("w", encoding="utf-8", newline="") as paired:
                writer = csv.writer(paired, delimiter="\t")
                writer.writerow(PAIRED_COLUMNS)
                for old_row, key in enumerate(rows, 1):
                    label, text = key
                    paths = candidates.get(key, ())
                    flow_id, paired_row = "", ""
                    if not paths:
                        status = "no_candidate"
                    elif len(paths) > 1:
                        status = "ambiguous_pcap"
                    else:
                        flow_id, values = lengths[paths[0]]
                        if values is None:
                            status = "no_ip_lengths"
                        else:
                            status = "matched" if values else "matched_empty_lengths"
                            written += 1
                            paired_row = written
                            writer.writerow((flow_id, label, text, " ".join(map(str, values))))
                    counts[status] += 1
                    audit.writerow((split, old_row, label, status, len(paths), seed_candidate_counts.get(key, 0),
                                    flow_id, paired_row))
            summary[split] = {"legacy_rows": len(rows), **dict(sorted(counts.items()))}
            print("{}: {}".format(split, summary[split]), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Attach signed IP lengths in legacy row order, including repeats.")
    parser.add_argument("--dataset", choices=DATASET_MAPPERS, default="mqtt")
    parser.add_argument("--split_session_folder", type=Path, required=True)
    parser.add_argument("--legacy_dir", type=Path, default=PROJECT_ROOT / "datasets")
    parser.add_argument("--output_dir", type=Path,
                        help="Output directory (defaults to datasets/<dataset>_paired_legacy).")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--num_samples_per_class", type=int, default=7000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--keep_empty_lengths", action="store_true",
                        help="Keep readable captures without eligible IPv4 TCP/UDP packets as empty sequences.")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = PROJECT_ROOT / "datasets" / (args.dataset + "_paired_legacy")
    if args.workers < 1 or args.num_samples_per_class < 1:
        parser.error("workers and num_samples_per_class must be positive.")
    if args.output_dir.exists():
        parser.error("Output directory already exists. Choose a new directory.")

    mapper = DATASET_MAPPERS[args.dataset]
    splits = read_legacy_splits(args.legacy_dir, args.dataset)
    wanted = Counter(key for rows in splits.values() for key in rows)
    set_seed(args.seed)
    sample = PcapDict(str(args.split_session_folder), args.num_samples_per_class, mapper=mapper)
    sampled_jobs = Counter((path, label) for label, paths in sample.items() for path in paths)
    candidates = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        seed_scan = scan_candidates(pool, list(sampled_jobs), wanted, candidates, "Seed replay")
        replayed = Counter({key: sum(sampled_jobs[path, key[0]] for path in paths)
                            for key, paths in candidates.items()})
        exact_replay = replayed == wanted and seed_scan["other_keys"] == 0
        seed_candidate_counts = {key: len(paths) for key, paths in candidates.items()}
        print("Seed {} replay covers {}/{} legacy rows by key multiplicity; exact multiset: {}.".format(
            args.seed, sum((wanted & replayed).values()), sum(wanted.values()), exact_replay), flush=True)
        extra_scan = Counter()
        if not exact_replay:
            jobs = remaining_sources(args.split_session_folder, {path for path, _ in sampled_jobs}, mapper)
            extra_scan = scan_candidates(pool, jobs, wanted, candidates, "Remaining sources")

        unique = [(paths[0], flow_id_for_path(paths[0], args.split_session_folder), key[0])
                  for key, paths in candidates.items() if len(paths) == 1]
        lengths = {}
        results = pool.map(read_flow, unique, repeat("ip"), repeat(args.keep_empty_lengths), chunksize=32)
        for index, (job, result) in enumerate(zip(unique, results), 1):
            path, flow_id, _ = job
            lengths[path] = (flow_id, result[2] if result else None)
            if index % 10000 == 0 or index == len(unique):
                print("Signed IP lengths: {}/{} unique candidates checked.".format(index, len(unique)), flush=True)

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".paired-legacy-", dir=str(args.output_dir.parent)) as temporary:
        output = Path(temporary) / "dataset"
        output.mkdir()
        summary = {
            "seed": args.seed,
            "samples_per_class": args.num_samples_per_class,
            "byte_max_packets": 3,
            "byte_tokens_per_packet": 128,
            "keep_empty_lengths": args.keep_empty_lengths,
            "candidate_scope": "seed_replay" if exact_replay else "all_source_pcaps",
            "seed_replay_draws": sum(sampled_jobs.values()),
            "seed_replay_unique_pcaps": len(sampled_jobs),
            "seed_replay_covered_rows": sum((wanted & replayed).values()),
            "seed_replay_exact_multiset": exact_replay,
            "seed_scan": dict(seed_scan),
            "additional_scan": dict(extra_scan),
            "splits": write_alignment(output, splits, candidates, seed_candidate_counts, lengths),
        }
        with (output / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
            handle.write("\n")
        if args.output_dir.exists():
            raise FileExistsError(args.output_dir)
        output.rename(args.output_dir)
    print("Wrote legacy-order pairs and alignment report to {}.".format(args.output_dir.resolve()), flush=True)


if __name__ == "__main__":
    main()
