"""Summarize packet and flow token counts in a pretraining corpus."""

import argparse
from collections import Counter
from pathlib import Path
import sys


def percentile(counts, total, percent):
    # Nearest-rank percentile, calculated from a histogram.
    rank = max(1, (total * percent + 99) // 100)
    cumulative = 0
    for value, count in sorted(counts.items()):
        cumulative += count
        if cumulative >= rank:
            return value


def report(name, counts, limit):
    total = sum(counts.values())
    print(f"\n{name}: {total:,}")
    if not total:
        return
    token_total = sum(value * count for value, count in counts.items())
    print(f"  token 总数: {token_total:,}; 平均: {token_total / total:.2f}")
    print(f"  最小: {min(counts)}; 最大: {max(counts)}")
    print("  分位数 (nearest-rank): " + "; ".join(
        f"P{p}: {percentile(counts, total, p)}" for p in (50, 75, 90, 95, 99)
    ))
    for threshold in sorted({64, 128, 256, 512, limit}):
        above = sum(count for value, count in counts.items() if value > threshold)
        print(f"  > {threshold}: {above:,} ({above / total:.2%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus_path", default="/data2/gth/bishe/BERT4NID-main/vocab/corpora.txt")
    parser.add_argument("--vocab_path", help="使用项目的 BERT tokenizer 统计；不指定时按空白分隔")
    parser.add_argument("--seq_length", type=int, default=128)
    args = parser.parse_args()
    if args.seq_length < 4:
        parser.error("--seq_length 必须至少为 4")

    if args.vocab_path:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from uer.utils.tokenizers import BertTokenizer

        args.spm_model_path = None
        tokenizer = BertTokenizer(args)
        count_tokens = lambda line: len(tokenizer.tokenize(line))
        print("统计方式: 项目 BERT tokenizer")
    else:
        count_tokens = lambda line: len(line.split())
        print("统计方式: 按空白分隔的原始语料 token")

    packets = Counter()
    flows = Counter()
    flow_tokens = 0
    flow_has_packets = False
    with open(args.corpus_path, encoding="utf-8") as corpus:
        for line in corpus:
            if not line.strip():
                if flow_has_packets:
                    flows[flow_tokens] += 1
                    flow_tokens = 0
                    flow_has_packets = False
                continue
            length = count_tokens(line)
            packets[length] += 1
            flow_tokens += length
            flow_has_packets = True
    if flow_has_packets:
        flows[flow_tokens] += 1

    limit = args.seq_length - 3
    print(f"语料: {args.corpus_path}; 序列长度: {args.seq_length}; A+B 上限: {limit}")
    report("每包 token 数", packets, limit)
    report("每流 token 数", flows, limit)
    print("\n说明: 阈值统计不是实际样本截断率；A、B 共享上限，且可能来自不同流。")


if __name__ == "__main__":
    main()
