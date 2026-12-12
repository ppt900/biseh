"""Generate a separate corpus and vocabulary using bounded parallel batches."""
import argparse
import binascii
import json
import os
import sys
import time
import multiprocessing
from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from itertools import islice

import scapy.all as scapy
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.process_packet import transform_packet
from uer.utils.seed import set_seed


def cut(obj, sec):
    result = [obj[i:i + sec] for i in range(0, len(obj), sec)]
    remanent_count = len(result[0]) % 4
    if remanent_count == 0:
        pass
    else:
        result = [obj[i:i + sec + remanent_count] for i in range(0, len(obj), sec + remanent_count)]
    return result


def bigram_generation(packet_string, packet_len=256):
    result = ''
    sentence = cut(packet_string, 1)
    token_count = 0
    for sub_string_index in range(len(sentence)):
        if sub_string_index != (len(sentence) - 1):
            token_count += 1
            if token_count > packet_len:
                break
            else:
                merge_word_bigram = sentence[sub_string_index] + sentence[sub_string_index + 1]
        else:
            break
        result += merge_word_bigram
        result += ' '

    return result


def onegram_generation(packet_string, packet_len=256):
    sentence = [packet_string[i:i+2] for i in range(0, len(packet_string), 2)]
    result = ''
    token_count = 0

    for idx, sub_string in enumerate(sentence):
        if idx != len(sentence) - 1:
            token_count += 1
            if token_count > packet_len:
                break
            else:
                result += sub_string
                result += ' '
        else:
            break

    return result




def init_worker(corpus_path, lock, progress):
    global worker_corpus, worker_lock, worker_progress
    worker_corpus = corpus_path
    worker_lock = lock
    worker_progress = progress


def process_batch(paths):
    records = []
    for pcap_name in paths:
        try:
            bigram_string = ''
            valid_packet_num = 0
            with scapy.PcapReader(pcap_name) as packets:
                for packet in packets:
                    word_packet = transform_packet(packet.copy())
                    if word_packet is None:
                        continue
                    valid_packet_num += 1
                    words_string = binascii.hexlify(bytes(word_packet)).decode()
                    bigram_string += bigram_generation(words_string) + '\n'
                    if valid_packet_num == 6:
                        break
            if valid_packet_num >= 2:
                records.append(bigram_string + '\n')
        except Exception as exc:
            raise RuntimeError(f'处理文件失败: {pcap_name}') from exc
    with worker_lock:
        if records:
            with open(worker_corpus, 'a') as result_file:
                result_file.write(''.join(records))
        worker_progress[0] += len(paths)
        worker_progress[1] += len(records)


def selected_walk(root):
    for parent, dirs, files in os.walk(root):
        if os.path.relpath(parent, root) == '.':
            dirs[:] = [name for name in dirs
                       if not name.lower().startswith('normal')
                       and name != 'Monday-WorkingHours']
        yield parent, dirs, files


def batches(root, size):
    def paths_in_walk_order():
        for parent, dirs, files in selected_walk(root):
            for name in files:
                yield os.path.join(parent, name)

    paths = paths_in_walk_order()
    while True:
        batch = list(islice(paths, size))
        if not batch:
            return
        yield batch


def report_file_counts(root):
    counts = {}
    for parent, dirs, files in selected_walk(root):
        relative = os.path.relpath(parent, root)
        if relative == '.':
            if files:
                counts['（根目录）'] = len(files)
            for name in dirs:
                counts.setdefault(name, 0)
        else:
            name = relative.split(os.sep, 1)[0]
            counts[name] = counts.get(name, 0) + len(files)
    print('各一级目录文件数（包含子目录）：', flush=True)
    for name, count in sorted(counts.items()):
        print(f'  {name}: {count}', flush=True)
    total = sum(counts.values())
    print(f'本次共发现 {total} 个文件，开始处理。', flush=True)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='/data/datasets_lzy/processed_datasets/pretrained_dataset/split_sessions')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=500)
    parser.add_argument('--progress-interval', type=float, default=60, help='进度报告间隔（秒）')
    parser.add_argument('--speed-window', type=float, default=120, help='近期速度估算窗口（秒）')
    parser.add_argument('--debug-every', type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument('--corpus', default='vocab/corpora3.txt')
    parser.add_argument('--tokenizer', default='wordpiece3.tokenizer.json')
    parser.add_argument('--vocab', default='vocab/vocab3.txt')
    args = parser.parse_args()
    set_seed(seed=3407)
    if args.workers < 1 or args.batch_size < 1 or args.progress_interval <= 0 or args.speed_window <= 0 or args.debug_every < 0 or not os.path.isdir(args.root):
        parser.error('root must be a directory and workers, batch-size and progress-interval must be positive')
    if len({os.path.abspath(p) for p in (args.corpus, args.tokenizer, args.vocab)}) != 3:
        parser.error('output paths must be distinct')
    # Exclusive creation prevents accidental replacement of existing experiment results.
    for path in (args.corpus, args.tokenizer, args.vocab):
        if os.path.exists(path):
            parser.error('output already exists: ' + path)
    total = report_file_counts(args.root)
    context = multiprocessing.get_context('spawn')
    progress = context.Array('q', 2, lock=False)
    lock = context.Lock()
    started = time.monotonic()
    last_report = started
    samples = deque([(started, 0)])

    def report():
        with lock:
            count = progress[0]
            accepted = progress[1]
        now = time.monotonic()
        elapsed = now - started
        samples.append((now, count))
        cutoff = now - args.speed_window
        while len(samples) > 2 and samples[1][0] <= cutoff:
            samples.popleft()
        window_elapsed = now - samples[0][0]
        recent_speed = (count - samples[0][1]) / window_elapsed if window_elapsed > 0 else 0
        average_speed = count / elapsed if elapsed else 0
        remaining = max(total - count, 0)
        eta = '0.00 小时' if not remaining else (f'{remaining / recent_speed / 3600:.2f} 小时' if recent_speed > 0 else '暂无法估计')
        percent = 100 * count / total if total else 100
        print(f'已处理 {count}/{total} 个文件 ({percent:.2f}%)，其中写入语料 {accepted} 个，'
              f'近期 {window_elapsed:.0f} 秒速度 {recent_speed:.2f} 文件/秒，'
              f'累计速度 {average_speed:.2f} 文件/秒，按近期速度预计剩余 {eta}', flush=True)

    with open(args.corpus, 'x'):
        pass
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context,
                             initializer=init_worker,
                             initargs=(args.corpus, lock, progress)) as pool:
        pending = set()
        source = iter(batches(args.root, args.batch_size))
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < args.workers * 2:
                try:
                    pending.add(pool.submit(process_batch, next(source)))
                except StopIteration:
                    exhausted = True
                if time.monotonic() - last_report >= args.progress_interval:
                    report()
                    last_report = time.monotonic()
            if not pending:
                break
            timeout = max(0, args.progress_interval - (time.monotonic() - last_report))
            done, pending = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            if time.monotonic() - last_report >= args.progress_interval:
                report()
                last_report = time.monotonic()
        report()

    print('语料处理完成，开始训练 tokenizer；剩余时间不包含此阶段。', flush=True)
    vocab = {f'{i:02x}': i for i in range(256)}
    tokenizer = Tokenizer(models.WordPiece(vocab=vocab, unk_token='[UNK]', max_input_chars_per_word=2))
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.decoder = decoders.WordPiece()
    tokenizer.post_processor = processors.BertProcessing(sep=('[SEP]', 1), cls=('[CLS]', 2))
    tokenizer.train([args.corpus, args.corpus], trainer=trainers.WordPieceTrainer(vocab_size=65536, min_frequency=2))
    tokenizer.save(args.tokenizer, pretty=True)
    with open(args.tokenizer) as source:
        trained_vocab = json.load(source)['model']['vocab']
    with open(args.vocab, 'x') as output:
        for word in ['[PAD]', '[SEP]', '[CLS]', '[UNK]', '[MASK]'] + list(trained_vocab):
            output.write(word + '\n')


if __name__ == '__main__':
    main()
