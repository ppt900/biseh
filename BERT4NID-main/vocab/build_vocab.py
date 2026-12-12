import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors


def build_WP(corpus_path, vocab_size, tokenizer_path):
    source_dictionary = {"{:02x}".format(i): i for i in range(256)}
    tokenizer = Tokenizer(models.WordPiece(vocab=source_dictionary, unk_token="[UNK]", max_input_chars_per_word=2))
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.decoder = decoders.WordPiece()
    tokenizer.post_processor = processors.BertProcessing(sep=("[SEP]", 1), cls=("[CLS]", 2))
    trainer = trainers.WordPieceTrainer(vocab_size=vocab_size, min_frequency=2)
    tokenizer.train([corpus_path, corpus_path], trainer=trainer)
    tokenizer.save(tokenizer_path, pretty=True)


def build_vocab(tokenizer_path, output_path):
    with open(tokenizer_path, encoding="utf-8") as json_file:
        vocab_json = json.load(json_file)
    vocab_txt = ["[PAD]", "[SEP]", "[CLS]", "[UNK]", "[MASK]"]
    vocab_txt.extend(vocab_json["model"]["vocab"])
    with open(output_path, "w", encoding="utf-8") as output:
        for word in vocab_txt:
            output.write(word + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build a vocabulary from an existing corpus.")
    parser.add_argument("--corpus_path", default="vocab/corpora.txt")
    parser.add_argument("--vocab_size", type=int, required=True,
                        help="WordPiece target size before adding five special tokens.")
    parser.add_argument("--vocab_path", required=True)
    parser.add_argument("--tokenizer_path", required=True)
    args = parser.parse_args()

    if args.vocab_size <= 0:
        parser.error("--vocab_size must be positive")
    outputs = [Path(args.vocab_path), Path(args.tokenizer_path)]
    if outputs[0].resolve() == outputs[1].resolve():
        parser.error("Output paths must differ")
    for output in outputs:
        if output.exists():
            parser.error(f"Output already exists: {output}")

    # build vocab
    build_WP(args.corpus_path, args.vocab_size, args.tokenizer_path)
    build_vocab(args.tokenizer_path, args.vocab_path)


if __name__ == "__main__":
    main()
