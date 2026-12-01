"""Corpus preparation, BPE tokenizer and seeded batch order.

The batch at step t is a pure function of (data_seed, t), so two runs with the
same data_seed see exactly the same batches regardless of optimizer, and a run
resumed or switched at step t continues with the same stream.
"""
import argparse
import json
import os

import numpy as np
import torch


def train_tokenizer(texts, vocab_size, path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|eot|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts, trainer=trainer)
    tok.save(path)
    return tok


def load_texts(source, raw_path=None, max_docs=None):
    """Return (train_docs, val_docs) as lists of strings (text files only; TinyStories is streamed)."""
    with open(raw_path, encoding="utf-8") as f:
        text = f.read()
    # split on blank lines into "documents" and hold out every 10th contiguous chunk
    paras = [p for p in text.split("\n\n") if p.strip()]
    n_chunks = 100
    chunk = len(paras) // n_chunks
    tr, va = [], []
    for i in range(n_chunks):
        part = paras[i * chunk:(i + 1) * chunk] if i < n_chunks - 1 else paras[i * chunk:]
        (va if i % 10 == 9 else tr).extend(part)
    return tr, va


def doc_batches(source, split, raw_path=None, max_docs=None, bs=10_000):
    """Yield lists of documents, bs at a time, without holding the whole corpus in memory.
    TinyStories is read from the Arrow files that Hugging Face memory-maps on disk."""
    if source == "tinystories":
        from datasets import load_dataset

        ds = load_dataset("roneneldan/TinyStories", split=split)
        if split == "train" and max_docs:
            ds = ds.select(range(min(max_docs, len(ds))))
        for b in ds.iter(batch_size=bs):
            yield b["text"]
        return
    tr, va = load_texts(source, raw_path, max_docs)
    docs = tr if split == "train" else va
    for i in range(0, len(docs), bs):
        yield docs[i:i + bs]


def prepare(out_dir, source, raw_path, vocab_size, max_docs=None, tok_docs=300_000):
    """Tokenizer trained on the first tok_docs training documents (plenty for a 4k BPE vocab);
    both splits are then encoded in chunks and appended to the .bin files, so memory stays small."""
    os.makedirs(out_dir, exist_ok=True)

    def tok_iter():
        n = 0
        for b in doc_batches(source, "train", raw_path, max_docs):
            yield b[: tok_docs - n]
            n += len(b)
            if n >= tok_docs:
                return

    tok = train_tokenizer(tok_iter(), vocab_size, os.path.join(out_dir, "tokenizer.json"))
    eot = tok.token_to_id("<|eot|>")
    sep = "\n\n" if source != "tinystories" else ""
    counts = np.zeros(tok.get_vocab_size(), dtype=np.int64)
    for name in ("train", "val"):
        split = "train" if name == "train" else "validation"
        total, path = 0, os.path.join(out_dir, f"{name}.bin")
        with open(path + ".tmp", "wb") as f:
            for k, docs in enumerate(doc_batches(source, split, raw_path, max_docs)):
                ids = []
                for enc in tok.encode_batch([d + sep for d in docs]):
                    ids.extend(enc.ids)
                    if source == "tinystories":
                        ids.append(eot)
                arr = np.array(ids, dtype=np.uint16)
                arr.tofile(f)
                total += len(arr)
                if name == "train":
                    counts += np.bincount(arr, minlength=len(counts))
                if k % 20 == 19:
                    print(f"  {name}: {total:,} tokens so far", flush=True)
        os.replace(path + ".tmp", path)
        print(f"{name}: {total:,} tokens", flush=True)
    np.save(os.path.join(out_dir, "train_counts.npy"), counts)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"vocab_size": tok.get_vocab_size(), "source": source, "tok_docs": tok_docs}, f)


class Data:
    def __init__(self, data_dir):
        self.dir = data_dir
        self.train = np.fromfile(os.path.join(data_dir, "train.bin"), dtype=np.uint16)
        self.val = np.fromfile(os.path.join(data_dir, "val.bin"), dtype=np.uint16)
        with open(os.path.join(data_dir, "meta.json")) as f:
            self.vocab_size = json.load(f)["vocab_size"]
        self.counts = np.load(os.path.join(data_dir, "train_counts.npy"))

    @staticmethod
    def _gather(arr, starts, T):
        x = np.stack([arr[s:s + T] for s in starts]).astype(np.int64)
        y = np.stack([arr[s + 1:s + 1 + T] for s in starts]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)

    def train_batch(self, data_seed, step, B, T):
        g = torch.Generator().manual_seed(1_000_003 * (data_seed + 1) + step)
        starts = torch.randint(len(self.train) - T - 1, (B,), generator=g).tolist()
        return self._gather(self.train, starts, T)

    def fixed_batch(self, split, seed, B, T):
        """A fixed batch (e.g. for sharpness, probe set or held-out loss)."""
        arr = self.train if split == "train" else self.val
        g = torch.Generator().manual_seed(seed)
        starts = torch.randint(len(arr) - T - 1, (B,), generator=g).tolist()
        return self._gather(arr, starts, T)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="tinystories", choices=["tinystories", "text"])
    ap.add_argument("--raw", default=None, help="text file when --source text")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--max_docs", type=int, default=None)
    ap.add_argument("--tok_docs", type=int, default=300_000, help="documents used to train the BPE tokenizer")
    a = ap.parse_args()
    prepare(a.out, a.source, a.raw, a.vocab, a.max_docs, a.tok_docs)
