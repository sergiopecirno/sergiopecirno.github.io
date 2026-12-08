from datasets import load_dataset
import re
from collections import Counter
import torch
from torch.utils.data import Dataset


TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text):
    return TOKEN_RE.findall(text.lower().strip())


def encode(text, stoi, max_len, add_bos=False, add_eos=False):
    tokens = tokenize(text)

    if add_bos:
        tokens = ["<bos>"] + tokens

    if add_eos:
        tokens = tokens + ["<eos>"]

    ids = [stoi.get(tok, stoi["<unk>"]) for tok in tokens]

    # truncate
    ids = ids[:max_len]

    # if eos was requested but got truncated away, force last token to eos
    if add_eos and len(ids) == max_len:
        ids[-1] = stoi["<eos>"]

    # pad
    while len(ids) < max_len:
        ids.append(stoi["<pad>"])

    return torch.tensor(ids, dtype=torch.long)


class TranslationDataset(Dataset):
    def __init__(
        self,
        hf_data,
        src_stoi,
        tgt_stoi,
        src_lang="en",
        tgt_lang="es",
        max_len=32
    ):
        self.data = hf_data

        self.src_stoi = src_stoi
        self.tgt_stoi = tgt_stoi

        self.src_itos = {i: s for s, i in src_stoi.items()}
        self.tgt_itos = {i: s for s, i in tgt_stoi.items()}

        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.seq_len = max_len

        self.src_pad_id = src_stoi["<pad>"]
        self.src_bos_id = src_stoi["<bos>"]
        self.src_eos_id = src_stoi["<eos>"]
        self.src_unk_id = src_stoi["<unk>"]

        self.tgt_pad_id = tgt_stoi["<pad>"]
        self.tgt_bos_id = tgt_stoi["<bos>"]
        self.tgt_eos_id = tgt_stoi["<eos>"]
        self.tgt_unk_id = tgt_stoi["<unk>"]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        example = self.data[idx]["translation"]

        src_text = example[self.src_lang]
        tgt_text = example[self.tgt_lang]

        # Encoder input: English sentence + <eos>
        src_tokens = encode(
            src_text,
            self.src_stoi,
            self.seq_len,
            add_bos=False,
            add_eos=True
        )

        # Decoder input: <bos> + Spanish sentence
        tgt_tokens = encode(
            tgt_text,
            self.tgt_stoi,
            self.seq_len,
            add_bos=True,
            add_eos=False
        )

        # Decoder labels: Spanish sentence + <eos>
        labels = encode(
            tgt_text,
            self.tgt_stoi,
            self.seq_len,
            add_bos=False,
            add_eos=True
        )

        return src_tokens, tgt_tokens, labels

    def decode_src(self, ids, remove_special=True):
        return self._decode(ids, self.src_itos, remove_special)

    def decode_tgt(self, ids, remove_special=True):
        return self._decode(ids, self.tgt_itos, remove_special)

    def _decode(self, ids, itos, remove_special=True):
        tokens = []

        for idx in ids:
            if isinstance(idx, torch.Tensor):
                idx = idx.item()

            tok = itos.get(idx, "<unk>")

            if remove_special and tok in ["<pad>", "<bos>", "<eos>"]:
                continue

            tokens.append(tok)

        return " ".join(tokens)

def build_vocab_for_lang(hf_data, lang="en", max_vocab=10000):
    special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
    counter = Counter()

    for example in hf_data:
        text = example["translation"][lang]
        counter.update(tokenize(text))

    itos = special_tokens + [
        tok for tok, count in counter.most_common(max_vocab - len(special_tokens))
    ]

    stoi = {tok: i for i, tok in enumerate(itos)}

    return stoi, itos


def build_translation_datasets(
    dataset_name="opus_books",
    lang_pair="en-es",
    src_lang="en",
    tgt_lang="es",
    max_len=32,
    max_vocab=10000,
    n_train=10000,
    n_test=1000,
    test_size=0.1,
    seed=0
):
    books = load_dataset(dataset_name, lang_pair)
    data = books["train"].train_test_split(test_size=test_size, seed=seed)

    train_data = data["train"]
    test_data = data["test"]

    def keep_short(example):
        src = tokenize(example["translation"][src_lang])
        tgt = tokenize(example["translation"][tgt_lang])

        return len(src) <= max_len - 1 and len(tgt) <= max_len - 1

    train_short = train_data.filter(keep_short)
    test_short = test_data.filter(keep_short)

    train_short = train_short.select(range(min(n_train, len(train_short))))
    test_short = test_short.select(range(min(n_test, len(test_short))))

    src_stoi, src_itos = build_vocab_for_lang(
        train_short,
        lang=src_lang,
        max_vocab=max_vocab
    )

    tgt_stoi, tgt_itos = build_vocab_for_lang(
        train_short,
        lang=tgt_lang,
        max_vocab=max_vocab
    )

    train_dataset = TranslationDataset(
        train_short,
        src_stoi,
        tgt_stoi,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        max_len=max_len
    )

    test_dataset = TranslationDataset(
        test_short,
        src_stoi,
        tgt_stoi,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        max_len=max_len
    )

    return train_dataset, test_dataset

