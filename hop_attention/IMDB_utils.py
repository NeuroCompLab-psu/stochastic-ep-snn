import json
import math
import os
import random
from collections import Counter
from typing import Dict, Optional, Tuple
import re
from bs4 import BeautifulSoup
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import torchvision
import torchvision.transforms as transforms

try:
    import torchtext
    torchtext.disable_torchtext_deprecation_warning()
    from torchtext.datasets import IMDB
    from torchtext.data.utils import get_tokenizer
    from torchtext.vocab import GloVe
except (ModuleNotFoundError, ImportError):
    IMDB = None
    get_tokenizer = None
    GloVe = None


class ReshapeTransform:
    def __init__(self, new_size):
        self.new_size = new_size

    def __call__(self, img):
        return torch.reshape(img, self.new_size)



def _ensure_torchtext_available():
    if IMDB is None or get_tokenizer is None or GloVe is None:
        raise ImportError(
            "torchtext is required for the IMDB pipeline but is not installed. "
            "Please install torchtext (e.g., pip install torchtext) and retry."
        )

def _tfidf_weighted_embedding_seq(
    tokens,
    counts: Counter,
    idf_values: np.ndarray,
    vocab_index: Dict[str, int],
    embedding_table: torch.Tensor,
    embedding_dim: int,
    oov_vector: torch.Tensor,
    seq_len: int = 128,
    pad_vector: torch.Tensor = None,
    normalize_weights: bool = False,
) -> torch.Tensor:
    """
    Returns a (seq_len, embedding_dim) tensor.
    Each row is the token embedding optionally scaled by its TF-IDF weight.

    - tokens: list of tokens in original order
    - counts: Counter(tokens)
    - normalize_weights: if True, scales weights so sum(weights)=1 (over non-pad positions)
    """
    if pad_vector is None:
        pad_vector = torch.zeros(embedding_dim, dtype=torch.float32)

    # output buffer
    out = torch.empty((seq_len, embedding_dim), dtype=torch.float32)

    doc_length = sum(counts.values())
    if doc_length == 0:
        # all-pad or all-oov sequence (choose one; here: all oov_vector then pad)
        n = min(len(tokens), seq_len)
        if n > 0:
            out[:n] = oov_vector
        if n < seq_len:
            out[n:] = pad_vector
        return out

    # First pass: compute per-position weights (for optional normalization)
    weights = torch.zeros(seq_len, dtype=torch.float32)
    for i in range(min(len(tokens), seq_len)):
        tok = tokens[i]
        idx = vocab_index.get(tok)
        if idx is None:
            weights[i] = 0.0
        else:
            tf = counts[tok] / doc_length
            idf = float(idf_values[idx])
            weights[i] = tf * idf

    if normalize_weights:
        s = float(weights.sum())
        if s > 0.0:
            weights = weights / s  # sum to 1 over kept positions

    # Second pass: build sequence vectors
    for i in range(seq_len):
        if i >= len(tokens):
            out[i] = pad_vector
            continue

        tok = tokens[i]
        idx = vocab_index.get(tok)
        if idx is None:
            vec = oov_vector
            w = 0.0 if normalize_weights else 1.0  # common choice
        else:
            vec = embedding_table[idx]
            w = float(weights[i]) if (normalize_weights or True) else 1.0

        # If you *always* want TF-IDF scaling when idx is known:
        if idx is not None:
            out[i] = (w * vec)
        else:
            out[i] = vec  # keep OOV as is (not scaled)

    return out

def _tfidf_weighted_embedding(
    tokens,
    counts: Counter,
    idf_values: np.ndarray,
    vocab_index: Dict[str, int],
    embedding_table: torch.Tensor,
    embedding_dim: int,
    oov_vector: torch.Tensor,
) -> torch.Tensor:
    weighted_sum = torch.zeros(embedding_dim, dtype=torch.float32)
    total_weight = 0.0
    doc_length = sum(counts.values())

    if doc_length == 0:
        return oov_vector.clone()

    for token, count in counts.items():
        idx = vocab_index.get(token)
        if idx is None:
            continue
        tf = count / doc_length
        idf = float(idf_values[idx])
        weight = tf * idf
        if weight == 0.0:
            continue
        weighted_sum += weight * embedding_table[idx]
        total_weight += weight

    if total_weight == 0.0:
        return oov_vector.clone()

    return weighted_sum / total_weight


def remove_special_characters(text, remove_digits=True):
    pattern=r'[^a-zA-z0-9.!?,\s]'
    text=re.sub(pattern,'',text)
    return text

#Removing the html strips
def strip_html(text):
    soup = BeautifulSoup(text, "html.parser")
    return soup.get_text()

#Removing the square brackets
def remove_between_square_brackets(text):
    return re.sub('\[[^]]*\]', '', text)

#Removing the noisy text
def denoise_text(text):
    text = strip_html(text)
    text = remove_between_square_brackets(text)
    return text

def remove_stopwords(tokenizer, text, is_lower_case=True):
    tokens = tokenizer.tokenize(text)
    tokens = [token.strip() for token in tokens]
    if is_lower_case:
        filtered_tokens = [token.lower() for token in tokens]
    else:
        filtered_tokens = [token for token in tokens]
    return filtered_tokens

def prepare_imdb_cache(
    cache_dir: str,
    max_tokens: int = 400,
    vocab_size: int = 30000,
    embedding_name: str = "6B",
    embedding_dim: int = 300,
    val_fraction: float = 0.1,
    seed: int = 0,
    seq_len: int = 0, 
) -> Dict[str, str]:
    os.makedirs(cache_dir, exist_ok=True)

    expected_files = [
        "features_train.pt",
        "features_val.pt",
        "features_test.pt",
        "labels_train.pt",
        "labels_val.pt",
        "labels_test.pt",
        "vocab.json",
        "idf.npy",
        "mu.npy",
        "sigma.npy",
        "oov_vector.npy",
        "meta.json",
    ]
    if all(os.path.exists(os.path.join(cache_dir, fname)) for fname in expected_files):
        return {key: os.path.join(cache_dir, key) for key in expected_files}

    _ensure_torchtext_available()

    raw_root = os.path.join(cache_dir, "raw")
    tokenizer = get_tokenizer("basic_english")

    train_iter = list(IMDB(root=raw_root, split="train"))
    test_iter = list(IMDB(root=raw_root, split="test"))

    token_freq = Counter()
    doc_freq = Counter()
    processed_train = []

    for label, text in train_iter:
        
        text = remove_special_characters(denoise_text(text))
        tokens = tokenizer(text)[:max_tokens]
        tokens = [tok.lower() for tok in tokens if tok.strip()]
        if not tokens:
            tokens = []
        processed_train.append((label, tokens))
        token_freq.update(tokens)
        doc_freq.update(set(tokens))

    vocab_tokens = [token for token, _ in token_freq.most_common(vocab_size)]
    vocab_index = {token: idx for idx, token in enumerate(vocab_tokens)}

    total_docs = len(processed_train)
    idf_values = np.zeros(len(vocab_tokens), dtype=np.float32)
    for token, idx in vocab_index.items():
        df = doc_freq.get(token, 0)
        idf = math.log((total_docs + 1) / (df + 1)) + 1.0
        idf_values[idx] = idf

    glove = GloVe(name=embedding_name, dim=embedding_dim)
    embedding_table = glove.get_vecs_by_tokens(vocab_tokens, lower_case_backup=True)
    embedding_table = embedding_table.to(dtype=torch.float32)
    oov_vector = torch.zeros(embedding_dim, dtype=torch.float32)

    random.seed(seed)
    indices = list(range(len(processed_train)))
    random.shuffle(indices)
    val_size = max(int(len(indices) * val_fraction), 1)
    val_indices = set(indices[:val_size])

    train_features = []
    train_labels = []
    val_features = []
    val_labels = []

    label_map = {"neg": 0, "pos": 1}

    for idx, (label, tokens) in enumerate(processed_train):
        counts = Counter(tokens)
        if seq_len > 0:
            embedding = _tfidf_weighted_embedding_seq(
                tokens,
                counts,
                idf_values,
                vocab_index,
                embedding_table,
                embedding_dim,
                oov_vector,
                seq_len=seq_len,
            )
        else:
            embedding = _tfidf_weighted_embedding(
                tokens,
                counts,
                idf_values,
                vocab_index,
                embedding_table,
                embedding_dim,
                oov_vector,
            )
        if type(label) == int:
            label_idx = label - 1
        else:
            label_idx = label_map[label]
        if idx in val_indices:
            val_features.append(embedding)
            val_labels.append(label_idx)
        else:
            train_features.append(embedding)
            train_labels.append(label_idx)
    test_features = []
    test_labels = []
    for label, text in test_iter:
        tokens = tokenizer(text)[:max_tokens]
        tokens = [tok.lower() for tok in tokens if tok.strip()]
        counts = Counter(tokens)
        if seq_len > 0:
            embedding = _tfidf_weighted_embedding_seq(
                tokens,
                counts,
                idf_values,
                vocab_index,
                embedding_table,
                embedding_dim,
                oov_vector,
                seq_len=seq_len,
            )
        else:
            embedding = _tfidf_weighted_embedding(
                tokens,
                counts,
                idf_values,
                vocab_index,
                embedding_table,
                embedding_dim,
                oov_vector,
                seq_len=seq_len,
            )
        if type(label) == int:
            label_idx = label - 1
        else:
            label_idx = label_map[label]
        test_features.append(embedding)
        test_labels.append(label_idx)
    train_tensor = torch.stack(train_features) if train_features else torch.zeros(0, embedding_dim)
    val_tensor = torch.stack(val_features) if val_features else torch.zeros(0, embedding_dim)
    test_tensor = torch.stack(test_features) if test_features else torch.zeros(0, embedding_dim)

    train_labels_tensor = torch.zeros(len(train_labels), 2, dtype=torch.float32)
    if len(train_labels):
        train_labels_tensor[torch.arange(len(train_labels)), torch.tensor(train_labels)] = 1.0
    val_labels_tensor = torch.zeros(len(val_labels), 2, dtype=torch.float32)
    if len(val_labels):
        val_labels_tensor[torch.arange(len(val_labels)), torch.tensor(val_labels)] = 1.0
    test_labels_tensor = torch.zeros(len(test_labels), 2, dtype=torch.float32)
    if len(test_labels):
        test_labels_tensor[torch.arange(len(test_labels)), torch.tensor(test_labels)] = 1.0

    mu = train_tensor.mean(dim=0) if train_tensor.numel() else torch.zeros(embedding_dim)
    sigma = train_tensor.std(dim=0) if train_tensor.numel() else torch.ones(embedding_dim)
    sigma = torch.where(sigma < 1e-6, torch.ones_like(sigma), sigma)

    def standardize(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.numel() == 0:
            return tensor.clone()
        return (tensor - mu) / sigma

    train_tensor = standardize(train_tensor)
    val_tensor = standardize(val_tensor)
    test_tensor = standardize(test_tensor)

    torch.save(train_tensor, os.path.join(cache_dir, "features_train.pt"))
    torch.save(val_tensor, os.path.join(cache_dir, "features_val.pt"))
    torch.save(test_tensor, os.path.join(cache_dir, "features_test.pt"))

    torch.save(train_labels_tensor, os.path.join(cache_dir, "labels_train.pt"))
    torch.save(val_labels_tensor, os.path.join(cache_dir, "labels_val.pt"))
    torch.save(test_labels_tensor, os.path.join(cache_dir, "labels_test.pt"))

    with open(os.path.join(cache_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"token_to_idx": vocab_index}, f)

    np.save(os.path.join(cache_dir, "idf.npy"), idf_values)
    np.save(os.path.join(cache_dir, "mu.npy"), mu.numpy())
    np.save(os.path.join(cache_dir, "sigma.npy"), sigma.numpy())
    np.save(os.path.join(cache_dir, "oov_vector.npy"), oov_vector.numpy())

    meta = {
        "embedding_dim": embedding_dim,
        "vocab_size": len(vocab_tokens),
        "max_tokens": max_tokens,
        "val_fraction": val_fraction,
        "train_samples": len(train_labels),
        "val_samples": len(val_labels),
        "test_samples": len(test_labels),
        "num_classes": 2,
    }
    with open(os.path.join(cache_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {key: os.path.join(cache_dir, key) for key in expected_files}


def get_imdb_loaders(
    args,
    cache_dir: str = os.path.join("data", f"imdb_cache"),
    clamp_to_unit: bool = True,
) -> Tuple[DataLoader, Optional[DataLoader], DataLoader, int, int]:
    cache_paths = prepare_imdb_cache(cache_dir, seq_len=args.seq_len)

    train_features = torch.load(cache_paths["features_train.pt"])
    val_features = torch.load(cache_paths["features_val.pt"])
    test_features = torch.load(cache_paths["features_test.pt"])

    train_labels = torch.load(cache_paths["labels_train.pt"])
    val_labels = torch.load(cache_paths["labels_val.pt"])
    test_labels = torch.load(cache_paths["labels_test.pt"])
    
    class_idx = train_labels.argmax(dim=-1)        
    target_onehot = torch.nn.functional.one_hot(class_idx, num_classes=2)  # [N, 2]
    target_expanded = target_onehot.repeat_interleave(args.expand_output, dim=1).float()
    train_labels = target_expanded
    class_idx = val_labels.argmax(dim=-1)              # [N]
    target_onehot = torch.nn.functional.one_hot(class_idx, num_classes=2)  # [N, 2]
    target_expanded = target_onehot.repeat_interleave(args.expand_output, dim=1).float()
    val_labels = target_expanded

    class_idx = test_labels.argmax(dim=-1)              # [N]
    target_onehot = torch.nn.functional.one_hot(class_idx, num_classes=2)  # [N, 2]
    target_expanded = target_onehot.repeat_interleave(args.expand_output, dim=1).float()
    test_labels = target_expanded

    if clamp_to_unit and not getattr(args, "no_clamp", False):
        train_features = torch.sigmoid(train_features)
        if val_features.numel():
            val_features = torch.sigmoid(val_features)
        test_features = torch.sigmoid(test_features)

    train_dataset = TensorDataset(train_features, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=args.batchSize, shuffle=True)

    val_loader = None
    if val_features.numel():
        val_dataset = TensorDataset(val_features, val_labels)
        val_loader = DataLoader(val_dataset, batch_size=args.batchSize, shuffle=False)

    test_dataset = TensorDataset(test_features, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=args.test_batchSize, shuffle=False)

    embedding_dim = train_features.shape[1] if train_features.ndim == 2 and train_features.size(0) > 0 else 300
    num_classes = train_labels.shape[1] if train_labels.ndim == 2 else 2

    return train_loader, test_loader


# def get_dataloaders(args) -> Tuple[DataLoader, Optional[DataLoader], DataLoader, int, int]:
#     if args.dataset.lower() == "mnist":
#         return get_mnist_loaders(args)
#     if args.dataset.lower() == "imdb":
#         return get_imdb_loaders(args, cache_dir=os.path.join("data", f"imdb_cache_seq{args.seq_len}"))
#     raise ValueError(f"Unsupported dataset selection: {args.dataset}")
