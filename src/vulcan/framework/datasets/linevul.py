import torch 
from torch import Tensor
from torch.utils.data import Dataset
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
import json
from tqdm import tqdm

from vulcan.framework.models.modules.transformers.transformers import *

class InputFeatures(object):
    """A single training/test features for a example."""
    def __init__(self,
                 input_tokens,
                 input_ids,
                 label):
        self.input_tokens = input_tokens
        self.input_ids = input_ids
        self.label=label


def convert_examples_to_features(func, label, tokenizer, args):
    if args.use_word_level_tokenizer:
        encoded = tokenizer.encode(func)
        encoded = encoded.ids
        if len(encoded) > 510:
            encoded = encoded[:510]
        encoded.insert(0, 0)
        encoded.append(2)
        if len(encoded) < 512:
            padding = 512 - len(encoded)
            for _ in range(padding):
                encoded.append(1)
        source_ids = encoded
        source_tokens = []
        return InputFeatures(source_tokens, source_ids, label)
    # source
    code_tokens = tokenizer.tokenize(str(func))[:args.block_size-2]
    source_tokens = [tokenizer.cls_token] + code_tokens + [tokenizer.sep_token]
    source_ids = tokenizer.convert_tokens_to_ids(source_tokens)
    padding_length = args.block_size - len(source_ids)
    source_ids += [tokenizer.pad_token_id] * padding_length
    return InputFeatures(source_tokens, source_ids, label)

def _read_table(file_path) -> pd.DataFrame:
    """Read a split file as CSV (historical default), JSON Lines, or Parquet."""
    p = str(file_path)
    if p.endswith(".jsonl") or p.endswith(".json"):
        return pd.read_json(p, lines=p.endswith(".jsonl"))
    if p.endswith(".parquet"):
        return pd.read_parquet(p)
    return pd.read_csv(p)


def _cached_token_ids(file_path, df, func_col, tokenizer, args):
    """Token ids for every row of ``df`` (file order), cached as .npy next to a
    cache dir. Returns an int32 array of shape (len(df), block_size)."""
    import hashlib
    import os
    st = os.stat(file_path)
    key = hashlib.sha256(
        f"{os.path.abspath(file_path)}|{st.st_size}|{int(st.st_mtime)}|{func_col}|"
        f"{args.block_size}|{type(tokenizer).__name__}|{tokenizer.name_or_path}|{len(df)}".encode()
    ).hexdigest()[:16]
    cache_dir = Path(os.environ.get("VULCAN_TOKEN_CACHE",
                                    Path.home() / ".cache" / "vulcan_tokens"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{Path(file_path).stem}_{key}.npy"
    if path.exists():
        arr = np.load(path)
        if arr.shape == (len(df), args.block_size):
            print(f"[LineVul] token cache hit {path}")
            return arr
    funcs = df[func_col].tolist()
    arr = np.empty((len(funcs), args.block_size), dtype=np.int32)
    for i in tqdm(range(len(funcs)), desc=f"tokenize {Path(file_path).name}"):
        arr[i] = convert_examples_to_features(funcs[i], 0, tokenizer, args).input_ids
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")   # concurrent writers never share a tmp file
    np.save(tmp, arr)
    os.replace(tmp, path)
    print(f"[LineVul] token cache written {path}")
    return arr


class LineVul(Dataset):
    def __init__(self, root: str, split: str , tokenizer, preprocess_format, args):
            self.n_classes = 2
            #port dataset
            assert split in ['train', 'val', 'test']
            #according to the 'split' to split the dataset
            print(args)
            from types import SimpleNamespace
            args = SimpleNamespace(**args)
            
            if split == 'val':
                file_path = args.eval_data_file
            elif split == 'train':
                file_path = args.train_data_file
            else:
                file_path = args.test_data_file
            
            sample_percent = args.training_percent if args.training_percent else 1.0

            config_class, model_class, tokenizer_class = MODEL_CLASSES[tokenizer]
            # Default keeps the historical tokenizer (GraphCodeBERT == CodeBERT vocab);
            # `tokenizer_name` lets a backbone with its own vocab (e.g. UniXcoder) match it.
            tokenizer = tokenizer_class.from_pretrained(
                                                getattr(args, "tokenizer_name", None) or 'microsoft/graphcodebert-base',
                                                do_lower_case = None,#args.do_lower_case,
                                                       )#cache_dir=args.cache_dir if args.cache_dir else None)
            
            #preprocess
            self.preprocess = preprocess_format

            self.examples = []
            df = _read_table(file_path)
            # Row position in the source file, carried through PPNS subsampling so
            # per-sample predictions can be joined back to commit/CVE metadata
            # (vulnerability-level aggregation).
            df["__row__"] = np.arange(len(df))
            # Accept either column name: Big-Vul uses 'processed_func', Devign
            # (DetectVul/devign) and PrimeVul use 'func'. Label column is 'target'.
            func_col = "processed_func" if "processed_func" in df.columns else "func"
            # Token cache covers the whole file, before any row filtering, so every
            # arm (label source, ratio, seed) reuses one tokenization per file.
            full_df = df
            # Optional label-source switch: a split file may carry several
            # label columns for the same functions (e.g. the original Big-Vul label
            # and a PrimeVul-verified label). `label_col` selects the TRAINING
            # target; `eval_label_col` (default: the original 'target') selects the
            # val/test target, so arms that differ only in training labels share
            # one model-selection and test criterion. Rows whose selected label is
            # missing (NaN) are dropped from that split.
            label_col = getattr(args, "label_col", None) if split == "train" \
                else getattr(args, "eval_label_col", None)
            if label_col and label_col != "target":
                if label_col not in df.columns:
                    raise KeyError(f"label_col={label_col!r} not in {file_path}")
                df = df[df[label_col].notna()].reset_index(drop=True)
                df["target"] = df[label_col].astype(int)
                print(f"[LineVul] label_col={label_col} -> {len(df)} rows with that label")

            # PPNS imbalance knob. Apply ONLY to the
            # training split: train at a controlled positive:negative ratio while
            # val/test keep their natural distribution, so the collapse is
            # measured against a fixed realistic test set.
            ppns = getattr(args, "ppns", None)
            if split == "train" and ppns is not None:
                from vulcan.framework.sampling import apply_ppns, build_neg_mask, NegSourceNotSupported
                labels_list = df["target"].astype(int).tolist()

                # Optionally restrict the negative pool by provenance.
                neg_source = getattr(args, "neg_source", "all")
                neg_mask = None
                if neg_source and neg_source != "all":
                    try:
                        neg_mask = build_neg_mask(
                            labels_list, neg_source,
                            commit_id=df["commit_id"].tolist() if "commit_id" in df.columns else None,
                            project=df["project"].tolist() if "project" in df.columns else None,
                        )
                        print(f"[LineVul] neg_source={neg_source} -> "
                              f"{int((neg_mask & (df['target']==0)).sum())} eligible negatives")
                    except NegSourceNotSupported as e:
                        print(f"[LineVul] neg_source={neg_source} not usable ({e}); using all negatives")

                # Cap the negative pool at a fixed size so that negative sources
                # can be compared at matched training size (separate seed stream).
                neg_cap = getattr(args, "neg_cap", None)
                if neg_cap:
                    tgt = df["target"].astype(int).to_numpy()
                    base = np.asarray(neg_mask, dtype=bool) if neg_mask is not None \
                        else np.ones(len(tgt), dtype=bool)
                    elig = np.where(base & (tgt == 0))[0]
                    if len(elig) > int(neg_cap):
                        rng_cap = np.random.default_rng([int(getattr(args, "seed", 3407)), 7919])
                        keep_neg = rng_cap.choice(elig, size=int(neg_cap), replace=False)
                        neg_mask = tgt == 1
                        neg_mask[keep_neg] = True
                    print(f"[LineVul] neg_cap={neg_cap} -> "
                          f"{int((np.asarray(neg_mask, dtype=bool) & (tgt == 0)).sum())} eligible negatives")

                res = apply_ppns(
                    labels_list,
                    ppns=float(ppns),
                    mode=getattr(args, "ppns_mode", "downsample"),
                    seed=int(getattr(args, "seed", 3407)),
                    neg_mask=neg_mask,
                )
                # Fixed training size: exactly train_total functions at ratio ppns.
                train_total = getattr(args, "train_total", None)
                if train_total:
                    tgt = np.asarray(labels_list)
                    want_pos = int(round(int(train_total) * float(ppns) / (1.0 + float(ppns))))
                    want_neg = int(train_total) - want_pos
                    pos_i, neg_i = np.where(tgt == 1)[0], np.where(tgt == 0)[0]
                    assert want_pos <= len(pos_i) and want_neg <= len(neg_i), "train_total not reachable"
                    rng_t = np.random.default_rng([int(getattr(args, "seed", 3407)), 8111])
                    # nested draws: a seed's smaller set is a prefix of its larger set
                    keep = np.concatenate([rng_t.permutation(pos_i)[:want_pos],
                                           rng_t.permutation(neg_i)[:want_neg]])
                    rng_t.shuffle(keep)
                    res.keep_idx, res.n_pos, res.n_neg = keep, want_pos, want_neg
                    res.method = f"fixed_total={train_total}"
                df = df.iloc[res.keep_idx].reset_index(drop=True)
                print(f"[LineVul] PPNS={ppns} -> train pos={res.n_pos} neg={res.n_neg} "
                      f"(ratio={res.ratio:.4f}, {res.method})")

                # Optionally inject controlled label noise into TRAIN only.
                noise_mode = getattr(args, "noise_mode", None)
                noise_rate = float(getattr(args, "noise_rate", 0.0) or 0.0)
                if noise_mode and noise_mode != "none" and noise_rate > 0:
                    from vulcan.framework.sampling.noise_injector import apply_label_noise, noise_report
                    groups = None
                    if noise_mode == "structured":
                        gcol = "CWE ID" if "CWE ID" in df.columns else ("project" if "project" in df.columns else None)
                        groups = df[gcol].tolist() if gcol else None
                    noisy = apply_label_noise(df["target"].astype(int).tolist(), noise_mode,
                                              noise_rate, groups=groups,
                                              seed=int(getattr(args, "seed", 3407)))
                    rep = noise_report(df["target"].tolist(), noisy)
                    df["target"] = noisy
                    print(f"[LineVul] noise={noise_mode}@{noise_rate} -> flipped {rep['n_flipped']} "
                          f"({rep['flip_rate']:.3f}; pos->neg {rep['pos_to_neg']}, neg->pos {rep['neg_to_pos']})")

            labels = df["target"].astype(int).tolist()
            # Tokenize the FULL file once and cache it on disk (keyed by file
            # identity + tokenizer settings), then index by surviving rows. A sweep
            # re-reads the same split 25+ times; the slow tokenizer dominated run
            # time. Disable with token_cache: false. Token ids are identical to the
            # uncached path (same convert_examples_to_features call per function).
            ids = None
            if getattr(args, "token_cache", True) and not args.use_word_level_tokenizer:
                ids = _cached_token_ids(file_path, full_df, func_col, tokenizer, args)
            if ids is not None:
                rows = df["__row__"].to_numpy()
                for r, lab in zip(rows, labels):
                    self.examples.append(InputFeatures([], ids[r].tolist(), lab))
            else:
                funcs = df[func_col].tolist()
                for i in tqdm(range(len(funcs))):
                    self.examples.append(convert_examples_to_features(funcs[i], labels[i], tokenizer, args))
            # Per-sample identity for prediction dumps (val/test only; train order
            # is shuffled by the sampler and not dumped).
            self.row_ids = df["__row__"].astype(int).tolist()
            meta_cols = [c for c in ("idx", "commit_id", "CVE ID", "CWE ID", "project",
                                     "func_hash", "cve", "cwe", "big_vul_idx", "pv_status",
                                     "n_vuln_funcs_in_commit") if c in df.columns]
            self.meta = df[meta_cols].astype(str).to_dict("records") if split != "train" else None
            self.source_file = str(file_path)
            # with open(file_path) as f:
            #         self.examples.append(convert_examples_to_features(js, tokenizer, args))
            '''logger TODO
            if 'train' in file_path:
                logger.info("*** Total Sample ***")
                logger.info("\tTotal: {}\tselected: {}\tpercent: {}\t".format(total_len, num_keep, sample_percent))
                for idx, example in enumerate(self.examples[:3]):
                        logger.info("*** Sample ***")
                        logger.info("Total sample".format(idx))
                        logger.info("idx: {}".format(idx))
                        logger.info("label: {}".format(example.label))
                        logger.info("input_tokens: {}".format([x.replace('\u0120','_') for x in example.input_tokens]))
                        logger.info("input_ids: {}".format(' '.join(map(str, example.input_ids))))
                '''
    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        input_x = torch.tensor(self.examples[i].input_ids)
        label = torch.tensor(self.examples[i].label)

        if self.preprocess:
            input_x, label = self.preprocess(input_x, label)       
        return input_x, label
