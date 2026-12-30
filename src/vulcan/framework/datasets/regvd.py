import torch 
from torch import Tensor
from torch.utils.data import Dataset
from pathlib import Path
from typing import Tuple
import numpy as np
import json,math

from vulcan.framework.models.modules.transformers.transformers import *

class InputFeatures(object):
    """A single training/test features for a example."""
    def __init__(self,
                 input_tokens,
                 input_ids,
                 idx,
                 label,

    ):
        self.input_tokens = input_tokens
        self.input_ids = input_ids
        self.idx=str(idx)
        self.label=label

        
#draper csv
def convert_examples_to_features_draper(js,tokenizer,args):
    #source
    try:
        code=' '.join(js['func'].split())
        code_tokens=tokenizer.tokenize(code)[:args.block_size-2]
        source_tokens =[tokenizer.cls_token]+code_tokens+[tokenizer.sep_token]
        source_ids =  tokenizer.convert_tokens_to_ids(source_tokens)
        padding_length = args.block_size - len(source_ids)
        source_ids+=[tokenizer.pad_token_id]*padding_length
        return InputFeatures(source_tokens,source_ids,js['idx'],js['target'])
    except:
        print(js)
#reveal csv
def convert_examples_to_features_reveal(js,tokenizer,args):
    #source
    try:
        code=' '.join(js['code'].split())
        code_tokens=tokenizer.tokenize(code)[:args.block_size-2]
        source_tokens =[tokenizer.cls_token]+code_tokens+[tokenizer.sep_token]
        source_ids =  tokenizer.convert_tokens_to_ids(source_tokens)
        padding_length = args.block_size - len(source_ids)
        source_ids+=[tokenizer.pad_token_id]*padding_length
        return InputFeatures(source_tokens,source_ids,js['idx'],js['target'])
    except:
        print(js)
#diverse csv
def convert_examples_to_features_diverse(js,tokenizer,args):
    #source
    try:
        code=' '.join(js['func'].split())
        code_tokens=tokenizer.tokenize(code)[:args.block_size-2]
        source_tokens =[tokenizer.cls_token]+code_tokens+[tokenizer.sep_token]
        source_ids =  tokenizer.convert_tokens_to_ids(source_tokens)
        padding_length = args.block_size - len(source_ids)
        source_ids+=[tokenizer.pad_token_id]*padding_length
        return InputFeatures(source_tokens,source_ids,js['idx'],js['target'])
    except:
        print(js)
#d2a csv
def convert_examples_to_features_d2a(js,tokenizer,args):
    #source
    code=' '.join(js['code'].split())
    code_tokens=tokenizer.tokenize(code)[:args.block_size-2]
    source_tokens =[tokenizer.cls_token]+code_tokens+[tokenizer.sep_token]
    source_ids =  tokenizer.convert_tokens_to_ids(source_tokens)
    padding_length = args.block_size - len(source_ids)
    source_ids+=[tokenizer.pad_token_id]*padding_length
    return InputFeatures(source_tokens,source_ids,js['id'],js['label'])

#MSR csv
def convert_examples_to_features_MSR(js,tokenizer,args):
    #source
    code=' '.join(js['processed_func'].split())
    code_tokens=tokenizer.tokenize(code)[:args.block_size-2]
    source_tokens =[tokenizer.cls_token]+code_tokens+[tokenizer.sep_token]
    source_ids =  tokenizer.convert_tokens_to_ids(source_tokens)
    padding_length = args.block_size - len(source_ids)
    source_ids+=[tokenizer.pad_token_id]*padding_length
    return InputFeatures(source_tokens,source_ids,js['index'],js['target'])
        
def convert_examples_to_features(js,tokenizer,args):
    #source
    code=' '.join(js['code'].split())
    code_tokens=tokenizer.tokenize(code)[:args.block_size-2]
    source_tokens =[tokenizer.cls_token]+code_tokens+[tokenizer.sep_token]
    source_ids =  tokenizer.convert_tokens_to_ids(source_tokens)
    padding_length = args.block_size - len(source_ids)
    source_ids+=[tokenizer.pad_token_id]*padding_length
    return InputFeatures(source_tokens,source_ids,0,js['label'])
        
#     #source
#     source_ids+=[tokenizer.pad_token_id]*padding_length

def convert_examples_to_features_csv(js,tokenizer,args):
    #vdet
    code=' '.join(js['Code'].split())
    code_tokens=tokenizer.tokenize(code)[:args.block_size-2]
    source_tokens =[tokenizer.cls_token]+code_tokens+[tokenizer.sep_token]
    source_ids =  tokenizer.convert_tokens_to_ids(source_tokens)
    padding_length = args.block_size - len(source_ids)
    source_ids+=[tokenizer.pad_token_id]*padding_length
    target = int(js['isVulnerable'])
    return InputFeatures(source_tokens,source_ids,js['id'],target)


def _regvd_cached_ids(file_path, records, tokenizer, args):
    """int32 (len(records), block_size) token ids for the 'code' field, cached
    on disk; identical to convert_examples_to_features' ids."""
    import hashlib
    import os
    from pathlib import Path
    st = os.stat(file_path)
    key = hashlib.sha256(
        f"regvd|{os.path.abspath(file_path)}|{st.st_size}|{int(st.st_mtime)}|"
        f"{args.block_size}|{tokenizer.name_or_path}|{len(records)}".encode()
    ).hexdigest()[:16]
    cache_dir = Path(os.environ.get("VULCAN_TOKEN_CACHE", Path.home() / ".cache" / "vulcan_tokens"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"regvd_{Path(file_path).stem}_{key}.npy"
    if path.exists():
        arr = np.load(path)
        if arr.shape == (len(records), args.block_size):
            print(f"[ReGVD] token cache hit {path}")
            return arr
    arr = np.empty((len(records), args.block_size), dtype=np.int32)
    for i, js in enumerate(records):
        arr[i] = convert_examples_to_features(js, tokenizer, args).input_ids
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)
    print(f"[ReGVD] token cache written {path}")
    return arr


class ReGVD(Dataset):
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
            tokenizer = tokenizer_class.from_pretrained('microsoft/graphcodebert-base',
                                                do_lower_case = None,#args.do_lower_case,
                                                       )#cache_dir=args.cache_dir if args.cache_dir else None)
            
            #preprocess
            self.preprocess = preprocess_format

            self.examples = []
            # reveal original data
            # with open(file_path) as f:
            #         self.examples.append(convert_examples_to_features(js, tokenizer, args))
            
            #vdet csv data
            #     self.examples.append(convert_examples_to_features_d2a(record, tokenizer, args))
            
            # regvd original data
            # Token ids are cached per file (same ids as the uncached
            # convert_examples_to_features path), and val/test keep per-row
            # identity (row index + commit/CVE metadata) for prediction dumps.
            with open(file_path, 'r', encoding='utf-8') as f:
                records = [json.loads(line.strip()) for line in f if line.strip()]
            cached = _regvd_cached_ids(file_path, records, tokenizer, args) \
                if getattr(args, 'token_cache', True) else None
            for r_i, js in enumerate(records):
                if cached is not None:
                    self.examples.append(InputFeatures([], cached[r_i].tolist(), 0, js['label']))
                else:
                    self.examples.append(convert_examples_to_features(js, tokenizer, args))
            self.row_ids = list(range(len(records)))
            if split != 'train':
                keys = [k for k in ('idx', 'commit_id', 'CVE ID', 'cve', 'func_hash', 'project')
                        if records and k in records[0]]
                self.meta = [{k: str(js.get(k)) for k in keys} for js in records]
            else:
                self.meta = None

            # PPNS / neg_source / label-noise on the TRAIN split only,
            # via the shared loader hook (same semantics as LineVul).
            if split == 'train' and getattr(args, 'ppns', None) is not None:
                from vulcan.framework.sampling import apply_train_sampling
                labels = [int(getattr(e, 'label', getattr(e, 'y', 0))) for e in self.examples]
                keep_idx, kept_labels = apply_train_sampling(labels, args, tag='ReGVD')
                self.examples = [self.examples[i] for i in keep_idx]
                self.row_ids = [int(i) for i in keep_idx]
                # write back possibly-noised labels
                for e, y in zip(self.examples, kept_labels):
                    if hasattr(e, 'label'):
                        e.label = int(y)

            total_len = len(self.examples)
            num_keep = int(sample_percent * total_len)

            if num_keep < total_len:
                np.random.seed(10)
                np.random.shuffle(self.examples)
                self.examples = self.examples[:num_keep]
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
        try:
            # Attempt to convert label to float
            label_value = float(self.examples[i].label)
            
            # Check for NaN and handle it
            if math.isnan(label_value):
                # Handle NaN value, set to default value, e.g., 0
                label = torch.tensor(0)
            else:
                # Convert to integer and then tensor
                label = torch.tensor(int(label_value))
        except ValueError:
            # Handle case where conversion to float fails
            # Set to a default value or handle differently
            label = torch.tensor(0)  # Example: default value

        if self.preprocess:
            input_x, label = self.preprocess(input_x, label)       
        return input_x, label
