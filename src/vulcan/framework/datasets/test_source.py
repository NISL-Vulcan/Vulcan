import torch 
from torch import Tensor
from torch.utils.data import Dataset
from pathlib import Path
from typing import Tuple
import numpy as np
import json

from vulcan.framework.dataset import get_dataset

class InputFeatures(object):
    """A single training/test features for a example."""
    def __init__(self,
                 input_codes,
                 #input_ids,
                 idx,
                 label,

    ):
        self.input_codes = input_codes
        self.idx=str(idx)
        self.label=label

class test_source(Dataset):
    def __init__(self, root: str, split: str , preprocess_format, args):
        self.n_classes = 2
        assert split in ['train', 'val', 'test']
        #according to the 'split' to split the dataset
        print(args)
        from types import SimpleNamespace
        args = SimpleNamespace(**args)
        
        #chose smaller datasets for testing purposes
        if split == 'test':
            file_path = args.eval_data_file
        elif split == 'val':
            file_path = args.train_data_file
        else:
            file_path = args.test_data_file
        
        sample_percent = args.training_percent if args.training_percent else 1.0

        #preprocess
        self.preprocess = preprocess_format

        self.examples = []
        with open(file_path) as f:
            for line in f:
                js=json.loads(line.strip())
                #source
                code=' '.join(js['func'].split())
                source_codes = code
                #source_ids+=[tokenizer.pad_token_id]*padding_length
                self.examples.append(InputFeatures(source_codes,js['idx'],js['target']))
                #self.examples.append(js)

        total_len = len(self.examples)
        num_keep = int(sample_percent * total_len)

        if num_keep < total_len:
            np.random.seed(10)
            np.random.shuffle(self.examples)
            self.examples = self.examples[:num_keep]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        input_x = self.examples[i].input_codes
        label = torch.tensor(self.examples[i].label)

        if self.preprocess:
            input_x, label = self.preprocess(input_x, label)       
        return input_x, label
