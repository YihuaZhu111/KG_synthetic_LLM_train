# saves the local synthetic logic dataset to a binary file for training

import os
from tqdm import tqdm
import numpy as np
import tiktoken

# number of workers in .map() call
# good number to use is ~order number of cpu cores // 2
num_proc = 8

# number of workers in load_dataset() call
# best number might be different from num_proc above as it also depends on NW speed.
# it is better than 1 usually though
num_proc_load_dataset = num_proc

enc = tiktoken.get_encoding("gpt2")

def load_local_dataset(file_path):
    """Load local text dataset and create train/val splits"""
    print(f"Loading dataset from {file_path}")
    
    # Read the text file
    with open(file_path, 'r', encoding='utf-8') as f:
        text_data = f.read()
    
    # Split by double newlines to separate different examples/contexts
    examples = [example.strip() for example in text_data.split('\n\n') if example.strip()]
    
    # Create train/val split (99.5% train, 0.5% val)
    split_idx = int(len(examples) * 0.995)
    train_examples = examples[:split_idx]
    val_examples = examples[split_idx:]
   
    # Create dataset structure similar to HuggingFace format
    dataset = {
        'train': [{'text': example} for example in train_examples],
        'val': [{'text': example} for example in val_examples]
    }
    
    print(f"Dataset loaded: {len(train_examples)} train examples, {len(val_examples)} val examples")
    return dataset

if __name__ == '__main__':
    # Load local dataset
    data_file = os.path.join(os.path.dirname(__file__), 'synthetic_logic_mixed_20000+500x_template_10.txt')
    split_dataset = load_local_dataset(data_file)

    # we now want to tokenize the dataset. first define the encoding function (gpt2 bpe)
    def process(example):
        ids = enc.encode_ordinary(example['text']) # encode_ordinary ignores any special tokens
        ids.append(enc.eot_token) # add the end of text token, e.g. 50256 for gpt2 bpe
        # note: I think eot should be prepended not appended... hmm. it's called "eot" though...
        out = {'ids': ids, 'len': len(ids)}
        return out

    # tokenize the dataset
    tokenized = {}
    for split_name, examples in split_dataset.items():
        print(f"Tokenizing {split_name} split...")
        tokenized_examples = []
        for example in tqdm(examples, desc=f"tokenizing {split_name}"):
            processed = process(example)
            tokenized_examples.append(processed)
        tokenized[split_name] = tokenized_examples

    # concatenate all the ids in each dataset into one large file we can use for training
    for split, dset in tokenized.items():
        # Calculate total length
        arr_len = np.sum([example['len'] for example in dset], dtype=np.uint64)
        filename = os.path.join(os.path.dirname(__file__), f'{split}.bin')
        dtype = np.uint16 # (can do since enc.max_token_value == 50256 is < 2**16)
        arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))

        print(f'Writing {filename} with {arr_len} tokens...')
        idx = 0
        for example in tqdm(dset, desc=f'writing {filename}'):
            # Write tokens to memory-mapped array
            arr_batch = np.array(example['ids'], dtype=dtype)
            arr[idx : idx + len(arr_batch)] = arr_batch
            idx += len(arr_batch)
        arr.flush()

    # train.bin and val.bin sizes will depend on your local dataset
    # The synthetic logic dataset contains reasoning examples

    # to read the bin files later, e.g. with numpy:
    # m = np.memmap('train.bin', dtype=np.uint16, mode='r')
