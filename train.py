import argparse
import json
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import trimesh
from transformers import AutoTokenizer, Trainer, TrainingArguments

from model import CADRecode
from bridge_cad import BridgeParams


def build_code(params: dict) -> str:
    return ("from bridge_cad import BridgeParams, assemble_bridge\n"
            f"p = BridgeParams(**{json.dumps(params)})\n"
            "r = assemble_bridge(p)\n")


class BridgeDataset(Dataset):
    def __init__(self, index_file, tokenizer, n_points=256):
        with open(index_file) as f:
            self.entries = [json.loads(l) for l in f]
        self.tokenizer = tokenizer
        self.n_points = n_points

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        meta = self.entries[idx]
        cloud = trimesh.load(meta['pc_path'])
        pts = np.asarray(cloud.vertices, dtype=np.float32)
        if len(pts) > self.n_points:
            ids = np.random.choice(len(pts), self.n_points, replace=False)
            pts = pts[ids]
        code = build_code(meta['params'])
        text = "<|im_start|>" + code + "<|endoftext|>"
        tokens = self.tokenizer(text, add_special_tokens=False)['input_ids']
        pad_id = self.tokenizer.pad_token_id
        input_ids = [pad_id]*self.n_points + tokens
        attention = [-1]*self.n_points + [1]*len(tokens)
        labels = [-100]*self.n_points + tokens
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
            'point_cloud': torch.tensor(pts, dtype=torch.float32)
        }


def collate_fn(batch, pad_id):
    max_len = max(len(x['input_ids']) for x in batch)
    def pad(seq, pad_value):
        return torch.cat([seq, torch.full((max_len - len(seq),), pad_value, dtype=seq.dtype)])
    input_ids = torch.stack([pad(x['input_ids'], pad_id) for x in batch])
    attention = torch.stack([pad(x['attention_mask'], 0) for x in batch])
    labels = torch.stack([pad(x['labels'], -100) for x in batch])
    points = torch.stack([x['point_cloud'] for x in batch])
    return {'input_ids': input_ids, 'attention_mask': attention, 'labels': labels, 'point_cloud': points}


def main():
    parser = argparse.ArgumentParser(description='Fine-tune CAD-Recode on bridge dataset')
    parser.add_argument('--index', required=True, help='Path to index.jsonl')
    parser.add_argument('--out', default='bridge-model', help='Output directory')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--n-points', type=int, default=256)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2-1.5B', pad_token='<|im_end|>', padding_side='left')
    model = CADRecode.from_pretrained('filapro/cad-recode-v1.5', torch_dtype='auto')

    dataset = BridgeDataset(args.index, tokenizer, n_points=args.n_points)
    collator = lambda b: collate_fn(b, tokenizer.pad_token_id)

    training_args = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        remove_unused_columns=False,
        logging_steps=10,
        save_strategy='no')

    trainer = Trainer(model=model, args=training_args, train_dataset=dataset, data_collator=collator)
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)

if __name__ == '__main__':
    main()
