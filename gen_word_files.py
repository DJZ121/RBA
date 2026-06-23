"""Generate word_embedding.pth and word_idx.npy for each VLP model."""
import os
import sys
import numpy as np
import torch
import ruamel.yaml as yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import load_model

device = torch.device('cuda')
text_encoder = 'bert-base-uncased'
checkpoint_root = '/home/djz/disk8t/djz/dataset_model/model'

# Load config
with open('./configs/Retrieval_flickr_train.yaml', 'r') as f:
    config = yaml.load(f, Loader=yaml.Loader)

# Models to process
model_list = [
    ('ALBEF', False),   # (name, is_clip)
    ('TCL', False),
    ('BLIP', False),
    ('ViT-B/16', True),
    ('RN101', True),
]

for model_name, is_clip in model_list:
    print(f"\n{'='*60}")
    print(f"Processing {model_name}...")

    try:
        if is_clip:
            from models import clip
            model, _ = clip.load(model_name, device=device)
            word_embeddings = model.token_embedding.weight.data
        else:
            model_ckpt = os.path.join(checkpoint_root, model_name, 'flickr30k.pth')
            if not os.path.exists(model_ckpt):
                print(f"  Checkpoint not found, skipping...")
                continue
            model, ref_model, tokenizer = load_model(model_name, model_ckpt, text_encoder, config, device)
            model = model.to(device)

            # Get text encoder embeddings
            if hasattr(model, 'text_encoder'):
                te = model.text_encoder
            elif hasattr(model, 'bert'):
                te = model.bert
            else:
                raise RuntimeError("Cannot find text encoder")

            word_embeddings = te.embeddings.word_embeddings.weight.data

        print(f"  Word embeddings shape: {word_embeddings.shape}")

        # Save embeddings
        out_name = 'CLIP' if is_clip else model_name
        norms = torch.norm(word_embeddings.float(), p=2, dim=1)
        valid_indices = torch.where(norms > 1e-6)[0].cpu().numpy()
        print(f"  Valid tokens: {len(valid_indices)}/{word_embeddings.shape[0]}")

        torch.save(word_embeddings.cpu().detach(), f'word_embedding_{out_name}.pth')
        np.save(f'word_idx_{out_name}.npy', valid_indices)
        print(f"  Saved word_embedding_{out_name}.pth and word_idx_{out_name}.npy")

        del model
        torch.cuda.empty_cache()

    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()

print("\nDone!")
