import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import ruamel.yaml as yaml
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import utils
from dataset import paired_dataset
from utils import load_model


MODEL_LIST = ['ALBEF', 'TCL', 'BLIP', 'XVLM', 'ViT-B/16', 'RN101']


def get_rank_indices(scores_i2t, scores_t2i, img2txt, txt2img):
    tr = {}
    ranks = np.zeros(scores_i2t.shape[0])
    for index, score in enumerate(scores_i2t):
        inds = np.argsort(score)[::-1]
        rank = 1e20
        for i in img2txt[index]:
            tmp = np.where(inds == i)[0][0]
            if tmp < rank:
                rank = tmp
        ranks[index] = rank
    for k in [1, 5, 10]:
        tr[k] = np.where(ranks < k)[0]

    ir = {}
    ranks = np.zeros(scores_t2i.shape[0])
    for index, score in enumerate(scores_t2i):
        inds = np.argsort(score)[::-1]
        ranks[index] = np.where(inds == txt2img[index])[0][0]
    for k in [1, 5, 10]:
        ir[k] = np.where(ranks < k)[0]
    return tr, ir


@torch.no_grad()
def retrieval_score(record, model_name, num_image, num_text, config, device):
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = f'Clean retrieval scoring: {model_name}'
    image_feats = record[model_name]['image_feats']
    text_feats = record[model_name]['text_feats']
    image_embeds = record[model_name]['image_embeds']
    text_embeds = record[model_name]['text_embeds']
    text_atts = record[model_name]['text_atts']
    model = record[model_name]['model']

    k_i2t = min(config['k_test'], num_text)
    sims_matrix = image_feats @ text_feats.t()
    score_matrix_i2t = torch.full((num_image, num_text), -100.0).to(device)
    for i, sims in enumerate(metric_logger.log_every(sims_matrix, 50, header)):
        _, topk_idx = sims.topk(k=k_i2t, dim=0)
        encoder_output = image_embeds[i].repeat(k_i2t, 1, 1).to(device)
        encoder_att = torch.ones(encoder_output.size()[:-1], dtype=torch.long).to(device)
        if model_name == 'BLIP':
            text_ids = record[model_name]['text_ids']
            output = model.text_encoder(text_ids[topk_idx].to(device),
                                        attention_mask=text_atts[topk_idx].to(device),
                                        encoder_hidden_states=encoder_output,
                                        encoder_attention_mask=encoder_att,
                                        return_dict=True)
        else:
            output = model.text_encoder(encoder_embeds=text_embeds[topk_idx].to(device),
                                        attention_mask=text_atts[topk_idx].to(device),
                                        encoder_hidden_states=encoder_output,
                                        encoder_attention_mask=encoder_att,
                                        return_dict=True,
                                        mode='fusion')
        score = model.itm_head(output.last_hidden_state[:, 0, :])[:, 1]
        score_matrix_i2t[i, topk_idx] = score

    k_t2i = min(config['k_test'], num_image)
    sims_matrix = sims_matrix.t()
    score_matrix_t2i = torch.full((num_text, num_image), -100.0).to(device)
    for i, sims in enumerate(metric_logger.log_every(sims_matrix, 50, header)):
        _, topk_idx = sims.topk(k=k_t2i, dim=0)
        encoder_output = image_embeds[topk_idx].to(device)
        encoder_att = torch.ones(encoder_output.size()[:-1], dtype=torch.long).to(device)
        if model_name == 'BLIP':
            text_ids = record[model_name]['text_ids']
            output = model.text_encoder(text_ids[i].repeat(k_t2i, 1).to(device),
                                        attention_mask=text_atts[i].repeat(k_t2i, 1).to(device),
                                        encoder_hidden_states=encoder_output,
                                        encoder_attention_mask=encoder_att,
                                        return_dict=True)
        else:
            output = model.text_encoder(encoder_embeds=text_embeds[i].repeat(k_t2i, 1, 1).to(device),
                                        attention_mask=text_atts[i].repeat(k_t2i, 1).to(device),
                                        encoder_hidden_states=encoder_output,
                                        encoder_attention_mask=encoder_att,
                                        return_dict=True,
                                        mode='fusion')
        score = model.itm_head(output.last_hidden_state[:, 0, :])[:, 1]
        score_matrix_t2i[i, topk_idx] = score

    return score_matrix_i2t.cpu().numpy(), score_matrix_t2i.cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='./configs/Retrieval_flickr30k_train_2k.yaml')
    parser.add_argument('--checkpoint', default='/home/djz/disk8t/djz/dataset_model/model')
    parser.add_argument('--text_encoder', default='bert-base-uncased')
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--output_dir', default='outputs/flickr30k_train_2k_clean_rank_index')
    args = parser.parse_args()

    config = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
    device = torch.device('cuda')
    images_normalize = transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                                            (0.26862954, 0.26130258, 0.27577711))

    record = {model_name: {} for model_name in MODEL_LIST}
    tokenizer = None
    blip_tokenizer = None
    print('Creating clean-eval models')
    for model_name in MODEL_LIST:
        ckpt = os.path.join(args.checkpoint, model_name, '{}.pth'.format(config['dataset']))
        model, _, cur_tokenizer = load_model(model_name, ckpt, args.text_encoder, config, device)
        model = model.to(device).float().eval()
        for p in model.parameters():
            p.requires_grad = False
        record[model_name]['model'] = model
        if model_name == 'BLIP':
            blip_tokenizer = cur_tokenizer
        else:
            tokenizer = cur_tokenizer

    source_transform = transforms.Compose([
        transforms.Resize((config['image_res'], config['image_res']), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
    ])
    n_px = record['ViT-B/16']['model'].visual.input_resolution
    clip_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(n_px, interpolation=Image.BICUBIC),
        transforms.CenterCrop(n_px),
        transforms.ToTensor(),
    ])
    dataset = paired_dataset(config['annotation_file'], source_transform, config['image_root'])
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=4, collate_fn=dataset.collate_fn)

    patch_embed = getattr(record['XVLM']['model'].vision_encoder, 'patch_embed', None)
    img_size = getattr(patch_embed, 'img_size', None)
    xvlm_image_size = img_size if isinstance(img_size, tuple) else (img_size, img_size) if img_size else (
        config['image_res'], config['image_res'])
    xvlm_image_tokens = (xvlm_image_size[0] // 32) * (xvlm_image_size[1] // 32) + 1
    num_text = len(dataset.text)
    num_image = len(dataset.ann)

    for model_name in MODEL_LIST:
        if model_name == 'BLIP':
            record[model_name]['text_ids'] = []
        if model_name in ['ALBEF', 'TCL', 'BLIP']:
            record[model_name]['image_feats'] = torch.zeros(num_image, config['embed_dim'])
            record[model_name]['image_embeds'] = torch.zeros(num_image, 577, 768)
            record[model_name]['text_feats'] = torch.zeros(num_text, config['embed_dim'])
            record[model_name]['text_embeds'] = torch.zeros(num_text, 30, 768)
            record[model_name]['text_atts'] = torch.zeros(num_text, 30).long()
        elif model_name == 'XVLM':
            record[model_name]['image_feats'] = torch.zeros(num_image, config['embed_dim'])
            record[model_name]['image_embeds'] = torch.zeros(num_image, xvlm_image_tokens, 1024)
            record[model_name]['text_feats'] = torch.zeros(num_text, config['embed_dim'])
            record[model_name]['text_embeds'] = torch.zeros(num_text, 30, 768)
            record[model_name]['text_atts'] = torch.zeros(num_text, 30).long()
        else:
            dim = record[model_name]['model'].visual.output_dim
            record[model_name]['image_feats'] = torch.zeros(num_image, dim)
            record[model_name]['text_feats'] = torch.zeros(num_text, dim)

    print('Forwarding clean subset')
    with torch.no_grad():
        for images, texts_group, images_ids, text_ids_groups in loader:
            texts, texts_ids = [], []
            for group, ids in zip(texts_group, text_ids_groups):
                texts.extend(group)
                texts_ids.extend(ids)
            images = images.to(device)
            clip_images = torch.stack([clip_transform(itm) for itm in images], 0).to(device)

            for model_name in MODEL_LIST:
                if model_name in ['ALBEF', 'TCL', 'XVLM', 'BLIP']:
                    model_images = images
                    if model_name == 'XVLM' and model_images.shape[-2:] != xvlm_image_size:
                        model_images = F.interpolate(model_images, size=xvlm_image_size,
                                                     mode='bicubic', align_corners=False)
                    if model_name == 'BLIP':
                        text_input = blip_tokenizer(texts, padding='max_length', truncation=True,
                                                    max_length=30, return_tensors='pt').to(device)
                        record[model_name]['text_ids'].append(text_input.input_ids.cpu())
                    else:
                        text_input = tokenizer(texts, padding='max_length', truncation=True,
                                               max_length=30, return_tensors='pt').to(device)
                    image_output = record[model_name]['model'].inference_image(images_normalize(model_images))
                    text_output = record[model_name]['model'].inference_text(text_input)
                    record[model_name]['image_feats'][images_ids] = image_output['image_feat'].cpu()
                    record[model_name]['image_embeds'][images_ids] = image_output['image_embed'].cpu()
                    record[model_name]['text_feats'][texts_ids] = text_output['text_feat'].cpu()
                    record[model_name]['text_embeds'][texts_ids] = text_output['text_embed'].cpu()
                    record[model_name]['text_atts'][texts_ids] = text_input.attention_mask.cpu()
                else:
                    output = record[model_name]['model'].inference(images_normalize(clip_images), texts)
                    record[model_name]['image_feats'][images_ids] = output['image_feat'].cpu().float()
                    record[model_name]['text_feats'][texts_ids] = output['text_feat'].cpu().float()

    record['BLIP']['text_ids'] = torch.cat(record['BLIP']['text_ids'], dim=0)
    output_root = Path(args.output_dir)
    rank_dir = output_root / config['dataset']
    rank_dir.mkdir(parents=True, exist_ok=True)

    print('Scoring and saving clean rank indices')
    summary = {}
    for model_name in MODEL_LIST:
        if model_name in ['ALBEF', 'TCL', 'XVLM', 'BLIP']:
            scores_i2t, scores_t2i = retrieval_score(record, model_name, num_image, num_text, config, device)
        else:
            sims = record[model_name]['image_feats'] @ record[model_name]['text_feats'].t()
            scores_i2t = sims.cpu().numpy()
            scores_t2i = sims.t().cpu().numpy()
        save_name = 'CLIP_ViT' if model_name == 'ViT-B/16' else 'CLIP_CNN' if model_name == 'RN101' else model_name
        tr, ir = get_rank_indices(scores_i2t, scores_t2i, dataset.img2txt, dataset.txt2img)
        summary[save_name] = {}
        for k in [1, 5, 10]:
            np.save(rank_dir / f'{save_name}_tr{k}_rank_index.npy', tr[k])
            np.save(rank_dir / f'{save_name}_ir{k}_rank_index.npy', ir[k])
            summary[save_name][f'TR@{k}'] = round(100.0 * len(tr[k]) / num_image, 2)
            summary[save_name][f'IR@{k}'] = round(100.0 * len(ir[k]) / num_text, 2)

    with open(output_root / 'metadata.json', 'w', encoding='utf-8') as handle:
        json.dump({
            'dataset': config['dataset'],
            'annotation_file': config['annotation_file'],
            'image_root': config['image_root'],
            'num_image': int(num_image),
            'num_text': int(num_text),
            'summary': summary,
        }, handle, indent=2)
    print(json.dumps(summary, indent=2))
    print(f'Saved clean rank index root: {output_root}')


if __name__ == '__main__':
    main()
