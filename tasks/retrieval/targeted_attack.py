import argparse
import datetime
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import ruamel.yaml as yaml
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import utils
from adaptive_optimization import AdaptiveLRScheduler
from text_perturbation import TextAttacker
from dataset import paired_dataset
from models.clip_model.simple_tokenizer import SimpleTokenizer
from retrieval_diagnostics import save_retrieval_diagnostics
from retrieval_visualization import save_targeted_retrieval_examples
from utils import get_filter_words, load_model


parser = argparse.ArgumentParser()
parser.add_argument('--config', default='./configs/Retrieval_flickr_test.yaml')
parser.add_argument('--seed', default=42, type=int)
parser.add_argument('--batch_size', default=2, type=int)
parser.add_argument('--target_batch_size', default=2, type=int)
parser.add_argument('--text_encoder', default='bert-base-uncased', type=str)
parser.add_argument('--semantic_encoder', default=None, type=str,
                    help='Optional local encoder for sentence-level semantic preservation during text attack.')
parser.add_argument('--source_model', default='ALBEF', type=str)
parser.add_argument('--checkpoint', default='./checkpoint', type=str)
parser.add_argument('--original_rank_index_path', default='./std_eval_idx/')
parser.add_argument('--scales', type=str, default='0.5,0.75,1.25,1.5')
parser.add_argument('--eps', type=int, default=12)
parser.add_argument('--word_num', type=int, default=1)
parser.add_argument('--temperature', type=float, default=0.1)
parser.add_argument('--alpha', type=float, default=0.1)
parser.add_argument('--instance_steps', type=int, default=40)
parser.add_argument('--instance_image_lr', type=float, default=0.003)
parser.add_argument('--instance_text_lr', type=float, default=0.01)
parser.add_argument('--output', type=str, default='result_instance')
parser.add_argument('--visualize_examples', type=int, default=6)
parser.add_argument('--diagnostic_examples', type=int, default=0,
                    help='Save full optimization/text/retrieval traces for the first N images. 0 disables it.')
parser.add_argument('--rank_index_mode', choices=['std', 'current'], default='std',
                    help='std uses precomputed std_eval_idx; current builds clean rank indices for this annotation file.')
parser.add_argument('--sentence_semantic_threshold', type=float, default=0.92,
                    help='Minimum sentence-level semantic cosine for candidate word replacement.')
parser.add_argument('--sentence_semantic_weight', type=float, default=1.5,
                    help='Candidate ranking weight for sentence-level semantic preservation.')
parser.add_argument('--hard_negative_targets', action='store_true',
                    help='Use top-k hard negative targets instead of the least similar random target.')
parser.add_argument('--hard_negative_topk', type=int, default=2,
                    help='Number of hard negative target groups used by target and rank-aware losses.')
parser.add_argument('--rank_margin_weight', type=float, default=0.0,
                    help='Weight for rank-aware margin loss. Default keeps the original objective unchanged.')
parser.add_argument('--rank_margin', type=float, default=0.2,
                    help='Margin for rank-aware positive-vs-negative similarity loss.')
parser.add_argument('--image_grad_momentum', type=float, default=0.0,
                    help='Momentum smoothing for image-delta gradients. 0 keeps the original Adam update.')
parser.add_argument('--feature_dropout_p', type=float, default=0.0,
                    help='Shared feature-dimension dropout probability for retrieval losses. 0 disables it.')
parser.add_argument('--feature_dropout_samples', type=int, default=1,
                    help='Number of feature-dropout samples averaged per loss call.')
args = parser.parse_args()

filter_words = get_filter_words()
model_list = ['ALBEF', 'TCL', 'BLIP', 'XVLM', 'ViT-B/16', 'RN101']
record = {model_name: {} for model_name in model_list}


def eval_model_name(model_name):
    if model_name == 'ViT-B/16':
        return 'CLIP_ViT'
    if model_name == 'RN101':
        return 'CLIP_CNN'
    return model_name


def feature_similarity(left, right):
    if args.feature_dropout_p <= 0:
        return left @ right.T
    keep_prob = 1.0 - args.feature_dropout_p
    if keep_prob <= 0:
        raise ValueError('--feature_dropout_p must be smaller than 1.0')
    mask = (torch.rand(1, left.size(-1), device=left.device) < keep_prob).float()
    if mask.sum() == 0:
        mask[0, torch.randint(left.size(-1), (1,), device=left.device)] = 1.0
    left_drop = F.normalize(left * mask, dim=-1)
    right_drop = F.normalize(right * mask, dim=-1)
    return left_drop @ right_drop.T


def average_feature_dropout_loss(loss_func):
    samples = max(1, int(args.feature_dropout_samples))
    if args.feature_dropout_p <= 0 or samples == 1:
        return loss_func()
    loss = 0.0
    for _ in range(samples):
        loss = loss + loss_func()
    return loss / samples


def get_scaled_imgs(imgs, scales=None, device='cuda'):
    if scales is None:
        return imgs

    ori_shape = (imgs.shape[-2], imgs.shape[-1])
    reverse_transform = transforms.Resize(ori_shape, interpolation=transforms.InterpolationMode.BICUBIC)
    result = []
    for ratio in scales:
        scale_shape = (int(ratio * ori_shape[0]), int(ratio * ori_shape[1]))
        scale_transform = transforms.Resize(scale_shape, interpolation=transforms.InterpolationMode.BICUBIC)
        scaled_imgs = imgs + torch.from_numpy(np.random.normal(0.0, 0.05, imgs.shape)).float().to(device)
        scaled_imgs = scale_transform(scaled_imgs)
        scaled_imgs = torch.clamp(scaled_imgs, 0.0, 1.0)
        result.append(reverse_transform(scaled_imgs))

    return torch.cat([imgs] + result, 0)


def image_loss_func(adv_imgs_embeds, imgs_embeds, txts_embeds, txt2img, target_txt_embeds, target_img2txt,
                    temperature):
    device = adv_imgs_embeds.device
    similarity = imgs_embeds @ target_txt_embeds.T
    average_similarity = torch.zeros(imgs_embeds.size(0), len(target_img2txt), device=device)
    for i in range(average_similarity.size(1)):
        average_similarity[:, i] = torch.mean(similarity[:, target_img2txt[i]], dim=-1)
    if args.hard_negative_targets:
        k = min(args.hard_negative_topk, average_similarity.size(1))
        hard_indices = torch.topk(average_similarity, k=k, dim=-1, largest=True).indices
    else:
        hard_indices = torch.min(average_similarity, dim=-1).indices.unsqueeze(1)

    def single_loss():
        target_it_sim_matrix = torch.exp(feature_similarity(adv_imgs_embeds, target_txt_embeds) / temperature)
        target_it_labels = torch.zeros_like(target_it_sim_matrix).to(device)
        for i in range(target_it_labels.size(0)):
            for index in hard_indices[i]:
                target_it_labels[i][target_img2txt[index.item()]] = 1
        loss_target = (target_it_sim_matrix * target_it_labels).sum(-1).mean()
        it_sim_matrix = torch.exp(feature_similarity(adv_imgs_embeds, txts_embeds) / temperature)
        it_labels = torch.zeros(it_sim_matrix.shape, device=device)
        for i in range(len(txt2img)):
            it_labels[txt2img[i], i] = 1
        loss_untarget = (it_sim_matrix * it_labels).sum(-1).mean()
        return torch.log(loss_untarget / (loss_untarget + loss_target))

    return average_feature_dropout_loss(single_loss)


def text_loss_func(adv_txt_embeds, img_embeds, txt2img, target_img_embeds, temperature):
    device = adv_txt_embeds.device
    similarity = adv_txt_embeds @ target_img_embeds.T
    if args.hard_negative_targets:
        k = min(args.hard_negative_topk, target_img_embeds.size(0))
        hard_indices = torch.topk(similarity, k=k, dim=-1, largest=True).indices
    else:
        hard_indices = torch.min(similarity, dim=-1).indices.unsqueeze(1)

    def single_loss():
        target_it_sim_matrix = torch.exp(feature_similarity(adv_txt_embeds, target_img_embeds) / temperature)
        target_it_labels = torch.zeros_like(target_it_sim_matrix).to(device)
        for i in range(target_it_labels.size(0)):
            for index in hard_indices[i]:
                target_it_labels[i][index] = 1
        loss_target = (target_it_sim_matrix * target_it_labels).sum(-1).mean()
        it_sim_matrix = torch.exp(feature_similarity(adv_txt_embeds, img_embeds) / temperature)
        it_labels = torch.zeros(it_sim_matrix.shape, device=device)
        for i in range(len(txt2img)):
            it_labels[i, txt2img[i]] = 1
        loss_untarget = (it_sim_matrix * it_labels).sum(-1).mean()
        return torch.log(loss_untarget / (loss_untarget + loss_target))

    return average_feature_dropout_loss(single_loss)


def image_rank_margin_loss(adv_img_embeds, clean_img_embeds, txt_embeds, txt2img,
                           target_txt_embeds, target_img2txt, margin, topk):
    device = adv_img_embeds.device
    positive = []
    negative = []
    hard_similarity = clean_img_embeds.detach() @ target_txt_embeds.detach().T
    hard_group_similarity = torch.zeros(clean_img_embeds.size(0), len(target_img2txt), device=device)
    for i, text_ids in enumerate(target_img2txt):
        hard_group_similarity[:, i] = hard_similarity[:, text_ids].mean(dim=-1)
    k = min(topk, hard_group_similarity.size(1))
    hard_indices = torch.topk(hard_group_similarity, k=k, dim=-1, largest=True).indices
    for image_idx in range(adv_img_embeds.size(0)):
        pos_ids = [txt_idx for txt_idx, mapped_image in enumerate(txt2img) if mapped_image == image_idx]
        if not pos_ids:
            continue
        neg_values = []
        pos_sim = average_feature_dropout_loss(
            lambda image_idx=image_idx, pos_ids=pos_ids: feature_similarity(
                adv_img_embeds[image_idx:image_idx + 1], txt_embeds[pos_ids]
            ).mean()
        )
        for hard_idx in hard_indices[image_idx]:
            neg_ids = target_img2txt[hard_idx.item()]
            neg_sim = average_feature_dropout_loss(
                lambda image_idx=image_idx, neg_ids=neg_ids: feature_similarity(
                    adv_img_embeds[image_idx:image_idx + 1], target_txt_embeds[neg_ids]
                ).mean()
            )
            neg_values.append(neg_sim)
        positive.append(pos_sim)
        negative.append(torch.stack(neg_values).mean())
    if not positive:
        return torch.tensor(0.0, dtype=torch.float32, device=device)
    positive = torch.stack(positive)
    negative = torch.stack(negative)
    return F.relu(margin + positive - negative).mean()


def text_rank_margin_loss(adv_txt_embeds, origin_txt_embeds, img_embeds, txt2img,
                          target_img_embeds, margin, topk):
    device = adv_txt_embeds.device
    positive = feature_similarity(adv_txt_embeds, img_embeds)
    positive = positive[torch.arange(adv_txt_embeds.size(0), device=device), torch.tensor(txt2img, device=device)]
    hard_similarity = origin_txt_embeds.detach() @ target_img_embeds.detach().T
    k = min(topk, target_img_embeds.size(0))
    hard_indices = torch.topk(hard_similarity, k=k, dim=-1, largest=True).indices
    negative_values = []
    for text_idx in range(adv_txt_embeds.size(0)):
        negative_values.append(
            average_feature_dropout_loss(
                lambda text_idx=text_idx: feature_similarity(
                    adv_txt_embeds[text_idx:text_idx + 1],
                    target_img_embeds[hard_indices[text_idx]]
                ).mean()
            )
        )
    negative = torch.stack(negative_values)
    return F.relu(margin + positive - negative).mean()


def build_batch_mapping(texts_group, text_ids_groups):
    txt2img, texts, texts_ids, img2txt = [], [], [], []
    txt_id = 0
    for i in range(len(texts_group)):
        texts += texts_group[i]
        texts_ids += text_ids_groups[i]
        txt2img += [i] * len(text_ids_groups[i])
        img2txt.append([])
        for _ in range(len(texts_group[i])):
            img2txt[i].append(txt_id)
            txt_id += 1
    return texts, texts_ids, txt2img, img2txt


def build_target_mapping(target_texts_group):
    target_texts, target_img2txt = [], []
    txt_id = 0
    for i in range(len(target_texts_group)):
        target_texts += target_texts_group[i]
        target_img2txt.append([])
        for _ in range(len(target_texts_group[i])):
            target_img2txt[i].append(txt_id)
            txt_id += 1
    return target_texts, target_img2txt


def select_positions(text_helper, source_model, texts, net, origin_embeds):
    position, padding_zero = [], []
    for i, text in enumerate(texts):
        important_scores = text_helper.get_important_scores(text, net, origin_embeds[i],
                                                            text_helper.batch_size, text_helper.max_length)
        ranked = sorted(enumerate(important_scores), key=lambda x: x[1], reverse=True)
        words, _, keys = text_helper._tokenize(text)
        cur_pos, cur_pad = [], []
        for word_index, _ in ranked:
            if len(cur_pos) >= args.word_num:
                break
            if word_index >= len(words):
                continue
            if words[word_index] in filter_words:
                continue
            if keys[word_index][0] > text_helper._max_token_position():
                continue
            token_offset = 1 if args.source_model in ['ViT-B/16', 'RN101'] else 0
            cur_pos.append(keys[word_index][0] + token_offset)
            cur_pad.append(keys[word_index][1] - keys[word_index][0] - 1)
        while len(cur_pos) < args.word_num:
            cur_pos.append(1)
            cur_pad.append(0)
        position.append(cur_pos)
        padding_zero.append(cur_pad)

    return position, padding_zero


def normalize_text_embedding(text_embedding, min_norm, max_norm):
    flat = text_embedding.reshape(text_embedding.size(0), -1)
    norm = torch.norm(flat, dim=1).view(-1, 1).expand_as(flat)
    clamp_norm = torch.clamp(norm, min_norm, max_norm)
    return (clamp_norm * flat / (norm + 1e-12)).reshape_as(text_embedding)


def nearest_adv_words(text_embedding, tokenizer, device):
    if args.source_model in ['ALBEF', 'TCL', 'BLIP', 'XVLM']:
        word_idxs = np.load('word_idx_{}.npy'.format(args.source_model))
        word_embeddings = torch.load('word_embedding_{}.pth'.format(args.source_model), map_location=device).to(device)
    else:
        word_idxs = np.load('word_idx_CLIP.npy')
        word_embeddings = torch.load('word_embedding_CLIP.pth', map_location=device).to(device)

    available_word_embeddings = word_embeddings[word_idxs]
    adv_words = []
    for embedding in text_embedding.detach():
        distances = torch.stack([torch.dist(embedding, item, p=2) for item in available_word_embeddings])
        k = min(100, distances.size(0))
        _, indices = torch.topk(distances, k=k, largest=False, sorted=True)
        candidates = []
        for index in indices:
            min_id = word_idxs[index.item()]
            if args.source_model in ['ALBEF', 'TCL', 'BLIP', 'XVLM']:
                word = tokenizer._convert_id_to_token(min_id)
            else:
                simple_tokenizer = SimpleTokenizer()
                decoded = simple_tokenizer.decoder[min_id]
                if not decoded.endswith('</w>'):
                    continue
                word = decoded[:-4]
            if word not in filter_words:
                candidates.append(word)
        adv_words.append(candidates)
    return adv_words


def optimize_instance_batch(source_model, tokenizer, text_helper, images, texts, txt2img, img2txt,
                            target_imgs, target_texts, target_img2txt, images_normalize, scales,
                            min_norm, max_norm, device, collect_trace=False):
    eps = args.eps / 255
    b = images.size(0)

    with torch.no_grad():
        clean_img_output = source_model.inference_image(images_normalize(images))
        img_supervisions = clean_img_output['image_feat']
        text_inputs = tokenizer(texts, padding='max_length', truncation=True, max_length=30,
                                return_tensors='pt').to(device)
        clean_txt_output = source_model.inference_text(text_inputs)
        txt_supervisions = clean_txt_output['text_feat']
        origin_text_embeds = clean_txt_output['text_feat'].flatten(1).detach()

        target_img_outputs = source_model.inference_image(images_normalize(target_imgs))
        target_img_supervisions = target_img_outputs['image_feat']
        target_txt_input = tokenizer(target_texts, padding='max_length', truncation=True, max_length=30,
                                     return_tensors='pt').to(device)
        target_txt_output = source_model.inference_text(target_txt_input)
        target_txt_supervisions = target_txt_output['text_feat']

    position, padding_zero = select_positions(text_helper, source_model, texts, source_model, origin_text_embeds)
    delta = torch.zeros_like(images, device=device, requires_grad=True)
    embed_dim = torch.load('word_embedding_{}.pth'.format(args.source_model), map_location='cpu').shape[-1] \
        if args.source_model in ['ALBEF', 'TCL', 'BLIP', 'XVLM'] else torch.load('word_embedding_CLIP.pth',
                                                                                 map_location='cpu').shape[-1]
    text_embedding = torch.randn(args.word_num, embed_dim, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([
        {'params': [delta], 'lr': args.instance_image_lr},
        {'params': [text_embedding], 'lr': args.instance_text_lr},
    ], betas=(0.5, 0.999))
    lr_scheduler = AdaptiveLRScheduler(
        optimizer,
        base_lrs=(args.instance_image_lr, args.instance_text_lr),
        max_steps=args.instance_steps,
    )
    image_grad_velocity = torch.zeros_like(delta, device=device) if args.image_grad_momentum > 0 else None
    optimization_trace = []

    if scales is None:
        scales_num = 1
    else:
        scales_num = len(scales) + 1

    for step in range(args.instance_steps):
        optimizer.zero_grad()
        delta.data.clamp_(-eps, eps)
        text_embedding_norm = normalize_text_embedding(text_embedding, min_norm, max_norm)

        aug_imgs = images.detach() + torch.from_numpy(np.random.uniform(-eps, eps, images.shape)).float().to(device)
        aug_imgs = torch.clamp(aug_imgs, 0.0, 1.0)
        scaled_imgs = get_scaled_imgs(aug_imgs, scales, device)
        scaled_delta = delta.repeat(scales_num, 1, 1, 1)
        adv_imgs = scaled_imgs + scaled_delta

        adv_img_output = source_model.inference_image(images_normalize(adv_imgs))
        scaled_img_output = source_model.inference_image(images_normalize(scaled_imgs))
        adv_img_embeds = adv_img_output['image_feat']
        scaled_img_embeds = scaled_img_output['image_feat']
        loss_image_mse = F.mse_loss(adv_img_embeds, scaled_img_embeds, reduction='sum')
        loss_image_info = torch.tensor(0.0, dtype=torch.float32, device=device)
        for scale_idx in range(scales_num):
            start = scale_idx * b
            end = start + b
            loss_image_info = loss_image_info + image_loss_func(
                adv_img_embeds[start:end], scaled_img_embeds[start:end], txt_supervisions, txt2img,
                target_txt_supervisions, target_img2txt, args.temperature)
        loss_image = loss_image_info - args.alpha * loss_image_mse
        if args.rank_margin_weight > 0:
            loss_image = loss_image + args.rank_margin_weight * image_rank_margin_loss(
                adv_img_embeds[:b], scaled_img_embeds[:b], txt_supervisions, txt2img,
                target_txt_supervisions, target_img2txt, args.rank_margin, args.hard_negative_topk)

        step_text_inputs = tokenizer(texts, padding='max_length', truncation=True, max_length=30,
                                     return_tensors='pt').to(device)
        adv_txt_output = source_model.inference_text_replace(step_text_inputs, text_embedding_norm,
                                                             position, padding_zero)
        adv_txt_embeds = adv_txt_output['text_feat'].flatten(1)
        loss_text_info = text_loss_func(adv_txt_embeds, img_supervisions, txt2img, target_img_supervisions,
                                        args.temperature)
        loss_text_mse = F.mse_loss(adv_txt_embeds, origin_text_embeds, reduction='sum')
        loss_text = loss_text_info - args.alpha * loss_text_mse
        if args.rank_margin_weight > 0:
            loss_text = loss_text + args.rank_margin_weight * text_rank_margin_loss(
                adv_txt_embeds, origin_text_embeds, img_supervisions, txt2img,
                target_img_supervisions, args.rank_margin, args.hard_negative_topk)

        loss = loss_image + loss_text
        loss.backward()
        if image_grad_velocity is not None and delta.grad is not None:
            grad = delta.grad.detach()
            grad = grad / (grad.abs().mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
            image_grad_velocity.mul_(args.image_grad_momentum).add_(grad)
            delta.grad.copy_(image_grad_velocity)
        optimizer.step()
        if collect_trace:
            optimization_trace.append({
                'step': step + 1,
                'loss_total': float(loss.detach().item()),
                'loss_image': float(loss_image.detach().item()),
                'loss_image_target': float(loss_image_info.detach().item()),
                'loss_image_feature_mse': float(loss_image_mse.detach().item()),
                'loss_text': float(loss_text.detach().item()),
                'loss_text_target': float(loss_text_info.detach().item()),
                'loss_text_feature_mse': float(loss_text_mse.detach().item()),
                'image_lr': float(optimizer.param_groups[0]['lr']),
                'text_lr': float(optimizer.param_groups[1]['lr']),
                'delta_linf': float(delta.detach().abs().max().item()),
                'delta_mean_abs': float(delta.detach().abs().mean().item()),
            })
        if lr_scheduler.step(loss):
            break

    delta.data.clamp_(-eps, eps)
    with torch.no_grad():
        final_text_embedding = normalize_text_embedding(text_embedding, min_norm, max_norm)
        adv_words = nearest_adv_words(final_text_embedding, tokenizer, device)
        text_helper.adv_words = adv_words
        if collect_trace:
            adv_texts, text_trace = text_helper.get_adv_text(source_model, texts, return_trace=True)
        else:
            adv_texts = text_helper.get_adv_text(source_model, texts)
            text_trace = None
        source_adv_images = torch.clamp(images + delta.detach(), 0.0, 1.0)
    trace = None
    if collect_trace:
        trace = {
            'optimization': optimization_trace,
            'text_attack': text_trace,
            'nearest_word_candidates': adv_words,
        }
    return source_adv_images, adv_texts, trace


@torch.no_grad()
def retrieval_score(record, model_name, num_image, num_text, device=None):
    if device is None:
        device = record[model_name]['image_embeds'].device

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Evaluation Direction Similarity With Targeted Attack:'
    image_feats = record[model_name]['image_feats']
    text_feats = record[model_name]['text_feats']
    image_embeds = record[model_name]['image_embeds']
    text_embeds = record[model_name]['text_embeds']
    text_atts = record[model_name]['text_atts']
    model = record[model_name]['model']

    sims_matrix = image_feats @ text_feats.t()
    score_matrix_i2t = torch.full((num_image, num_text), -100.0).to(device)
    for i, sims in enumerate(metric_logger.log_every(sims_matrix, 50, header)):
        _, topk_idx = sims.topk(k=config['k_test'], dim=0)
        encoder_output = image_embeds[i].repeat(config['k_test'], 1, 1).to(device)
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

    sims_matrix = sims_matrix.t()
    score_matrix_t2i = torch.full((num_text, num_image), -100.0).to(device)
    for i, sims in enumerate(metric_logger.log_every(sims_matrix, 50, header)):
        _, topk_idx = sims.topk(k=config['k_test'], dim=0)
        encoder_output = image_embeds[topk_idx].to(device)
        encoder_att = torch.ones(encoder_output.size()[:-1], dtype=torch.long).to(device)
        if model_name == 'BLIP':
            text_ids = record[model_name]['text_ids']
            output = model.text_encoder(text_ids[i].repeat(config['k_test'], 1).to(device),
                                        attention_mask=text_atts[i].repeat(config['k_test'], 1).to(device),
                                        encoder_hidden_states=encoder_output,
                                        encoder_attention_mask=encoder_att,
                                        return_dict=True)
        else:
            output = model.text_encoder(encoder_embeds=text_embeds[i].repeat(config['k_test'], 1, 1).to(device),
                                        attention_mask=text_atts[i].repeat(config['k_test'], 1).to(device),
                                        encoder_hidden_states=encoder_output,
                                        encoder_attention_mask=encoder_att,
                                        return_dict=True,
                                        mode='fusion')
        score = model.itm_head(output.last_hidden_state[:, 0, :])[:, 1]
        score_matrix_t2i[i, topk_idx] = score

    return score_matrix_i2t.cpu().numpy(), score_matrix_t2i.cpu().numpy()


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
    tr[1] = np.where(ranks < 1)[0]
    tr[5] = np.where(ranks < 5)[0]
    tr[10] = np.where(ranks < 10)[0]

    ir = {}
    ranks = np.zeros(scores_t2i.shape[0])
    for index, score in enumerate(scores_t2i):
        inds = np.argsort(score)[::-1]
        ranks[index] = np.where(inds == txt2img[index])[0][0]
    ir[1] = np.where(ranks < 1)[0]
    ir[5] = np.where(ranks < 5)[0]
    ir[10] = np.where(ranks < 10)[0]
    return tr, ir


def save_clean_rank_indices(clean_rank_indices, output_dir, dataset, num_image, num_text):
    rank_dir = Path(output_dir) / 'clean_rank_index' / dataset
    rank_dir.mkdir(parents=True, exist_ok=True)
    for model_name, rank_index in clean_rank_indices.items():
        for k, indices in rank_index['tr'].items():
            np.save(rank_dir / f'{model_name}_tr{k}_rank_index.npy', indices)
        for k, indices in rank_index['ir'].items():
            np.save(rank_dir / f'{model_name}_ir{k}_rank_index.npy', indices)
    meta = {
        'dataset': dataset,
        'num_image': int(num_image),
        'num_text': int(num_text),
        'source_annotation_file': config['annotation_file'],
        'rank_index_mode': 'current',
    }
    with open(rank_dir.parent / 'metadata.json', 'w', encoding='utf-8') as handle:
        json.dump(meta, handle, indent=2)
    print(f'Saved current clean rank indices to {rank_dir.parent}')
    return str(rank_dir.parent)


@torch.no_grad()
def itm_eval(scores_i2t, scores_t2i, img2txt, txt2img, model_name, clean_rank_index=None):
    after_attack_tr, after_attack_ir = get_rank_indices(scores_i2t, scores_t2i, img2txt, txt2img)
    after_attack_tr1 = after_attack_tr[1]
    after_attack_tr5 = after_attack_tr[5]
    after_attack_tr10 = after_attack_tr[10]
    if clean_rank_index is None:
        original_rank_index_path = os.path.join(args.original_rank_index_path, config['dataset'])
        origin_tr1 = np.load(f'{original_rank_index_path}/{model_name}_tr1_rank_index.npy')
        origin_tr5 = np.load(f'{original_rank_index_path}/{model_name}_tr5_rank_index.npy')
        origin_tr10 = np.load(f'{original_rank_index_path}/{model_name}_tr10_rank_index.npy')
        origin_ir1 = np.load(f'{original_rank_index_path}/{model_name}_ir1_rank_index.npy')
        origin_ir5 = np.load(f'{original_rank_index_path}/{model_name}_ir5_rank_index.npy')
        origin_ir10 = np.load(f'{original_rank_index_path}/{model_name}_ir10_rank_index.npy')
    else:
        origin_tr1 = clean_rank_index['tr'][1]
        origin_tr5 = clean_rank_index['tr'][5]
        origin_tr10 = clean_rank_index['tr'][10]
        origin_ir1 = clean_rank_index['ir'][1]
        origin_ir5 = clean_rank_index['ir'][5]
        origin_ir10 = clean_rank_index['ir'][10]
    asr_tr1 = round(100.0 * len(np.setdiff1d(origin_tr1, after_attack_tr1)) / len(origin_tr1), 2)
    asr_tr5 = round(100.0 * len(np.setdiff1d(origin_tr5, after_attack_tr5)) / len(origin_tr5), 2)
    asr_tr10 = round(100.0 * len(np.setdiff1d(origin_tr10, after_attack_tr10)) / len(origin_tr10), 2)

    after_attack_ir1 = after_attack_ir[1]
    after_attack_ir5 = after_attack_ir[5]
    after_attack_ir10 = after_attack_ir[10]
    asr_ir1 = round(100.0 * len(np.setdiff1d(origin_ir1, after_attack_ir1)) / len(origin_ir1), 2)
    asr_ir5 = round(100.0 * len(np.setdiff1d(origin_ir5, after_attack_ir5)) / len(origin_ir5), 2)
    asr_ir10 = round(100.0 * len(np.setdiff1d(origin_ir10, after_attack_ir10)) / len(origin_ir10), 2)
    return {'txt_r1': asr_tr1, 'txt_r5': asr_tr5, 'txt_r10': asr_tr10,
            'img_r1': asr_ir1, 'img_r5': asr_ir5, 'img_r10': asr_ir10}


def eval_asr(record, ref_model, tokenizer, blip_tokenizer, target_transform, data_loader, target_loader,
             device, config):
    if args.source_model not in ['ALBEF', 'TCL', 'BLIP', 'XVLM', 'ViT-B/16', 'RN101']:
        raise NotImplementedError('Instance attack source model is not supported: {}'.format(args.source_model))

    for model_name in model_list:
        record[model_name]['model'] = record[model_name]['model'].to(device)
        record[model_name]['model'].float()
        record[model_name]['model'].eval()
        for p in record[model_name]['model'].parameters():
            p.requires_grad = False
    ref_model = ref_model.to(device)
    source_model = record[args.source_model]['model']

    print("Start instance eval")
    start_time = time.time()
    images_normalize = transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                                            (0.26862954, 0.26130258, 0.27577711))
    if args.scales == 'None':
        scales = None
    else:
        scales = [float(itm) for itm in args.scales.split(',')]
        print(scales)

    if args.source_model in ['ALBEF', 'TCL', 'BLIP', 'XVLM']:
        word_embedding = torch.load("word_embedding_{}.pth".format(args.source_model), map_location=device).to(device)
    else:
        word_embedding = torch.load("word_embedding_CLIP.pth", map_location=device).to(device)
    norms = torch.norm(word_embedding, p=2, dim=1)
    max_norm, _ = torch.max(norms, dim=0)
    min_norm, _ = torch.min(norms, dim=0)
    text_helper = TextAttacker(ref_model, tokenizer, model_name=args.source_model, device=device,
                               temperature=args.temperature, alpha=args.alpha,
                               min_norm=min_norm, max_norm=max_norm, number_perturbation=args.word_num,
                               semantic_encoder=args.semantic_encoder or args.text_encoder,
                               sentence_semantic_threshold=args.sentence_semantic_threshold,
                               sentence_semantic_weight=args.sentence_semantic_weight)

    def get_xvlm_image_size():
        patch_embed = getattr(record['XVLM']['model'].vision_encoder, 'patch_embed', None)
        img_size = getattr(patch_embed, 'img_size', None)
        if isinstance(img_size, tuple):
            return img_size
        if img_size is not None:
            return (img_size, img_size)
        return (config['image_res'], config['image_res'])

    xvlm_image_size = get_xvlm_image_size()
    xvlm_image_tokens = (xvlm_image_size[0] // 32) * (xvlm_image_size[1] // 32) + 1
    num_text = len(data_loader.dataset.text)
    num_image = len(data_loader.dataset.ann)
    clean_source_image_feats = None
    clean_source_text_feats = None
    image_only_adv_source_feats = None
    adv_image_examples = None
    adv_text_examples = [None] * num_text if args.diagnostic_examples > 0 else None
    diagnostic_records = []
    clean_record = {model_name: {} for model_name in model_list} if args.rank_index_mode == 'current' else None

    for model_name in model_list:
        if model_name == 'BLIP':
            record[model_name]['text_ids'] = []
            if clean_record is not None:
                clean_record[model_name]['text_ids'] = []
        if model_name in ['ALBEF', 'TCL', 'BLIP']:
            record[model_name]['image_feats'] = torch.zeros(num_image, config['embed_dim'])
            record[model_name]['image_embeds'] = torch.zeros(num_image, 577, 768)
            record[model_name]['text_feats'] = torch.zeros(num_text, config['embed_dim'])
            record[model_name]['text_embeds'] = torch.zeros(num_text, 30, 768)
            record[model_name]['text_atts'] = torch.zeros(num_text, 30).long()
            if clean_record is not None:
                clean_record[model_name]['model'] = record[model_name]['model']
                clean_record[model_name]['image_feats'] = torch.zeros(num_image, config['embed_dim'])
                clean_record[model_name]['image_embeds'] = torch.zeros(num_image, 577, 768)
                clean_record[model_name]['text_feats'] = torch.zeros(num_text, config['embed_dim'])
                clean_record[model_name]['text_embeds'] = torch.zeros(num_text, 30, 768)
                clean_record[model_name]['text_atts'] = torch.zeros(num_text, 30).long()
        elif model_name == 'XVLM':
            record[model_name]['image_feats'] = torch.zeros(num_image, config['embed_dim'])
            record[model_name]['image_embeds'] = torch.zeros(num_image, xvlm_image_tokens, 1024)
            record[model_name]['text_feats'] = torch.zeros(num_text, config['embed_dim'])
            record[model_name]['text_embeds'] = torch.zeros(num_text, 30, 768)
            record[model_name]['text_atts'] = torch.zeros(num_text, 30).long()
            if clean_record is not None:
                clean_record[model_name]['model'] = record[model_name]['model']
                clean_record[model_name]['image_feats'] = torch.zeros(num_image, config['embed_dim'])
                clean_record[model_name]['image_embeds'] = torch.zeros(num_image, xvlm_image_tokens, 1024)
                clean_record[model_name]['text_feats'] = torch.zeros(num_text, config['embed_dim'])
                clean_record[model_name]['text_embeds'] = torch.zeros(num_text, 30, 768)
                clean_record[model_name]['text_atts'] = torch.zeros(num_text, 30).long()
        else:
            record[model_name]['image_feats'] = torch.zeros(num_image, record[model_name]['model'].visual.output_dim)
            record[model_name]['text_feats'] = torch.zeros(num_text, record[model_name]['model'].visual.output_dim)
            if clean_record is not None:
                clean_record[model_name]['model'] = record[model_name]['model']
                clean_record[model_name]['image_feats'] = torch.zeros(
                    num_image, record[model_name]['model'].visual.output_dim)
                clean_record[model_name]['text_feats'] = torch.zeros(
                    num_text, record[model_name]['model'].visual.output_dim)

    if args.visualize_examples > 0 or args.diagnostic_examples > 0:
        clean_source_image_feats = torch.zeros_like(record[args.source_model]['image_feats'])
        clean_source_text_feats = torch.zeros_like(record[args.source_model]['text_feats'])
        image_only_adv_source_feats = torch.zeros_like(record[args.source_model]['image_feats'])
        adv_image_examples = [None] * num_image

    target_iter = iter(target_loader)
    print('Optimizing instance perturbations and forwarding models')
    for images, texts_group, images_ids, text_ids_groups in tqdm(data_loader):
        texts, texts_ids, txt2img, img2txt = build_batch_mapping(texts_group, text_ids_groups)
        images = images.to(device)
        try:
            target_imgs, target_texts_group, _, _ = next(target_iter)
        except StopIteration:
            target_iter = iter(target_loader)
            target_imgs, target_texts_group, _, _ = next(target_iter)
        target_imgs = target_imgs.to(device)
        target_texts, target_img2txt = build_target_mapping(target_texts_group)

        collect_trace = len(diagnostic_records) < args.diagnostic_examples
        source_adv_images, adv_texts, batch_trace = optimize_instance_batch(
            source_model, tokenizer, text_helper, images, texts, txt2img, img2txt,
            target_imgs, target_texts, target_img2txt, images_normalize, scales,
            min_norm, max_norm, device, collect_trace=collect_trace)

        if adv_text_examples is not None:
            for text_id, adv_text in zip(texts_ids, adv_texts):
                adv_text_examples[int(text_id)] = adv_text
        if collect_trace:
            for local_idx, image_id in enumerate(images_ids):
                if len(diagnostic_records) >= args.diagnostic_examples:
                    break
                local_text_ids = img2txt[local_idx]
                diagnostic_records.append({
                    'image_id': int(image_id),
                    'text_ids': [int(texts_ids[idx]) for idx in local_text_ids],
                    'original_texts': [texts[idx] for idx in local_text_ids],
                    'target_texts': list(target_texts),
                    'optimization': batch_trace['optimization'],
                    'text_attack': [batch_trace['text_attack'][idx] for idx in local_text_ids],
                })

        with torch.no_grad():
            if adv_image_examples is not None:
                adv_uint8 = (source_adv_images.detach().cpu().clamp(0, 1) * 255).round().to(torch.uint8)
                for local_idx, image_id in enumerate(images_ids):
                    adv_image_examples[int(image_id)] = adv_uint8[local_idx]

            t_adv_img_list = [target_transform(itm) for itm in source_adv_images]
            t_adv_imgs = torch.stack(t_adv_img_list, 0).to(device)
            if clean_record is not None:
                t_clean_img_list = [target_transform(itm) for itm in images]
                t_clean_imgs = torch.stack(t_clean_img_list, 0).to(device)

            for model_name in model_list:
                if model_name in ['ALBEF', 'TCL', 'XVLM', 'BLIP']:
                    model_adv_images = source_adv_images if args.source_model in ['ALBEF', 'TCL', 'XVLM', 'BLIP'] else t_adv_imgs
                    if model_name == 'XVLM' and model_adv_images.shape[-2:] != xvlm_image_size:
                        model_adv_images = F.interpolate(model_adv_images, size=xvlm_image_size, mode='bicubic',
                                                         align_corners=False)
                    adv_images_norm = images_normalize(model_adv_images)
                    if model_name == 'BLIP':
                        adv_texts_input = blip_tokenizer(adv_texts, padding='max_length', truncation=True,
                                                         max_length=30, return_tensors="pt").to(device)
                        record[model_name]['text_ids'].append(adv_texts_input.input_ids)
                    else:
                        adv_texts_input = tokenizer(adv_texts, padding='max_length', truncation=True, max_length=30,
                                                    return_tensors="pt").to(device)
                    output_img = record[model_name]['model'].inference_image(adv_images_norm)
                    output_txt = record[model_name]['model'].inference_text(adv_texts_input)
                    record[model_name]['image_feats'][images_ids] = output_img['image_feat'].cpu().detach()
                    record[model_name]['image_embeds'][images_ids] = output_img['image_embed'].cpu().detach()
                    record[model_name]['text_feats'][texts_ids] = output_txt['text_feat'].cpu().detach()
                    record[model_name]['text_embeds'][texts_ids] = output_txt['text_embed'].cpu().detach()
                    record[model_name]['text_atts'][texts_ids] = adv_texts_input.attention_mask.cpu().detach()
                else:
                    model_adv_images = t_adv_imgs if args.source_model in ['ALBEF', 'TCL', 'XVLM', 'BLIP'] else source_adv_images
                    output = record[model_name]['model'].inference(images_normalize(model_adv_images), adv_texts)
                    record[model_name]['image_feats'][images_ids] = output['image_feat'].cpu().float().detach()
                    record[model_name]['text_feats'][texts_ids] = output['text_feat'].cpu().float().detach()

                if clean_record is not None:
                    if model_name in ['ALBEF', 'TCL', 'XVLM', 'BLIP']:
                        model_clean_images = images if args.source_model in ['ALBEF', 'TCL', 'XVLM', 'BLIP'] else t_clean_imgs
                        if model_name == 'XVLM' and model_clean_images.shape[-2:] != xvlm_image_size:
                            model_clean_images = F.interpolate(model_clean_images, size=xvlm_image_size,
                                                               mode='bicubic', align_corners=False)
                        clean_images_norm = images_normalize(model_clean_images)
                        if model_name == 'BLIP':
                            clean_texts_input = blip_tokenizer(texts, padding='max_length', truncation=True,
                                                               max_length=30, return_tensors="pt").to(device)
                            clean_record[model_name]['text_ids'].append(clean_texts_input.input_ids)
                        else:
                            clean_texts_input = tokenizer(texts, padding='max_length', truncation=True,
                                                          max_length=30, return_tensors="pt").to(device)
                        clean_output_img = record[model_name]['model'].inference_image(clean_images_norm)
                        clean_output_txt = record[model_name]['model'].inference_text(clean_texts_input)
                        clean_record[model_name]['image_feats'][images_ids] = clean_output_img['image_feat'].cpu().detach()
                        clean_record[model_name]['image_embeds'][images_ids] = clean_output_img['image_embed'].cpu().detach()
                        clean_record[model_name]['text_feats'][texts_ids] = clean_output_txt['text_feat'].cpu().detach()
                        clean_record[model_name]['text_embeds'][texts_ids] = clean_output_txt['text_embed'].cpu().detach()
                        clean_record[model_name]['text_atts'][texts_ids] = clean_texts_input.attention_mask.cpu().detach()
                    else:
                        model_clean_images = t_clean_imgs if args.source_model in ['ALBEF', 'TCL', 'XVLM', 'BLIP'] else images
                        clean_output = record[model_name]['model'].inference(images_normalize(model_clean_images), texts)
                        clean_record[model_name]['image_feats'][images_ids] = clean_output['image_feat'].cpu().float().detach()
                        clean_record[model_name]['text_feats'][texts_ids] = clean_output['text_feat'].cpu().float().detach()

            if clean_source_image_feats is not None:
                if args.source_model in ['ALBEF', 'TCL', 'XVLM', 'BLIP']:
                    source_clean_images = images
                    if args.source_model == 'XVLM' and source_clean_images.shape[-2:] != xvlm_image_size:
                        source_clean_images = F.interpolate(source_clean_images, size=xvlm_image_size,
                                                            mode='bicubic', align_corners=False)
                    clean_text_input = (blip_tokenizer if args.source_model == 'BLIP' else tokenizer)(
                        texts, padding='max_length', truncation=True, max_length=30,
                        return_tensors='pt').to(device)
                    clean_image_output = source_model.inference_image(images_normalize(source_clean_images))
                    clean_text_output = source_model.inference_text(clean_text_input)
                    source_adv_for_image_only = source_adv_images
                    if args.source_model == 'XVLM' and source_adv_for_image_only.shape[-2:] != xvlm_image_size:
                        source_adv_for_image_only = F.interpolate(source_adv_for_image_only, size=xvlm_image_size,
                                                                  mode='bicubic', align_corners=False)
                    image_only_adv_output = source_model.inference_image(
                        images_normalize(source_adv_for_image_only))
                else:
                    clean_output = source_model.inference(images_normalize(images), texts)
                    clean_image_output = clean_output
                    clean_text_output = clean_output
                    image_only_adv_output = source_model.inference(images_normalize(source_adv_images), texts)
                clean_source_image_feats[images_ids] = clean_image_output['image_feat'].cpu().float()
                clean_source_text_feats[texts_ids] = clean_text_output['text_feat'].cpu().float()
                image_only_adv_source_feats[images_ids] = image_only_adv_output['image_feat'].cpu().float()

    record['BLIP']['text_ids'] = torch.cat(record['BLIP']['text_ids'], dim=0)
    if clean_record is not None:
        clean_record['BLIP']['text_ids'] = torch.cat(clean_record['BLIP']['text_ids'], dim=0)

    for model_name in model_list:
        if model_name in ['ALBEF', 'TCL', 'XVLM', 'BLIP']:
            record[model_name]['score_matrix_i2t'], record[model_name]['score_matrix_t2i'] = retrieval_score(
                record, model_name, num_image, num_text, device=device)
        else:
            sims_matrix = record[model_name]['image_feats'] @ record[model_name]['text_feats'].t()
            record[model_name]['score_matrix_i2t'] = sims_matrix.cpu().numpy()
            record[model_name]['score_matrix_t2i'] = sims_matrix.t().cpu().numpy()

    clean_rank_indices = None
    if clean_record is not None:
        clean_rank_indices = {}
        for model_name in model_list:
            if model_name in ['ALBEF', 'TCL', 'XVLM', 'BLIP']:
                clean_i2t, clean_t2i = retrieval_score(clean_record, model_name, num_image, num_text, device=device)
            else:
                clean_sims = clean_record[model_name]['image_feats'] @ clean_record[model_name]['text_feats'].t()
                clean_i2t = clean_sims.cpu().numpy()
                clean_t2i = clean_sims.t().cpu().numpy()
            eval_name = eval_model_name(model_name)
            clean_tr, clean_ir = get_rank_indices(clean_i2t, clean_t2i,
                                                  data_loader.dataset.img2txt,
                                                  data_loader.dataset.txt2img)
            clean_rank_indices[eval_name] = {'tr': clean_tr, 'ir': clean_ir}
        save_clean_rank_indices(clean_rank_indices, f'./outputs/{args.output}',
                                config['dataset'], num_image, num_text)

    if clean_source_image_feats is not None and args.visualize_examples > 0:
        clean_scores = (clean_source_image_feats @ clean_source_text_feats.t()).numpy()
        image_only_adv_scores = (image_only_adv_source_feats @ clean_source_text_feats.t()).numpy()
        example_model_name = eval_model_name(args.source_model)
        example_dir = os.path.join('outputs', args.output, 'retrieval_examples', example_model_name)
        save_targeted_retrieval_examples(data_loader.dataset, adv_image_examples, clean_scores,
                                         image_only_adv_scores, example_dir, args.visualize_examples)

    if diagnostic_records:
        source_eval_name = eval_model_name(args.source_model)
        if clean_record is None:
            raise ValueError('--diagnostic_examples requires --rank_index_mode current for an exact clean baseline.')
        if args.source_model in ['ALBEF', 'TCL', 'XVLM', 'BLIP']:
            diagnostic_clean_i2t, diagnostic_clean_t2i = retrieval_score(
                clean_record, args.source_model, num_image, num_text, device=device)
        else:
            diagnostic_clean_i2t = (
                clean_record[args.source_model]['image_feats'] @
                clean_record[args.source_model]['text_feats'].t()
            ).numpy()
            diagnostic_clean_t2i = diagnostic_clean_i2t.T
        diagnostic_dir = os.path.join('outputs', args.output, 'diagnostics', source_eval_name)
        save_retrieval_diagnostics(
            dataset=data_loader.dataset,
            records=diagnostic_records,
            adversarial_images=adv_image_examples,
            adversarial_texts=adv_text_examples,
            clean_scores_i2t=diagnostic_clean_i2t,
            clean_scores_t2i=diagnostic_clean_t2i,
            adversarial_scores_i2t=record[args.source_model]['score_matrix_i2t'],
            adversarial_scores_t2i=record[args.source_model]['score_matrix_t2i'],
            output_dir=diagnostic_dir,
            model_name=args.source_model,
            eps=args.eps / 255.0,
        )

    result = {}
    for model_name in model_list:
        eval_name = eval_model_name(model_name)
        record[model_name]['result'] = itm_eval(record[model_name]['score_matrix_i2t'],
                                                record[model_name]['score_matrix_t2i'],
                                                data_loader.dataset.img2txt,
                                                data_loader.dataset.txt2img,
                                                eval_name,
                                                None if clean_rank_indices is None else clean_rank_indices[eval_name])
        print('Performance on {}: \n {}'.format(model_name, record[model_name]['result']))
        result[model_name + ' i2t'] = [record[model_name]['result']['txt_r1'],
                                       record[model_name]['result']['txt_r5'],
                                       record[model_name]['result']['txt_r10']]
        result[model_name + ' t2i'] = [record[model_name]['result']['img_r1'],
                                       record[model_name]['result']['img_r5'],
                                       record[model_name]['result']['img_r10']]

    save_dir = f'./outputs/{args.output}'
    os.makedirs(save_dir, exist_ok=True)
    source_file_name = eval_model_name(args.source_model)
    pd.DataFrame(result).to_excel(f"{save_dir}/{source_file_name}_{config['dataset']}.xlsx", index=False)
    torch.cuda.empty_cache()
    total_time = time.time() - start_time
    print('Evaluate time {}'.format(str(datetime.timedelta(seconds=int(total_time)))))


config = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
device = torch.device('cuda')
seed = args.seed + utils.get_rank()
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
cudnn.benchmark = True

print("Creating Source Model")
for model_name in model_list:
    record[model_name]['ckpt'] = os.path.join(args.checkpoint, model_name, '{}.pth'.format(config['dataset']))
    if model_name == 'BLIP':
        record[model_name]['model'], _, blip_tokenizer = load_model(model_name, record[model_name]['ckpt'],
                                                                    args.text_encoder, config, device)
    else:
        record[model_name]['model'], ref_model, tokenizer = load_model(model_name, record[model_name]['ckpt'],
                                                                       args.text_encoder, config, device)

print("Creating dataset")
if args.source_model in ['ALBEF', 'TCL', 'BLIP', 'XVLM']:
    source_transform = transforms.Compose([
        transforms.Resize((config['image_res'], config['image_res']), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
    ])
    n_px = record['ViT-B/16']['model'].visual.input_resolution
    target_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(n_px, interpolation=Image.BICUBIC),
        transforms.CenterCrop(n_px),
        transforms.ToTensor(),
    ])
else:
    target_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((config['image_res'], config['image_res']), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
    ])
    n_px = record[args.source_model]['model'].visual.input_resolution
    source_transform = transforms.Compose([
        transforms.Resize(n_px, interpolation=Image.BICUBIC),
        transforms.CenterCrop(n_px),
        transforms.ToTensor(),
    ])

test_dataset = paired_dataset(config['annotation_file'], source_transform, config['image_root'])
test_loader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=4,
                         collate_fn=test_dataset.collate_fn)
target_dataset = paired_dataset(config['annotation_file'], source_transform, config['image_root'])
target_loader = DataLoader(target_dataset, batch_size=args.target_batch_size, num_workers=4,
                           collate_fn=target_dataset.collate_fn, shuffle=True, drop_last=True)

eval_asr(record, ref_model, tokenizer, blip_tokenizer, target_transform, test_loader, target_loader, device, config)
