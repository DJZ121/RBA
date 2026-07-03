import argparse
import datetime
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import ruamel.yaml as yaml
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import BertTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import utils
from adaptive_optimization import AdaptiveLRScheduler
from text_perturbation import TextAttacker
from models.blip_model.blip_vqa import blip_vqa
from models.xvlm_model.model_vqa import XVLM
from utils import get_filter_words


parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/CPGC_vqav2_smoke.yaml")
parser.add_argument("--seed", default=42, type=int)
parser.add_argument("--batch_size", default=1, type=int)
parser.add_argument("--target_batch_size", default=1, type=int)
parser.add_argument("--text_encoder", default="bert-base-uncased")
parser.add_argument("--checkpoint", default="/home/djz/disk8t/djz/dataset_model/model/XVLM/vqa/model_state_epoch_9.th")
parser.add_argument("--source_model", default="XVLM")
parser.add_argument("--eval_models", default="XVLM")
parser.add_argument("--eval_checkpoints", default="")
parser.add_argument("--annotation_file", default="/home/djz/disk8t/djz/dataset_model/data/albef_downstream/vqa_val.json")
parser.add_argument("--answer_list", default="/home/djz/disk8t/djz/dataset_model/data/albef_downstream/answer_list.json")
parser.add_argument("--image_root", default="/home/djz/disk8t/djz/dataset_model/data/mscoco/images")
parser.add_argument("--output", default="result_vqav2_instance")
parser.add_argument("--eps", type=int, default=12)
parser.add_argument("--scales", default="0.5,0.75,1.25,1.5")
parser.add_argument("--word_num", type=int, default=1)
parser.add_argument("--alpha", type=float, default=0.1)
parser.add_argument("--instance_steps", type=int, default=40)
parser.add_argument("--instance_image_lr", type=float, default=0.003)
parser.add_argument("--instance_text_lr", type=float, default=0.01)
parser.add_argument("--answer_topk", type=int, default=128)
parser.add_argument("--answer_max_length", type=int, default=10)
parser.add_argument("--max_samples", type=int, default=0)
parser.add_argument("--visualize_examples", type=int, default=6)
args = parser.parse_args()


filter_words = get_filter_words()


def pre_question(question, max_words=30):
    return " ".join(question.lower().strip().split()[:max_words])


class VQAv2Dataset(Dataset):
    def __init__(self, annotation_file, image_root, transform, max_samples=0):
        self.image_root = Path(image_root)
        self.transform = transform
        raw_items = json.load(open(annotation_file, "r", encoding="utf-8"))
        self.items = []
        for item in raw_items:
            if "answer" not in item:
                continue
            rel = item["image"]
            if not (self.image_root / rel).is_file():
                continue
            answers = item["answer"] if isinstance(item["answer"], list) else [item["answer"]]
            self.items.append({
                "image": rel,
                "question": pre_question(item["question"]),
                "answers": [str(answer).lower().strip() for answer in answers],
                "question_id": item.get("question_id", len(self.items)),
            })
            if max_samples and len(self.items) >= max_samples:
                break

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        image = Image.open(self.image_root / item["image"]).convert("RGB")
        return self.transform(image), item["question"], item["answers"], index

    def collate_fn(self, batch):
        images, questions, answers, indices = zip(*batch)
        return torch.stack(images, 0), list(questions), list(answers), list(indices)


def get_scaled_imgs(imgs, scales=None, device="cuda"):
    if scales is None:
        return imgs
    ori_shape = (imgs.shape[-2], imgs.shape[-1])
    reverse_transform = transforms.Resize(ori_shape, interpolation=transforms.InterpolationMode.BICUBIC)
    result = []
    for ratio in scales:
        scale_shape = (int(ratio * ori_shape[0]), int(ratio * ori_shape[1]))
        scale_transform = transforms.Resize(scale_shape, interpolation=transforms.InterpolationMode.BICUBIC)
        scaled_imgs = imgs + torch.from_numpy(np.random.normal(0.0, 0.05, imgs.shape)).float().to(device)
        scaled_imgs = torch.clamp(scale_transform(scaled_imgs), 0.0, 1.0)
        result.append(reverse_transform(scaled_imgs))
    return torch.cat([imgs] + result, 0)


def build_xvlm_config(config, tokenizer):
    return {
        "vision_config": "models/xvlm_model/config_swinB_384.json",
        "use_clip_vit": False,
        "use_swin": True,
        "image_res": int(config.get("image_res", 384)),
        "patch_size": 32,
        "use_roberta": False,
        "text_config": "configs/config_bert.json",
        "text_encoder": args.text_encoder,
        "embed_dim": int(config.get("embed_dim", 256)),
        "temp": float(config.get("temp", 0.07)),
        "pad_token_id": int(tokenizer.pad_token_id),
        "num_dec_layers": 6,
    }


def default_vqa_checkpoint(name):
    model_type = name.split(":", 1)[0].upper()
    if model_type.startswith("XVLM"):
        return "/home/djz/disk8t/djz/dataset_model/model/XVLM/vqa/model_state_epoch_9.th"
    if model_type.startswith("BLIP"):
        return "/home/djz/disk8t/djz/dataset_model/model/BLIP/vqa.pth"
    return args.checkpoint


def load_vqa_model(name, checkpoint, xvlm_config, device):
    model_type = name.split(":", 1)[0].upper()
    if model_type.startswith("XVLM"):
        model = XVLM(xvlm_config)
        model.load_pretrained(checkpoint, xvlm_config, is_eval=True)
    elif model_type.startswith("BLIP"):
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(
                f"BLIP VQA checkpoint not found: {checkpoint}. "
                "Expected a real VQAv2 checkpoint, not a retrieval checkpoint."
            )
        model = blip_vqa(pretrained=checkpoint, image_size=480, vit="base",
                         med_config="models/blip_model/med_config.json")
    else:
        raise ValueError(
            f"Unsupported VQA model '{name}'. Runnable adapters are currently XVLM and BLIP."
        )
    model = model.to(device).float().eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


class XVLMVQARunner:
    image_size = 384

    def __init__(self, name, model, tokenizer, answer_list, device):
        self.name = name
        self.model = model
        self.tokenizer = tokenizer
        self.answer_list = answer_list
        self.device = device
        self.answer_input = tokenizer(answer_list, padding="max_length", truncation=True,
                                      max_length=args.answer_max_length, return_tensors="pt").to(device)

    def predict(self, images, questions, normalize):
        answers, top1_ids, top1_probs, states = predict_answers(
            self.model, self.tokenizer, images, questions, self.answer_input,
            self.answer_list, normalize, self.device
        )
        return answers, top1_ids, top1_probs, states


class BLIPVQARunner:
    image_size = 480

    def __init__(self, name, model, answer_list, device):
        self.name = name
        self.model = model
        self.tokenizer = model.tokenizer
        self.answer_list = answer_list
        self.device = device
        self.answer_input = self.tokenizer(answer_list, padding="max_length", truncation=True,
                                           max_length=args.answer_max_length, return_tensors="pt").to(device)
        self.answer_input.input_ids[:, 0] = self.tokenizer.bos_token_id

    def predict(self, images, questions, normalize):
        resized = F.interpolate(images, size=(self.image_size, self.image_size),
                                mode="bicubic", align_corners=False)
        model_images = normalize(resized)
        k = min(args.answer_topk, len(self.answer_list))
        top1_ids, _, topk_probs = self.model(model_images, questions, answer=self.answer_input,
                                             train=False, inference="rank", k_test=k)
        answers = [self.answer_list[int(idx)] for idx in top1_ids.detach().cpu()]
        probs = topk_probs[:, 0] if topk_probs is not None else torch.ones(len(answers), device=self.device)
        return answers, top1_ids, probs, None


def make_vqa_runner(name, model, tokenizer, answer_list, device):
    model_type = name.split(":", 1)[0].upper()
    if model_type.startswith("XVLM"):
        return XVLMVQARunner(name, model, tokenizer, answer_list, device)
    if model_type.startswith("BLIP"):
        return BLIPVQARunner(name, model, answer_list, device)
    raise ValueError(f"Unsupported VQA model '{name}'")


class XVLMVQAAdapter(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.device = next(model.parameters()).device

    def inference_text(self, text_input):
        text_embed = self.model.get_text_embeds(text_input.input_ids, text_input.attention_mask)
        return {"text_feat": text_embed}

    def inference_text_replace(self, text_input, embedding, position, padding_zero):
        text_embed = self.model.get_text_embeds(text_input.input_ids, text_input.attention_mask,
                                                replace_embedding=embedding,
                                                replace_position=position,
                                                padding_zero=padding_zero)
        return {"text_feat": text_embed}


def parse_eval_specs():
    specs = []
    if args.eval_checkpoints.strip():
        for raw in args.eval_checkpoints.split(","):
            raw = raw.strip()
            if not raw:
                continue
            if "=" in raw:
                name, checkpoint = raw.split("=", 1)
            else:
                checkpoint = raw
                name = Path(checkpoint).parent.name or Path(checkpoint).stem
            specs.append((name.strip(), checkpoint.strip()))
    else:
        for name in args.eval_models.split(","):
            name = name.strip()
            if name:
                checkpoint = args.checkpoint if name == args.source_model else default_vqa_checkpoint(name)
                specs.append((name, checkpoint))
    if args.source_model not in [name for name, _ in specs]:
        specs.insert(0, (args.source_model, args.checkpoint))
    return specs


def select_positions(text_helper, questions, net, origin_embeds, word_num):
    position, padding_zero = [], []
    for i, question in enumerate(questions):
        scores = text_helper.get_important_scores(question, net, origin_embeds[i], text_helper.batch_size,
                                                  text_helper.max_length)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        words, _, keys = text_helper._tokenize(question)
        cur_pos, cur_pad = [], []
        for word_index, _ in ranked:
            if len(cur_pos) >= word_num:
                break
            if word_index >= len(words) or words[word_index] in filter_words:
                continue
            if keys[word_index][0] > text_helper.max_length - 2:
                continue
            cur_pos.append(keys[word_index][0])
            cur_pad.append(keys[word_index][1] - keys[word_index][0] - 1)
        while len(cur_pos) < word_num:
            cur_pos.append(min(1, text_helper.max_length - 1))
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
    word_idxs = np.load("word_idx_XVLM.npy")
    word_embeddings = torch.load("word_embedding_XVLM.pth", map_location=device).to(device)
    available = word_embeddings[word_idxs]
    adv_words = []
    for embedding in text_embedding.detach():
        distances = torch.stack([torch.dist(embedding, item, p=2) for item in available])
        k = min(100, distances.size(0))
        _, indices = torch.topk(distances, k=k, largest=False, sorted=True)
        candidates = []
        for index in indices:
            min_id = word_idxs[index.item()]
            word = tokenizer._convert_id_to_token(min_id)
            if word not in filter_words:
                candidates.append(word)
        adv_words.append(candidates)
    return adv_words


def question_states(model, tokenizer, images, questions, normalize, device, replace_embedding=None,
                    position=None, padding_zero=None):
    question = tokenizer(questions, padding="max_length", truncation=True, max_length=30,
                         return_tensors="pt").to(device)
    image_embeds, image_atts = model.get_vision_embeds(normalize(images))
    question_embeds = model.get_text_embeds(question.input_ids, question.attention_mask,
                                            replace_embedding=replace_embedding,
                                            replace_position=position,
                                            padding_zero=padding_zero)
    states = model.get_cross_embeds(image_embeds, image_atts, text_embeds=question_embeds,
                                    text_atts=question.attention_mask)
    return states, question.attention_mask


def predict_answers(model, tokenizer, images, questions, answer_input, answer_list, normalize, device,
                    replace_embedding=None, position=None, padding_zero=None):
    states, atts = question_states(model, tokenizer, images, questions, normalize, device,
                                   replace_embedding, position, padding_zero)
    k = min(args.answer_topk, len(answer_list))
    topk_ids, topk_probs = model.rank_answer(states, atts, answer_input.input_ids, answer_input.attention_mask, k)
    top1_ids = topk_ids[:, 0]
    top1_probs = topk_probs[:, 0]
    answers = [answer_list[int(idx)] for idx in top1_ids.detach().cpu()]
    return answers, top1_ids, top1_probs, states


def vqa_score(prediction, answers):
    count = sum(1 for answer in answers if answer == prediction)
    return min(count / 3.0, 1.0)


def optimize_batch(model, tokenizer, text_helper, text_net, images, questions, answer_input, answer_list,
                   normalize, scales, min_norm, max_norm, device):
    eps = args.eps / 255.0
    delta = torch.zeros_like(images, device=device, requires_grad=True)
    embed_dim = torch.load("word_embedding_XVLM.pth", map_location="cpu").shape[-1]
    text_embedding = torch.randn(args.word_num, embed_dim, device=device, requires_grad=True)
    optim = torch.optim.Adam([
        {"params": [delta], "lr": args.instance_image_lr},
        {"params": [text_embedding], "lr": args.instance_text_lr},
    ], betas=(0.5, 0.999))
    lr_scheduler = AdaptiveLRScheduler(
        optim,
        base_lrs=(args.instance_image_lr, args.instance_text_lr),
        max_steps=args.instance_steps,
    )

    with torch.no_grad():
        clean_question = tokenizer(questions, padding="max_length", truncation=True, max_length=30,
                                   return_tensors="pt").to(device)
        clean_text_embeds = model.get_text_embeds(clean_question.input_ids, clean_question.attention_mask)
        origin_embeds = clean_text_embeds.flatten(1).detach()
        _, clean_target_ids, _, clean_states = predict_answers(model, tokenizer, images, questions, answer_input,
                                                               answer_list, normalize, device)
    position, padding_zero = select_positions(text_helper, questions, text_net, origin_embeds, args.word_num)

    scales_num = 1 if scales is None else len(scales) + 1
    target_ids = clean_target_ids.detach().repeat(scales_num)
    clean_states = clean_states.detach().repeat(scales_num, 1, 1)

    for _ in range(args.instance_steps):
        optim.zero_grad()
        delta.data.clamp_(-eps, eps)
        text_embedding_norm = normalize_text_embedding(text_embedding, min_norm, max_norm)
        aug_imgs = images.detach() + torch.from_numpy(np.random.uniform(-eps, eps, images.shape)).float().to(device)
        aug_imgs = torch.clamp(aug_imgs, 0.0, 1.0)
        scaled_imgs = get_scaled_imgs(aug_imgs, scales, device)
        adv_imgs = torch.clamp(scaled_imgs + delta.repeat(scales_num, 1, 1, 1), 0.0, 1.0)
        adv_states, adv_atts = question_states(model, tokenizer, adv_imgs, questions * scales_num, normalize, device,
                                               replace_embedding=text_embedding_norm,
                                               position=position * scales_num,
                                               padding_zero=padding_zero * scales_num)
        start_ids = answer_input.input_ids[0, 0].repeat(adv_states.size(0), 1)
        start_output = model.text_decoder(start_ids, encoder_hidden_states=adv_states,
                                          encoder_attention_mask=adv_atts, return_dict=True, reduction="none")
        first_token = answer_input.input_ids[:, 1]
        first_probs = F.softmax(start_output.logits[:, 0, :], dim=1).index_select(dim=1, index=first_token)
        target_prob = first_probs.gather(1, target_ids.view(-1, 1)).mean()
        mse = F.mse_loss(adv_states[:, 0, :], clean_states[:, 0, :], reduction="sum")
        loss = target_prob - args.alpha * mse
        loss.backward()
        optim.step()
        if lr_scheduler.step(loss):
            break

    delta.data.clamp_(-eps, eps)
    with torch.no_grad():
        final_embedding = normalize_text_embedding(text_embedding, min_norm, max_norm)
        adv_words = nearest_adv_words(final_embedding, tokenizer, device)
        text_helper.adv_words = adv_words
        adv_questions = text_helper.get_adv_text(text_net, questions)
        adv_images = torch.clamp(images + delta.detach(), 0.0, 1.0)
    return adv_images, adv_questions


def summarize_records(records):
    clean_total = sum(r["clean_correct"] for r in records)
    adv_total = sum(r["adv_correct"] for r in records)
    success = sum(r["attack_success"] for r in records)
    return {
        "samples": len(records),
        "clean_correct": clean_total,
        "adv_correct": adv_total,
        "attack_success": success,
        "clean_acc": round(100.0 * clean_total / max(len(records), 1), 2),
        "adv_acc": round(100.0 * adv_total / max(len(records), 1), 2),
        "asr": round(100.0 * success / max(clean_total, 1), 2),
        "mean_clean_score": round(float(np.mean([r["clean_score"] for r in records])) if records else 0.0, 4),
        "mean_adv_score": round(float(np.mean([r["adv_score"] for r in records])) if records else 0.0, 4),
    }


def tensor_to_pil(tensor, size=(280, 280)):
    tensor = tensor.detach().cpu().clamp(0.0, 1.0)
    array = (tensor.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(array).resize(size, Image.Resampling.BICUBIC)


def delta_display(clean_tensor, adv_tensor):
    delta = adv_tensor.detach().cpu() - clean_tensor.detach().cpu()
    limit = float(delta.abs().max())
    mean_abs = float(delta.abs().mean())
    if limit > 0:
        display = torch.clamp(delta / (2 * limit) + 0.5, 0, 1)
    else:
        display = torch.full_like(delta, 0.5)
    return tensor_to_pil(display), limit, mean_abs


def draw_wrapped(draw, text, xy, font, fill, width):
    x, y = xy
    line = ""
    step = font.size + 6 if hasattr(font, "size") else 18
    for word in str(text).split():
        candidate = f"{line} {word}".strip()
        if line and draw.textbbox((0, 0), candidate, font=font)[2] > width:
            draw.text((x, y), line, font=font, fill=fill)
            y += step
            line = word
        else:
            line = candidate
    if line:
        draw.text((x, y), line, font=font, fill=fill)
        y += step
    return y


def save_examples(dataset, examples, records_by_model, output_dir, count):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_records = records_by_model[args.source_model]
    source_by_index = {r["index"]: r for r in source_records}
    example_by_index = {example["index"]: example for example in examples}
    cached_indices = [example["index"] for example in examples]
    success_indices = [index for index in cached_indices if source_by_index.get(index, {}).get("attack_success")]
    selected = []
    for index in success_indices + cached_indices:
        if index in source_by_index and index not in selected:
            selected.append(index)
        if len(selected) >= count:
            break

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    title_font = ImageFont.truetype(font_path, 22) if os.path.exists(font_path) else ImageFont.load_default()
    body_font = ImageFont.truetype(font_path, 16) if os.path.exists(font_path) else ImageFont.load_default()
    small_font = ImageFont.truetype(font_path, 13) if os.path.exists(font_path) else ImageFont.load_default()
    rows, json_rows = [], []
    for rank, index in enumerate(selected, 1):
        rec = source_by_index[index]
        example = example_by_index[index]
        item = dataset.items[index]
        clean = tensor_to_pil(example["clean_image"])
        adv = tensor_to_pil(example["adv_image"])
        noise, max_delta, mean_delta = delta_display(example["clean_image"], example["adv_image"])
        row = Image.new("RGB", (1420, 385), "white")
        for x, image in zip((15, 310, 605), (clean, noise, adv)):
            row.paste(image, (x, 48))
        draw = ImageDraw.Draw(row)
        draw.text((15, 12), f"Example {rank}: {'SUCCESS' if rec['attack_success'] else 'UNCHANGED'}",
                  font=title_font, fill="#087f5b" if rec["attack_success"] else "#343a40")
        for x, label in zip((15, 310, 605), ("Clean input", "Amplified delta", "Adversarial input")):
            draw.text((x, 333), label, font=body_font, fill="#495057")
        draw.text((310, 355), f"L-inf {max_delta:.5f}, mean |delta| {mean_delta:.5f}",
                  font=small_font, fill="#495057")
        y = 54
        y = draw_wrapped(draw, f"Q: {item['question']}", (900, y), body_font, "#1864ab", 490)
        y = draw_wrapped(draw, f"Adv Q: {rec['adv_question']}", (900, y + 8), body_font, "#c92a2a", 490)
        gt = ", ".join([answer for answer, _ in Counter(item["answers"]).most_common(4)])
        y = draw_wrapped(draw, f"GT answers: {gt}", (900, y + 8), small_font, "#495057", 490)
        model_summaries = {}
        for model_name, model_records in records_by_model.items():
            model_rec = next((r for r in model_records if r["index"] == index), None)
            if model_rec is None:
                continue
            model_summaries[model_name] = {
                "clean_answer": model_rec["clean_answer"],
                "adv_answer": model_rec["adv_answer"],
                "clean_score": model_rec["clean_score"],
                "adv_score": model_rec["adv_score"],
                "attack_success": model_rec["attack_success"],
            }
            state = "SUCCESS" if model_rec["attack_success"] else "UNCHANGED"
            line = (f"{model_name}: clean '{model_rec['clean_answer']}' ({model_rec['clean_score']:.2f}), "
                    f"adv '{model_rec['adv_answer']}' ({model_rec['adv_score']:.2f}) {state}")
            y = draw_wrapped(draw, line, (900, y + 6), small_font,
                             "#087f5b" if model_rec["attack_success"] else "#495057", 490)
        rows.append(row)
        json_rows.append({
            "index": index,
            "image": item["image"],
            "question": item["question"],
            "adv_question": rec["adv_question"],
            "ground_truth_answers": item["answers"],
            "perturbation_linf": max_delta,
            "perturbation_mean_abs": mean_delta,
            "models": model_summaries,
        })

    if rows:
        sheet = Image.new("RGB", (rows[0].width, rows[0].height * len(rows)), "#dee2e6")
        for i, row in enumerate(rows):
            sheet.paste(row, (0, i * row.height))
        sheet.save(output_dir / "clean_vs_adversarial_vqa.png")
    with open(output_dir / "clean_vs_adversarial_vqa.json", "w", encoding="utf-8") as handle:
        json.dump(json_rows, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def plot_summary(results, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    labels = ["Clean VQA Acc", "Adv VQA Acc", "ASR"]
    x = np.arange(len(labels))
    width = min(0.72 / max(len(results), 1), 0.28)
    palette = ["#2F9C95", "#D56A3C", "#3568A8", "#6A4C93", "#2B8A3E"]
    for idx, result in enumerate(results):
        values = [result["clean_acc"], result["adv_acc"], result["asr"]]
        offset = (idx - (len(results) - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=result["model"], color=palette[idx % len(palette)],
                      edgecolor="white")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}",
                    ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("%")
    ax.set_title("VQAv2 Instance Attack")
    ax.legend(frameon=False)
    ax.yaxis.grid(True, color="#D7DCE2")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / "vqa_attack_summary.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / "vqa_attack_summary.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    config = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    device = torch.device("cuda")
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    tokenizer = BertTokenizer.from_pretrained(args.text_encoder)
    xvlm_config = build_xvlm_config(config, tokenizer)
    answer_list = json.load(open(args.answer_list, "r", encoding="utf-8"))

    models = {}
    for model_name, checkpoint in parse_eval_specs():
        models[model_name] = load_vqa_model(model_name, checkpoint, xvlm_config, device)
    runners = {
        model_name: make_vqa_runner(model_name, model, tokenizer, answer_list, device)
        for model_name, model in models.items()
    }
    if not args.source_model.upper().startswith("XVLM"):
        raise ValueError("VQA targeted optimization currently uses XVLM as the source attack model.")
    attack_model = models[args.source_model]
    attack_runner = runners[args.source_model]
    adapter = XVLMVQAAdapter(attack_model).to(device)

    transform = transforms.Compose([
        transforms.Resize((xvlm_config["image_res"], xvlm_config["image_res"]), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
    ])
    dataset = VQAv2Dataset(args.annotation_file, args.image_root, transform, args.max_samples)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=4, collate_fn=dataset.collate_fn)
    print(f"Loaded VQAv2: {len(dataset)} samples")

    normalize = transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                                     (0.26862954, 0.26130258, 0.27577711))
    scales = None if args.scales == "None" else [float(x) for x in args.scales.split(",")]
    word_embedding = torch.load("word_embedding_XVLM.pth", map_location=device).to(device)
    norms = torch.norm(word_embedding, p=2, dim=1)
    min_norm, max_norm = torch.min(norms), torch.max(norms)
    text_helper = TextAttacker(adapter, tokenizer, model_name="XVLM", device=device, temperature=0.1,
                               alpha=args.alpha, min_norm=min_norm, max_norm=max_norm,
                               number_perturbation=args.word_num)

    records_by_model = {model_name: [] for model_name in runners}
    examples = []
    start = time.time()
    for images, questions, answers, indices in tqdm(loader):
        images = images.to(device)
        adv_images, adv_questions = optimize_batch(attack_model, tokenizer, text_helper, adapter, images, questions,
                                                   attack_runner.answer_input, answer_list, normalize, scales,
                                                   min_norm, max_norm, device)
        if len(examples) < args.visualize_examples * 4:
            for local, index in enumerate(indices):
                examples.append({
                    "index": int(index),
                    "clean_image": images[local].detach().cpu(),
                    "adv_image": adv_images[local].detach().cpu(),
                })
                if len(examples) >= args.visualize_examples * 4:
                    break

        for model_name, runner in runners.items():
            with torch.no_grad():
                clean_answers, _, _, _ = runner.predict(images, questions, normalize)
                adv_answers, _, _, _ = runner.predict(adv_images, adv_questions, normalize)
            for local, index in enumerate(indices):
                clean_score = vqa_score(clean_answers[local], answers[local])
                adv_score = vqa_score(adv_answers[local], answers[local])
                clean_ok = clean_score > 0
                adv_ok = adv_score > 0
                records_by_model[model_name].append({
                    "model": model_name,
                    "index": int(index),
                    "question": questions[local],
                    "adv_question": adv_questions[local],
                    "clean_answer": clean_answers[local],
                    "adv_answer": adv_answers[local],
                    "clean_score": float(clean_score),
                    "adv_score": float(adv_score),
                    "clean_correct": bool(clean_ok),
                    "adv_correct": bool(adv_ok),
                    "attack_success": bool(clean_ok and not adv_ok),
                })

    results = []
    for model_name, model_records in records_by_model.items():
        result = summarize_records(model_records)
        result["model"] = model_name
        results.append(result)

    save_dir = Path("outputs") / args.output
    save_dir.mkdir(parents=True, exist_ok=True)
    flat_records = [record for model_records in records_by_model.values() for record in model_records]
    pd.DataFrame(results).to_excel(save_dir / "vqav2_summary.xlsx", index=False)
    pd.DataFrame(flat_records).to_csv(save_dir / "per_sample_predictions.csv", index=False)
    with open(save_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    save_examples(dataset, examples, records_by_model, save_dir / "vqa_examples", args.visualize_examples)
    plot_summary(results, save_dir / "paper_figures")
    print("Performance on VQAv2:")
    for result in results:
        print(result["model"], result)
    print("Evaluate time", str(datetime.timedelta(seconds=int(time.time() - start))))


if __name__ == "__main__":
    main()
