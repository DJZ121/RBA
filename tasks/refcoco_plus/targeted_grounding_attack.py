import argparse
import datetime
import importlib
import json
import os
import pickle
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
from models.model_retrieval import ALBEF as ALBEFRetrieval
from models.vit import interpolate_pos_embed
from models.xvlm_model import box_ops
from models.xvlm_model.model_bbox import XVLM
from utils import get_filter_words


parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/CPGC_refcoco_plus_smoke.yaml")
parser.add_argument("--split", default="val", choices=["train", "val", "test", "testA", "testB"])
parser.add_argument("--seed", default=42, type=int)
parser.add_argument("--batch_size", default=2, type=int)
parser.add_argument("--target_batch_size", default=2, type=int)
parser.add_argument("--text_encoder", default="bert-base-uncased")
parser.add_argument("--checkpoint", default="/home/djz/disk8t/djz/dataset_model/model/XVLM/xvlm_base.pth")
parser.add_argument("--source_model", default="XVLM")
parser.add_argument("--eval_models", default="XVLM")
parser.add_argument("--eval_checkpoints", default="")
parser.add_argument("--refcoco_root", default="/home/djz/disk8t/djz/dataset_model/data/albef_downstream/refcoco+")
parser.add_argument("--image_root", default="/home/djz/disk8t/djz/dataset_model/data/mscoco/images")
parser.add_argument("--mdetr_root", default="/home/djz/disk8t/djz/dataset_model/model/MDETR/mdetr")
parser.add_argument("--transvg_root", default="/home/djz/disk8t/djz/dataset_model/model/TransVG/TransVG")
parser.add_argument("--transvg_bert_model", default="/home/djz/.cache/huggingface/hub/models--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594")
parser.add_argument("--albef_block_num", type=int, default=8)
parser.add_argument("--albef_det_alpha", type=float, default=0.5)
parser.add_argument("--output", default="result_refcoco_plus_instance")
parser.add_argument("--eps", type=int, default=12)
parser.add_argument("--scales", default="0.5,0.75,1.25,1.5")
parser.add_argument("--word_num", type=int, default=1)
parser.add_argument("--alpha", type=float, default=0.1)
parser.add_argument("--instance_steps", type=int, default=40)
parser.add_argument("--instance_image_lr", type=float, default=0.003)
parser.add_argument("--instance_text_lr", type=float, default=0.01)
parser.add_argument("--max_samples", type=int, default=0)
parser.add_argument("--visualize_examples", type=int, default=6)
args = parser.parse_args()


filter_words = get_filter_words()


def pre_caption(text, max_words=30):
    text = text.lower().strip()
    words = text.split()
    return " ".join(words[:max_words])


class RefCOCOPlusDataset(Dataset):
    def __init__(self, ref_root, image_root, split, transform, max_samples=0):
        self.ref_root = Path(ref_root)
        self.image_root = Path(image_root)
        self.transform = transform
        refs = pickle.load(open(self.ref_root / "refs(unc).p", "rb"))
        instances = json.load(open(self.ref_root / "instances.json", "r", encoding="utf-8"))
        anns = {ann["id"]: ann for ann in instances["annotations"]}
        images = {img["id"]: img for img in instances["images"]}

        items = []
        for ref in refs:
            if ref["split"] != split:
                continue
            ann = anns.get(ref["ann_id"])
            img = images.get(ref["image_id"])
            if ann is None or img is None:
                continue
            rel = os.path.join("train2014", img["file_name"])
            if not (self.image_root / rel).is_file():
                continue
            x, y, w, h = ann["bbox"]
            target = [
                (x + w / 2.0) / img["width"],
                (y + h / 2.0) / img["height"],
                w / img["width"],
                h / img["height"],
            ]
            for sent in ref["sentences"]:
                items.append({
                    "image": rel,
                    "text": pre_caption(sent["sent"]),
                    "bbox": target,
                    "bbox_xywh": ann["bbox"],
                    "width": img["width"],
                    "height": img["height"],
                    "image_id": ref["image_id"],
                    "ref_id": ref["ref_id"],
                    "ann_id": ref["ann_id"],
                })
                if max_samples and len(items) >= max_samples:
                    self.items = items
                    return
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        image = Image.open(self.image_root / item["image"]).convert("RGB")
        tensor = self.transform(image)
        return tensor, item["text"], torch.tensor(item["bbox"], dtype=torch.float32), index

    def collate_fn(self, batch):
        images, texts, boxes, indices = zip(*batch)
        return torch.stack(images, 0), list(texts), torch.stack(boxes, 0), list(indices)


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


def select_positions(text_helper, texts, net, origin_embeds, word_num):
    position, padding_zero = [], []
    for i, text in enumerate(texts):
        scores = text_helper.get_important_scores(text, net, origin_embeds[i], text_helper.batch_size,
                                                  text_helper.max_length)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        words, _, keys = text_helper._tokenize(text)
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
                checkpoint = args.checkpoint if name == args.source_model else default_grounding_checkpoint(name)
                specs.append((name, checkpoint))
    if not specs:
        specs.append(("XVLM", args.checkpoint))
    return specs


def default_grounding_checkpoint(name):
    model_type = name.split(":", 1)[0].upper()
    if model_type.startswith("XVLM"):
        return args.checkpoint
    if model_type.startswith("MDETR"):
        return "/home/djz/disk8t/djz/dataset_model/model/MDETR/refcoco_plus_EB3_checkpoint.pth"
    if model_type.startswith("ALBEF"):
        return "/home/djz/disk8t/djz/dataset_model/model/ALBEF/refcoco_plus_grounding.pth"
    if model_type.startswith("TRANSVG"):
        return "/home/djz/disk8t/djz/dataset_model/model/TransVG/refcoco_plus_r50.pth"
    return args.checkpoint


def build_xvlm_config(config):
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
    }


def xvlm_normalize():
    return transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                                (0.26862954, 0.26130258, 0.27577711))


def load_xvlm_grounding_model(checkpoint, xvlm_config, device):
    model = XVLM(xvlm_config)
    model.load_pretrained(checkpoint, xvlm_config, load_bbox_pretrain=True, is_eval=True)
    model = model.to(device).float().eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def load_mdetr_refcocoplus(checkpoint, device):
    if not Path(args.mdetr_root).is_dir():
        raise FileNotFoundError(f"MDETR source tree not found: {args.mdetr_root}")
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"MDETR RefCOCO+ checkpoint not found: {checkpoint}")

    saved_modules = {name: module for name, module in list(sys.modules.items())
                     if name == "models" or name.startswith("models.")}
    for name in list(saved_modules):
        sys.modules.pop(name, None)
    sys.modules.pop("hubconf", None)
    sys.path.insert(0, args.mdetr_root)
    try:
        hubconf = importlib.import_module("hubconf")
        model, postprocessor = hubconf.mdetr_efficientnetB3_refcocoplus(
            pretrained=False, return_postprocessor=True
        )
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state["model"])
    finally:
        if args.mdetr_root in sys.path:
            sys.path.remove(args.mdetr_root)
        sys.modules.pop("hubconf", None)
        for name in [name for name in list(sys.modules) if name == "models" or name.startswith("models.")]:
            sys.modules.pop(name, None)
        sys.modules.update(saved_modules)

    model = model.to(device).float().eval()
    for param in model.parameters():
        param.requires_grad = False
    return model, postprocessor


def load_grounding_runner(name, checkpoint, xvlm_config, tokenizer, device, config):
    model_type = name.split(":", 1)[0].upper()
    if model_type.startswith("XVLM"):
        model = load_xvlm_grounding_model(checkpoint, xvlm_config, device)
        return XVLMGroundingRunner(name, model, tokenizer, device)
    if model_type.startswith("MDETR"):
        model, postprocessor = load_mdetr_refcocoplus(checkpoint, device)
        return MDETRGroundingRunner(name, model, postprocessor, device)
    if model_type.startswith("TRANSVG"):
        model, transform, tvg_tokenizer = load_transvg(checkpoint, device)
        return TransVGRunner(name, model, transform, tvg_tokenizer, device)
    if model_type.startswith("ALBEF"):
        model = load_albef_grounding(checkpoint, config, tokenizer, device)
        return ALBEFGroundingRunner(name, model, tokenizer, device, args.refcoco_root)
    else:
        raise ValueError(
            f"Unsupported RefCOCO+ grounding model '{name}'. Runnable adapters are XVLM, MDETR, "
            "TransVG and ALBEF-Grounding."
        )


class XVLMGroundingRunner:
    def __init__(self, name, model, tokenizer, device):
        self.name = name
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def predict(self, images, texts, indices=None, dataset=None):
        with torch.no_grad():
            return predict_boxes(self.model, self.tokenizer, images, texts, xvlm_normalize(), self.device)


class MDETRGroundingRunner:
    def __init__(self, name, model, postprocessor, device):
        self.name = name
        self.model = model
        self.postprocessor = postprocessor
        self.device = device
        self.normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

    def predict(self, images, texts, indices=None, dataset=None):
        with torch.no_grad():
            resized = F.interpolate(images, size=(384, 384), mode="bicubic", align_corners=False)
            model_images = self.normalize(resized)
            memory_cache = self.model(model_images, texts, encode_and_save=True)
            outputs = self.model(model_images, texts, encode_and_save=False, memory_cache=memory_cache)
            target_sizes = torch.tensor([[384, 384]] * images.size(0), device=self.device)
            results = self.postprocessor(outputs, target_sizes)
            boxes = []
            for result in results:
                if not torch.isfinite(result["scores"]).all() or not torch.isfinite(result["boxes"]).all():
                    raise RuntimeError("MDETR produced non-finite scores/boxes; refusing to report fake grounding results.")
                best = torch.argmax(result["scores"])
                xyxy = result["boxes"][best].to(self.device) / 384.0
                x0, y0, x1, y1 = xyxy
                boxes.append(torch.stack([
                    (x0 + x1) / 2.0,
                    (y0 + y1) / 2.0,
                    (x1 - x0).clamp(min=0.0),
                    (y1 - y0).clamp(min=0.0),
                ]))
            return torch.stack(boxes, 0).clamp(0.0, 1.0)


def load_albef_grounding(checkpoint, config, tokenizer, device):
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"ALBEF RefCOCO+ grounding checkpoint not found: {checkpoint}")
    model = ALBEFRetrieval(config=config, text_encoder=args.text_encoder, tokenizer=tokenizer)
    state = torch.load(checkpoint, map_location="cpu")
    state_dict = state.get("model", state)
    if "visual_encoder.pos_embed" in state_dict:
        state_dict["visual_encoder.pos_embed"] = interpolate_pos_embed(
            state_dict["visual_encoder.pos_embed"], model.visual_encoder
        )
    if "visual_encoder_m.pos_embed" in state_dict:
        state_dict["visual_encoder_m.pos_embed"] = interpolate_pos_embed(
            state_dict["visual_encoder_m.pos_embed"], model.visual_encoder_m
        )
    for key in list(state_dict.keys()):
        if "bert" in key:
            encoder_key = key.replace("bert.", "")
            state_dict[encoder_key] = state_dict[key]
            del state_dict[key]
    msg = model.load_state_dict(state_dict, strict=False)
    print(f"load ALBEF grounding checkpoint from {checkpoint}")
    print(
        f"Loaded ALBEF-Grounding checkpoint "
        f"(missing_keys={len(msg.missing_keys)}, unexpected_keys={len(msg.unexpected_keys)})"
    )
    model = model.to(device).eval()
    return model


class ALBEFGroundingRunner:
    def __init__(self, name, model, tokenizer, device, refcoco_root):
        self.name = name
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.normalize = xvlm_normalize()
        self.dets = json.load(open(Path(refcoco_root) / "dets.json", "r", encoding="utf-8"))

    def _select_box(self, cam, item):
        image_id = str(item["image_id"])
        if image_id not in self.dets:
            raise KeyError(f"Missing ALBEF detector proposals for image_id={image_id}")
        mask = F.interpolate(
            cam.view(1, 1, 24, 24),
            size=(int(item["height"]), int(item["width"])),
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        best_score = None
        best_box = None
        for det in self.dets[image_id]:
            x, y, w, h = [float(v) for v in det[:4]]
            x0 = max(int(x), 0)
            y0 = max(int(y), 0)
            x1 = min(int(x + w), int(item["width"]))
            y1 = min(int(y + h), int(item["height"]))
            if x1 <= x0 or y1 <= y0 or w <= 0 or h <= 0:
                continue
            score = mask[y0:y1, x0:x1].sum() / ((w * h) ** args.albef_det_alpha)
            if best_score is None or float(score.item()) > best_score:
                best_score = float(score.item())
                best_box = [x, y, w, h]
        if best_box is None:
            best_box = [0.0, 0.0, float(item["width"]), float(item["height"])]
        x, y, w, h = best_box
        return torch.tensor([
            (x + w / 2.0) / item["width"],
            (y + h / 2.0) / item["height"],
            w / item["width"],
            h / item["height"],
        ], dtype=torch.float32, device=self.device)

    def predict(self, images, texts, indices=None, dataset=None):
        if indices is None or dataset is None:
            raise ValueError("ALBEF-Grounding requires dataset indices for detector proposal lookup.")
        layer = self.model.text_encoder.base_model.base_model.encoder.layer[args.albef_block_num]
        layer.crossattention.self.save_attention = True
        try:
            text_input = self.tokenizer(
                texts, padding="longest", truncation=True, max_length=30, return_tensors="pt"
            ).to(self.device)
            image_embeds = self.model.visual_encoder(self.normalize(images))
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=self.device)
            output = self.model.text_encoder(
                text_input.input_ids,
                attention_mask=text_input.attention_mask,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )
            vl_output = self.model.itm_head(output.last_hidden_state[:, 0, :])
            loss = vl_output[:, 1].sum()
            self.model.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                mask = text_input.attention_mask.view(text_input.attention_mask.size(0), 1, -1, 1, 1)
                grads = layer.crossattention.self.get_attn_gradients().detach()
                cams = layer.crossattention.self.get_attention_map().detach()
                cams = cams[:, :, :, 1:].reshape(images.size(0), 12, -1, 24, 24) * mask
                grads = grads[:, :, :, 1:].clamp(min=0).reshape(images.size(0), 12, -1, 24, 24) * mask
                gradcam = (cams * grads).mean(1).mean(1)
                boxes = [
                    self._select_box(cam, dataset.items[int(index)])
                    for cam, index in zip(gradcam, indices)
                ]
            return torch.stack(boxes, 0).clamp(0.0, 1.0)
        finally:
            layer.crossattention.self.save_attention = False


def load_transvg(checkpoint, device):
    root = Path(args.transvg_root)
    if not root.is_dir():
        raise FileNotFoundError(f"TransVG source tree not found: {root}")
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(
            f"TransVG RefCOCO+ checkpoint not found: {checkpoint}. "
            "Download the official TransVG RefCOCO+ R-50/R-101 checkpoint from its model zoo and place it here."
        )

    saved_modules = {name: module for name, module in list(sys.modules.items())
                     if name == "models" or name.startswith("models.") or
                     name == "datasets" or name.startswith("datasets.") or
                     name == "utils" or name.startswith("utils.")}
    for module_name in list(saved_modules):
        sys.modules.pop(module_name, None)
    sys.path.insert(0, str(root))
    try:
        from eval import get_args_parser
        from models import build_model
        from datasets import make_transforms
        from pytorch_pretrained_bert.tokenization import BertTokenizer as TransVGBertTokenizer
        tvg_args = get_args_parser().parse_args([])
        tvg_args.device = str(device)
        tvg_args.dataset = "unc+"
        tvg_args.backbone = "resnet50"
        tvg_args.bert_enc_num = 12
        tvg_args.detr_enc_num = 6
        tvg_args.max_query_len = 20
        tvg_args.imsize = 640
        tvg_args.bert_model = args.transvg_bert_model
        tvg_args.detr_model = ""
        model = build_model(tvg_args)
        state = torch.load(checkpoint, map_location="cpu")
        state_dict = state.get("model", state.get("state_dict", state))
        model.load_state_dict(state_dict, strict=False)
        transform = make_transforms(tvg_args, "test")
        tvg_tokenizer = TransVGBertTokenizer.from_pretrained(tvg_args.bert_model, do_lower_case=True)
    finally:
        if str(root) in sys.path:
            sys.path.remove(str(root))
        for module_name in [name for name in list(sys.modules) if
                            name == "models" or name.startswith("models.") or
                            name == "datasets" or name.startswith("datasets.") or
                            name == "utils" or name.startswith("utils.")]:
            sys.modules.pop(module_name, None)
        sys.modules.update(saved_modules)

    model = model.to(device).eval()
    for param in model.parameters():
        param.requires_grad = False
    return model, transform, tvg_tokenizer


class TransVGRunner:
    def __init__(self, name, model, transform, tokenizer, device):
        self.name = name
        self.model = model
        self.transform = transform
        self.tokenizer = tokenizer
        self.device = device

    def _encode_text(self, text):
        from datasets.data_loader import convert_examples_to_features, read_examples
        examples = read_examples(text.lower(), 0)
        features = convert_examples_to_features(examples, 20, self.tokenizer)
        word_id = torch.tensor(features[0].input_ids, dtype=torch.long, device=self.device)
        word_mask = torch.tensor(features[0].input_mask, dtype=torch.long, device=self.device)
        return word_id, word_mask

    def predict(self, images, texts, indices=None, dataset=None):
        boxes = []
        root = str(Path(args.transvg_root))
        saved_modules = {name: module for name, module in list(sys.modules.items())
                         if name == "datasets" or name.startswith("datasets.") or
                         name == "utils" or name.startswith("utils.")}
        for module_name in list(saved_modules):
            sys.modules.pop(module_name, None)
        sys.path.insert(0, root)
        try:
            from utils.misc import NestedTensor
            with torch.no_grad():
                for image_tensor, text in zip(images, texts):
                    pil_image = tensor_to_pil(image_tensor, size=(384, 384))
                    input_dict = {
                        "img": pil_image,
                        "box": torch.tensor([0.0, 0.0, pil_image.width, pil_image.height]),
                        "text": text.lower(),
                    }
                    data = self.transform(input_dict)
                    img = data["img"].unsqueeze(0).to(self.device)
                    mask = data["mask"].unsqueeze(0).to(self.device).bool()
                    word_id, word_mask = self._encode_text(text)
                    img_data = NestedTensor(img, mask)
                    text_data = NestedTensor(word_id.unsqueeze(0), word_mask.unsqueeze(0))
                    pred = self.model(img_data, text_data)[0]
                    if not torch.isfinite(pred).all():
                        raise RuntimeError("TransVG produced non-finite boxes.")
                    boxes.append(pred)
        finally:
            if root in sys.path:
                sys.path.remove(root)
            for module_name in [name for name in list(sys.modules) if
                                name == "datasets" or name.startswith("datasets.") or
                                name == "utils" or name.startswith("utils.")]:
                sys.modules.pop(module_name, None)
            sys.modules.update(saved_modules)
        return torch.stack(boxes, 0).clamp(0.0, 1.0)


class XVLMBBoxAdapter(torch.nn.Module):
    def __init__(self, model, tokenizer):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device

    def inference_text(self, text_input):
        text_embed = self.model.get_text_embeds(text_input.input_ids, text_input.attention_mask)
        return {"text_feat": text_embed}

    def inference_text_replace(self, text_input, embedding, position, padding_zero):
        text_embed = self.model.get_text_embeds(text_input.input_ids, text_input.attention_mask,
                                                replace_embedding=embedding, replace_position=position,
                                                padding_zero=padding_zero)
        return {"text_feat": text_embed}


def bbox_loss_for_attack(pred, target):
    l1 = F.l1_loss(pred, target, reduction="none").sum(dim=1)
    giou = 1 - torch.diag(box_ops.generalized_box_iou(
        box_ops.box_cxcywh_to_xyxy(pred),
        box_ops.box_cxcywh_to_xyxy(target),
    ))
    return l1 + giou


def predict_boxes(model, tokenizer, images, texts, normalize, device, replace_embedding=None, position=None,
                  padding_zero=None):
    text = tokenizer(texts, padding="max_length", truncation=True, max_length=30,
                     return_tensors="pt").to(device)
    image_embeds, _ = model.get_vision_embeds(normalize(images))
    text_embeds = model.get_text_embeds(text.input_ids, text.attention_mask,
                                        replace_embedding=replace_embedding,
                                        replace_position=position,
                                        padding_zero=padding_zero)
    return model.predict_bbox(image_embeds, text_embeds, text.attention_mask)


def optimize_batch(model, tokenizer, text_helper, text_net, images, texts, target_boxes, normalize, scales,
                   min_norm, max_norm, device):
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
        clean_text = tokenizer(texts, padding="max_length", truncation=True, max_length=30,
                               return_tensors="pt").to(device)
        clean_text_embeds = model.get_text_embeds(clean_text.input_ids, clean_text.attention_mask)
        origin_embeds = clean_text_embeds.flatten(1).detach()
    position, padding_zero = select_positions(text_helper, texts, text_net, origin_embeds, args.word_num)

    scales_num = 1 if scales is None else len(scales) + 1
    target_repeat = target_boxes.repeat(scales_num, 1)
    for _ in range(args.instance_steps):
        optim.zero_grad()
        delta.data.clamp_(-eps, eps)
        text_embedding_norm = normalize_text_embedding(text_embedding, min_norm, max_norm)

        aug_imgs = images.detach() + torch.from_numpy(np.random.uniform(-eps, eps, images.shape)).float().to(device)
        aug_imgs = torch.clamp(aug_imgs, 0.0, 1.0)
        scaled_imgs = get_scaled_imgs(aug_imgs, scales, device)
        adv_imgs = torch.clamp(scaled_imgs + delta.repeat(scales_num, 1, 1, 1), 0.0, 1.0)
        pred = predict_boxes(model, tokenizer, adv_imgs, texts * scales_num, normalize, device,
                             replace_embedding=text_embedding_norm,
                             position=position * scales_num,
                             padding_zero=padding_zero * scales_num)
        clean_pred = predict_boxes(model, tokenizer, scaled_imgs, texts * scales_num, normalize, device).detach()
        task_loss = -bbox_loss_for_attack(pred, target_repeat).mean()
        mse = F.mse_loss(pred, clean_pred, reduction="sum")
        loss = task_loss - args.alpha * mse
        loss.backward()
        optim.step()
        if lr_scheduler.step(loss):
            break

    delta.data.clamp_(-eps, eps)
    with torch.no_grad():
        final_embedding = normalize_text_embedding(text_embedding, min_norm, max_norm)
        adv_words = nearest_adv_words(final_embedding, tokenizer, device)
        text_helper.adv_words = adv_words
        adv_texts = text_helper.get_adv_text(text_net, texts)
        adv_images = torch.clamp(images + delta.detach(), 0.0, 1.0)
    return adv_images, adv_texts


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
        "mean_clean_iou": round(float(np.mean([r["clean_iou"] for r in records])) if records else 0.0, 4),
        "mean_adv_iou": round(float(np.mean([r["adv_iou"] for r in records])) if records else 0.0, 4),
    }


def box_iou_diag(pred, target):
    return torch.diag(box_ops.box_iou(
        box_ops.box_cxcywh_to_xyxy(pred),
        box_ops.box_cxcywh_to_xyxy(target),
    )[0])


def to_xyxy_pixels(box, width, height):
    cx, cy, w, h = box
    return [
        (cx - w / 2) * width,
        (cy - h / 2) * height,
        (cx + w / 2) * width,
        (cy + h / 2) * height,
    ]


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


def draw_boxes(image, gt, pred_box):
    draw = ImageDraw.Draw(image)
    draw.rectangle(gt, outline="#2F9C95", width=4)
    draw.rectangle(pred_box, outline="#D56A3C", width=4)


def save_examples(dataset, examples, records_by_model, output_dir, count):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_records = records_by_model[args.source_model]
    source_by_index = {r["index"]: r for r in source_records}
    example_by_index = {example["index"]: example for example in examples}
    cached_indices = [example["index"] for example in examples]
    success_indices = [index for index in cached_indices if source_by_index.get(index, {}).get("attack_success")]
    ordered = success_indices + cached_indices
    seen = set()
    selected_indices = []
    for index in ordered:
        if index not in seen and index in source_by_index:
            seen.add(index)
            selected_indices.append(index)
        if len(selected_indices) >= count:
            break
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    title_font = ImageFont.truetype(font_path, 22) if os.path.exists(font_path) else ImageFont.load_default()
    body_font = ImageFont.truetype(font_path, 15) if os.path.exists(font_path) else ImageFont.load_default()
    small_font = ImageFont.truetype(font_path, 13) if os.path.exists(font_path) else ImageFont.load_default()
    rows = []
    json_rows = []
    for rank, index in enumerate(selected_indices, 1):
        if index not in example_by_index:
            continue
        rec = source_by_index[index]
        example = example_by_index[index]
        item = dataset.items[index]
        clean = tensor_to_pil(example["clean_image"])
        adv = tensor_to_pil(example["adv_image"])
        noise, max_delta, mean_delta = delta_display(example["clean_image"], example["adv_image"])
        scale_x = 280 / item["width"]
        scale_y = 280 / item["height"]
        gt = [item["bbox_xywh"][0] * scale_x, item["bbox_xywh"][1] * scale_y,
              (item["bbox_xywh"][0] + item["bbox_xywh"][2]) * scale_x,
              (item["bbox_xywh"][1] + item["bbox_xywh"][3]) * scale_y]
        clean_box = to_xyxy_pixels(rec["clean_box"], 280, 280)
        adv_box = to_xyxy_pixels(rec["adv_box"], 280, 280)
        draw_boxes(clean, gt, clean_box)
        draw_boxes(adv, gt, adv_box)

        row = Image.new("RGB", (1340, 385), "white")
        row.paste(clean, (15, 48))
        row.paste(noise, (310, 48))
        row.paste(adv, (605, 48))
        draw = ImageDraw.Draw(row)
        draw.text((15, 12), f"Example {rank}: {'SUCCESS' if rec['attack_success'] else 'UNCHANGED'}",
                  font=title_font, fill="#087f5b" if rec["attack_success"] else "#343a40")
        for x, label in zip((15, 310, 605), ("Clean input", "Amplified delta", "Adversarial input")):
            draw.text((x, 333), label, font=body_font, fill="#495057")
        draw.text((310, 355), f"L-inf {max_delta:.5f}, mean |delta| {mean_delta:.5f}",
                  font=small_font, fill="#495057")
        draw.text((900, 58), f"Text: {item['text']}", font=body_font, fill="#1864ab")
        draw.text((900, 88), f"Adv text: {rec['adv_text']}", font=body_font, fill="#c92a2a")
        draw.text((900, 120), "Green: ground-truth box; Orange: predicted box", font=body_font, fill="#495057")
        y = 155
        model_summaries = {}
        for model_name, model_records in records_by_model.items():
            model_rec = next((r for r in model_records if r["index"] == index), None)
            if model_rec is None:
                continue
            model_summaries[model_name] = {
                "clean_iou": model_rec["clean_iou"],
                "adv_iou": model_rec["adv_iou"],
                "attack_success": model_rec["attack_success"],
            }
            state = "SUCCESS" if model_rec["attack_success"] else "UNCHANGED"
            draw.text((900, y), f"{model_name}: clean {model_rec['clean_iou']:.3f}, adv {model_rec['adv_iou']:.3f} ({state})",
                      font=small_font, fill="#087f5b" if model_rec["attack_success"] else "#495057")
            y += 24
        rows.append(row)
        json_rows.append({
            "index": index,
            "text": item["text"],
            "adv_text": rec["adv_text"],
            "perturbation_linf": max_delta,
            "perturbation_mean_abs": mean_delta,
            "models": model_summaries,
        })
    if rows:
        sheet = Image.new("RGB", (rows[0].width, rows[0].height * len(rows)), "#dee2e6")
        for i, row in enumerate(rows):
            sheet.paste(row, (0, i * row.height))
        sheet.save(output_dir / "clean_vs_adversarial_grounding.png")
    with open(output_dir / "clean_vs_adversarial_grounding.json", "w", encoding="utf-8") as handle:
        json.dump(json_rows, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def plot_summary(results, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    labels = ["Clean Acc@0.5", "Adv Acc@0.5", "ASR"]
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
    ax.set_title("RefCOCO+ Visual Grounding Instance Attack")
    ax.legend(frameon=False)
    ax.yaxis.grid(True, color="#D7DCE2")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / "grounding_attack_summary.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / "grounding_attack_summary.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    config = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    xvlm_config = build_xvlm_config(config)
    device = torch.device("cuda")
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    tokenizer = BertTokenizer.from_pretrained(args.text_encoder)
    eval_specs = parse_eval_specs()
    if args.source_model not in [name for name, _ in eval_specs]:
        eval_specs.insert(0, (args.source_model, args.checkpoint))
    runners = {}
    for model_name, checkpoint in eval_specs:
        runners[model_name] = load_grounding_runner(model_name, checkpoint, xvlm_config, tokenizer, device, config)
    if not args.source_model.upper().startswith("XVLM"):
        raise ValueError("RefCOCO+ targeted optimization currently uses XVLM as the source attack model.")
    attack_model = runners[args.source_model].model
    adapter = XVLMBBoxAdapter(attack_model, tokenizer).to(device)

    transform = transforms.Compose([
        transforms.Resize((xvlm_config["image_res"], xvlm_config["image_res"]), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
    ])
    dataset = RefCOCOPlusDataset(args.refcoco_root, args.image_root, args.split, transform, args.max_samples)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=4, collate_fn=dataset.collate_fn)
    print(f"Loaded RefCOCO+ {args.split}: {len(dataset)} samples")

    normalize = xvlm_normalize()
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
    for images, texts, boxes, indices in tqdm(loader):
        images = images.to(device)
        boxes = boxes.to(device)
        adv_images, adv_texts = optimize_batch(attack_model, tokenizer, text_helper, adapter, images, texts,
                                               boxes, normalize, scales, min_norm, max_norm, device)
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
            clean_pred = runner.predict(images, texts, indices=indices, dataset=dataset)
            adv_pred = runner.predict(adv_images, adv_texts, indices=indices, dataset=dataset)
            with torch.no_grad():
                clean_iou = box_iou_diag(clean_pred, boxes)
                adv_iou = box_iou_diag(adv_pred, boxes)
            for local, index in enumerate(indices):
                clean_ok = bool(clean_iou[local].item() >= 0.5)
                adv_ok = bool(adv_iou[local].item() >= 0.5)
                records_by_model[model_name].append({
                    "model": model_name,
                    "index": int(index),
                    "text": texts[local],
                    "adv_text": adv_texts[local],
                    "clean_iou": float(clean_iou[local].item()),
                    "adv_iou": float(adv_iou[local].item()),
                    "clean_correct": clean_ok,
                    "adv_correct": adv_ok,
                    "attack_success": clean_ok and not adv_ok,
                    "clean_box": [float(x) for x in clean_pred[local].detach().cpu()],
                    "adv_box": [float(x) for x in adv_pred[local].detach().cpu()],
                })

    results = []
    for model_name, model_records in records_by_model.items():
        result = summarize_records(model_records)
        result["model"] = model_name
        results.append(result)

    save_dir = Path("outputs") / args.output
    save_dir.mkdir(parents=True, exist_ok=True)
    flat_records = [record for model_records in records_by_model.values() for record in model_records]
    pd.DataFrame(results).to_excel(save_dir / "refcoco_plus_summary.xlsx", index=False)
    pd.DataFrame(flat_records).to_csv(save_dir / "per_sample_predictions.csv", index=False)
    with open(save_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    save_examples(dataset, examples, records_by_model, save_dir / "grounding_examples", args.visualize_examples)
    plot_summary(results, save_dir / "paper_figures")
    print("Performance on RefCOCO+:")
    for result in results:
        print(result["model"], result)
    print("Evaluate time", str(datetime.timedelta(seconds=int(time.time() - start))))


if __name__ == "__main__":
    main()
