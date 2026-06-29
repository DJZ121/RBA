import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont


def _font(size):
    path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(path, size) if os.path.exists(path) else ImageFont.load_default()


def _to_image(tensor):
    array = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray((array * 255).round().astype(np.uint8))


def _wrap(draw, text, x, y, font, fill, width):
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and draw.textbbox((0, 0), candidate, font=font)[2] > width:
            draw.text((x, y), line, font=font, fill=fill)
            y += font.size + 7
            line = word
        else:
            line = candidate
    if line:
        draw.text((x, y), line, font=font, fill=fill)
        y += font.size + 7
    return y


def _delta_display(clean, adversarial):
    delta = adversarial - clean
    limit = float(delta.abs().max())
    mean_abs = float(delta.abs().mean())
    if limit > 0:
        display = torch.clamp(delta / (2 * limit) + 0.5, 0, 1)
    else:
        display = torch.full_like(delta, 0.5)
    return display, limit, mean_abs


def save_retrieval_examples(dataset, uap_noise, clean_scores, adv_scores, output_dir, count):
    """Save model-derived image-only retrieval examples and their exact metadata."""
    os.makedirs(output_dir, exist_ok=True)
    clean_top1 = np.argmax(clean_scores, axis=1)
    adv_top1 = np.argmax(adv_scores, axis=1)
    groups = ([], [], [])
    for image_id, (clean_id, adv_id) in enumerate(zip(clean_top1, adv_top1)):
        clean_correct = int(clean_id) in dataset.img2txt[image_id]
        adv_correct = int(adv_id) in dataset.img2txt[image_id]
        attack_success = clean_correct and not adv_correct
        item = (image_id, int(clean_id), int(adv_id), clean_correct, adv_correct)
        groups[0 if attack_success else 1 if clean_id != adv_id else 2].append(item)
    selected = (groups[0] + groups[1] + groups[2])[:count]

    noise = uap_noise.squeeze().detach().cpu()
    limit = float(noise.abs().max())
    noise_display = noise / (2 * limit) + 0.5 if limit else torch.full_like(noise, 0.5)
    panel, image_size, row_height = [], 280, 365
    title_font, body_font, small_font = _font(22), _font(17), _font(14)
    records = []

    for rank, (image_id, clean_id, adv_id, clean_correct, adv_correct) in enumerate(selected, 1):
        clean = dataset[image_id][0]
        sample_noise = noise
        if sample_noise.shape[-2:] != clean.shape[-2:]:
            sample_noise = F.interpolate(sample_noise.unsqueeze(0), size=clean.shape[-2:],
                                         mode="bilinear", align_corners=False).squeeze(0)
        adversarial = torch.clamp(clean + sample_noise, 0, 1)
        images = [clean, noise_display, adversarial]
        images = [_to_image(image).resize((image_size, image_size), Image.Resampling.BICUBIC)
                  for image in images]

        changed = clean_id != adv_id
        attack_success = clean_correct and not adv_correct
        status = "SUCCESS" if attack_success else "TOP-1 CHANGED" if changed else "UNCHANGED"
        row = Image.new("RGB", (1515, row_height), "white")
        for column, image in enumerate(images):
            row.paste(image, (15 + column * 295, 48))
        draw = ImageDraw.Draw(row)
        draw.text((15, 13), f"Example {rank}: {status}", font=title_font,
                  fill="#087f5b" if status == "SUCCESS" else "#343a40")
        for x, label in zip((15, 310, 605), ("Clean input", f"UAP display (+/-{limit:.5f})", "Adversarial input")):
            draw.text((x, 333), label, font=small_font, fill="#495057")
        x, y = 900, 65
        y = _wrap(draw, f"Clean Top-1: {dataset.text[clean_id]}", x, y, body_font, "#1864ab", 585)
        y = _wrap(draw, f"Adversarial Top-1: {dataset.text[adv_id]}", x, y + 24,
                  body_font, "#c92a2a", 585)
        _wrap(draw, "Actual image-text embedding similarity; candidate text is unchanged.",
              x, y + 28, small_font, "#495057", 585)
        panel.append(row)

        clean_name = f"example_{rank:02d}_clean.png"
        adv_name = f"example_{rank:02d}_adversarial.png"
        images[0].save(os.path.join(output_dir, clean_name))
        images[2].save(os.path.join(output_dir, adv_name))
        records.append({
            "image_index": image_id,
            "image_path": dataset.image[image_id],
            "clean_top1": dataset.text[clean_id],
            "adversarial_top1": dataset.text[adv_id],
            "clean_top1_is_ground_truth": clean_correct,
            "adversarial_top1_is_ground_truth": adv_correct,
            "attack_success": attack_success,
            "top1_changed": changed,
            "score_type": "image_text_embedding_similarity",
            "text_attack_applied": False,
            "clean_image": clean_name,
            "adversarial_image": adv_name,
        })

    if panel:
        sheet = Image.new("RGB", (panel[0].width, row_height * len(panel)), "#dee2e6")
        for index, row in enumerate(panel):
            sheet.paste(row, (0, index * row_height))
        sheet.save(os.path.join(output_dir, "clean_vs_adversarial_retrieval.png"))
    with open(os.path.join(output_dir, "clean_vs_adversarial_retrieval.json"), "w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def save_instance_retrieval_examples(dataset, adv_images, clean_scores, adv_scores, output_dir, count):
    """Save real per-image adversarial examples and model-derived retrieval metadata."""
    os.makedirs(output_dir, exist_ok=True)
    clean_top1 = np.argmax(clean_scores, axis=1)
    adv_top1 = np.argmax(adv_scores, axis=1)
    groups = ([], [], [])
    for image_id, (clean_id, adv_id) in enumerate(zip(clean_top1, adv_top1)):
        if adv_images[image_id] is None:
            continue
        clean_correct = int(clean_id) in dataset.img2txt[image_id]
        adv_correct = int(adv_id) in dataset.img2txt[image_id]
        attack_success = clean_correct and not adv_correct
        item = (image_id, int(clean_id), int(adv_id), clean_correct, adv_correct)
        groups[0 if attack_success else 1 if clean_id != adv_id else 2].append(item)
    selected = (groups[0] + groups[1] + groups[2])[:count]

    panel, image_size, row_height = [], 280, 365
    title_font, body_font, small_font = _font(22), _font(17), _font(14)
    records = []

    for rank, (image_id, clean_id, adv_id, clean_correct, adv_correct) in enumerate(selected, 1):
        clean = dataset[image_id][0]
        adversarial = adv_images[image_id].float() / 255.0
        if adversarial.shape[-2:] != clean.shape[-2:]:
            adversarial = F.interpolate(adversarial.unsqueeze(0), size=clean.shape[-2:],
                                        mode="bilinear", align_corners=False).squeeze(0)
        noise, max_delta, mean_delta = _delta_display(clean, adversarial)
        images = [clean, noise, adversarial]
        images = [_to_image(image).resize((image_size, image_size), Image.Resampling.BICUBIC)
                  for image in images]

        changed = clean_id != adv_id
        attack_success = clean_correct and not adv_correct
        status = "SUCCESS" if attack_success else "TOP-1 CHANGED" if changed else "UNCHANGED"
        row = Image.new("RGB", (1515, row_height), "white")
        for column, image in enumerate(images):
            row.paste(image, (15 + column * 295, 48))
        draw = ImageDraw.Draw(row)
        draw.text((15, 13), f"Example {rank}: {status}", font=title_font,
                  fill="#087f5b" if status == "SUCCESS" else "#343a40")
        for x, label in zip((15, 310, 605), ("Clean input", "Amplified delta", "Adversarial input")):
            draw.text((x, 333), label, font=small_font, fill="#495057")
        x, y = 900, 65
        y = _wrap(draw, f"Clean Top-1: {dataset.text[clean_id]}", x, y, body_font, "#1864ab", 585)
        y = _wrap(draw, f"Adversarial Top-1: {dataset.text[adv_id]}", x, y + 24,
                  body_font, "#c92a2a", 585)
        _wrap(draw, "Actual source-model image-text similarity; adversarial image is the optimized instance image.",
              x, y + 28, small_font, "#495057", 585)
        _wrap(draw, f"Perturbation: L-inf {max_delta:.5f}, mean |delta| {mean_delta:.5f}.",
              x, y + 58, small_font, "#495057", 585)
        panel.append(row)

        clean_name = f"example_{rank:02d}_clean.png"
        adv_name = f"example_{rank:02d}_adversarial.png"
        images[0].save(os.path.join(output_dir, clean_name))
        images[2].save(os.path.join(output_dir, adv_name))
        records.append({
            "image_index": image_id,
            "image_path": dataset.image[image_id],
            "clean_top1": dataset.text[clean_id],
            "adversarial_top1": dataset.text[adv_id],
            "clean_top1_is_ground_truth": clean_correct,
            "adversarial_top1_is_ground_truth": adv_correct,
            "attack_success": attack_success,
            "top1_changed": changed,
            "score_type": "image_text_embedding_similarity",
            "text_attack_applied": False,
            "perturbation_linf": max_delta,
            "perturbation_mean_abs": mean_delta,
            "clean_image": clean_name,
            "adversarial_image": adv_name,
        })

    if panel:
        sheet = Image.new("RGB", (panel[0].width, row_height * len(panel)), "#dee2e6")
        for index, row in enumerate(panel):
            sheet.paste(row, (0, index * row_height))
        sheet.save(os.path.join(output_dir, "clean_vs_adversarial_retrieval.png"))
    with open(os.path.join(output_dir, "clean_vs_adversarial_retrieval.json"), "w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
