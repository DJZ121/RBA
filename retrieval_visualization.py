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


def _wrap(draw, text, x, y, font, fill, width, max_lines=None):
    line_height = font.size + 8
    lines = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and draw.textbbox((0, 0), candidate, font=font)[2] > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        marker = "..."
        while lines[-1] and draw.textbbox((0, 0), lines[-1] + marker, font=font)[2] > width:
            lines[-1] = lines[-1][:-1].rstrip()
        lines[-1] = lines[-1] + marker
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        y += line_height
    return y


def _image_label(dataset, image_id):
    image_path = str(dataset.image[int(image_id)])
    return f"image #{int(image_id)}: {os.path.basename(image_path)}"


def _delta_display(clean, adversarial):
    delta = adversarial - clean
    limit = float(delta.abs().max())
    mean_abs = float(delta.abs().mean())
    if limit > 0:
        display = torch.clamp(delta / (2 * limit) + 0.5, 0, 1)
    else:
        display = torch.full_like(delta, 0.5)
    return display, limit, mean_abs


def save_targeted_retrieval_examples(dataset, adv_images, clean_scores, adv_scores, output_dir, count):
    """Save real per-image adversarial examples and model-derived retrieval metadata."""
    os.makedirs(output_dir, exist_ok=True)
    clean_top1 = np.argmax(clean_scores, axis=1)
    adv_top1 = np.argmax(adv_scores, axis=1)
    clean_t2i_top1 = np.argmax(clean_scores.T, axis=1)
    adv_t2i_top1 = np.argmax(adv_scores.T, axis=1)
    groups = ([], [], [])
    for image_id, (clean_id, adv_id) in enumerate(zip(clean_top1, adv_top1)):
        if adv_images[image_id] is None:
            continue
        clean_correct = int(clean_id) in dataset.img2txt[image_id]
        adv_correct = int(adv_id) in dataset.img2txt[image_id]
        attack_success = clean_correct and not adv_correct
        item = (image_id, int(clean_id), int(adv_id), clean_correct, adv_correct)
        groups[0 if attack_success else 1 if clean_id != adv_id else 2].append(item)
    rows_per_sheet = max(1, int(count))
    max_sheets = 10
    raw_file_limit = 20
    selected = (groups[0] + groups[1] + groups[2])[:rows_per_sheet * max_sheets]

    panel, image_size, row_height = [], 260, 500
    title_font, body_font, small_font = _font(22), _font(17), _font(14)
    section_font = _font(18)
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
        row = Image.new("RGB", (1700, row_height), "white")
        for column, image in enumerate(images):
            row.paste(image, (20 + column * 295, 56))
        draw = ImageDraw.Draw(row)
        draw.text((20, 16), f"Example {rank}: {status}", font=title_font,
                  fill="#087f5b" if status == "SUCCESS" else "#343a40")
        for x, label in zip((20, 315, 610), ("Clean input", "Amplified delta", "Adversarial input")):
            draw.text((x, 326), label, font=small_font, fill="#495057")
        draw.text((315, 350), f"L-inf {max_delta:.5f}", font=small_font, fill="#495057")
        draw.text((315, 372), f"mean |delta| {mean_delta:.5f}", font=small_font, fill="#495057")

        source_text_id = dataset.img2txt[image_id][0]
        clean_t2i_id = int(clean_t2i_top1[source_text_id])
        adv_t2i_id = int(adv_t2i_top1[source_text_id])
        clean_t2i_correct = clean_t2i_id == image_id
        adv_t2i_correct = adv_t2i_id == image_id

        x, y, text_width = 900, 58, 760
        draw.text((x, y), "Image-to-Text Retrieval", font=section_font, fill="#212529")
        y += 32
        y = _wrap(draw, f"Clean Top-1: {dataset.text[clean_id]}", x, y, body_font, "#1864ab",
                  text_width, max_lines=3)
        y = _wrap(draw, f"Adversarial Top-1: {dataset.text[adv_id]}", x, y + 8,
                  body_font, "#c92a2a", text_width, max_lines=3)
        y += 22
        draw.line((x, y, x + text_width, y), fill="#ced4da", width=2)
        y += 22
        draw.text((x, y), "Text-to-Image Retrieval", font=section_font, fill="#212529")
        y += 32
        y = _wrap(draw, f"Query text: {dataset.text[source_text_id]}", x, y, body_font, "#495057",
                  text_width, max_lines=2)
        y = _wrap(draw, f"Clean Top-1: {_image_label(dataset, clean_t2i_id)}", x, y + 8,
                  body_font, "#1864ab", text_width, max_lines=2)
        y = _wrap(draw, f"Adversarial Top-1: {_image_label(dataset, adv_t2i_id)}", x, y + 8,
                  body_font, "#c92a2a", text_width, max_lines=2)
        _wrap(draw, "Scores are computed from the source model. The adversarial image is the optimized instance image.",
              x, y + 14, small_font, "#495057", text_width, max_lines=2)
        panel.append(row)

        clean_name = f"example_{rank:02d}_clean.png"
        adv_name = f"example_{rank:02d}_adversarial.png"
        if (rank - 1) * 2 < raw_file_limit:
            images[0].save(os.path.join(output_dir, clean_name))
            images[2].save(os.path.join(output_dir, adv_name))
        else:
            clean_name = None
            adv_name = None
        records.append({
            "image_index": image_id,
            "image_path": dataset.image[image_id],
            "clean_top1": dataset.text[clean_id],
            "adversarial_top1": dataset.text[adv_id],
            "clean_top1_is_ground_truth": clean_correct,
            "adversarial_top1_is_ground_truth": adv_correct,
            "text_to_image_query": dataset.text[source_text_id],
            "clean_text_to_image_top1": _image_label(dataset, clean_t2i_id),
            "adversarial_text_to_image_top1": _image_label(dataset, adv_t2i_id),
            "clean_text_to_image_is_ground_truth": clean_t2i_correct,
            "adversarial_text_to_image_is_ground_truth": adv_t2i_correct,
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
        for sheet_index, start in enumerate(range(0, len(panel), rows_per_sheet), 1):
            rows = panel[start:start + rows_per_sheet]
            sheet = Image.new("RGB", (rows[0].width, row_height * len(rows)), "#dee2e6")
            for index, row in enumerate(rows):
                sheet.paste(row, (0, index * row_height))
            numbered_name = f"clean_vs_adversarial_retrieval_{sheet_index:02d}.png"
            sheet.save(os.path.join(output_dir, numbered_name))
            if sheet_index == 1:
                sheet.save(os.path.join(output_dir, "clean_vs_adversarial_retrieval.png"))
    with open(os.path.join(output_dir, "clean_vs_adversarial_retrieval.json"), "w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
