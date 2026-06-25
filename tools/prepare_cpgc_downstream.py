#!/usr/bin/env python3
"""Adapt official downstream annotations to CPGC's five-text paired format."""

import argparse
import json
import os
from collections import OrderedDict


TASK_FIELDS = {
    "vqav2": ("image", "question"),
    "snlive": ("image", "sentence"),
    "refcoco_plus": ("image", "text"),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=TASK_FIELDS)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--num-images", type=int, default=32)
    parser.add_argument("--texts-per-image", type=int, default=5)
    return parser.parse_args()


def image_path(task, image):
    if task == "snlive":
        return f"{image}.jpg"
    return image


def main():
    args = parse_args()
    image_field, text_field = TASK_FIELDS[args.task]
    with open(args.input, "r", encoding="utf-8") as handle:
        annotations = json.load(handle)

    grouped = OrderedDict()
    for annotation in annotations:
        image = image_path(args.task, annotation[image_field])
        if not os.path.isfile(os.path.join(args.image_root, image)):
            continue
        texts = grouped.setdefault(image, [])
        text = annotation[text_field].strip()
        if text and text not in texts:
            texts.append(text)
        if len(grouped) >= args.num_images and all(
            len(items) >= args.texts_per_image for items in grouped.values()
        ):
            break

    selected = []
    for image, texts in grouped.items():
        if len(selected) == args.num_images:
            break
        if not texts:
            continue
        padded = (texts * ((args.texts_per_image + len(texts) - 1) // len(texts)))[
            : args.texts_per_image
        ]
        selected.append({"image": image, "caption": padded})

    if len(selected) != args.num_images:
        raise RuntimeError(
            f"Requested {args.num_images} images, but found {len(selected)} valid images"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(selected, handle, ensure_ascii=True, indent=2)
        handle.write("\n")

    print(
        f"Wrote {len(selected)} images and "
        f"{len(selected) * args.texts_per_image} texts to {args.output}"
    )


if __name__ == "__main__":
    main()
