import csv
from pathlib import Path

import numpy as np


def paired_consistency_scores(image_features, text_features, img2txt, txt2img):
    """Return one matched consistency score per image and per caption."""
    similarities = image_features @ text_features.T
    tr_scores = np.asarray([
        similarities[image_id, list(img2txt[image_id])].mean()
        for image_id in range(len(img2txt))
    ])
    ir_scores = np.asarray([
        similarities[int(txt2img[text_id]), text_id]
        for text_id in range(len(txt2img))
    ])
    return tr_scores, ir_scores


def validation_thresholds(image_features, text_features, img2txt, txt2img):
    """Select thresholds on validation positives and deterministic mismatches."""
    positive_tr, positive_ir = paired_consistency_scores(
        image_features, text_features, img2txt, txt2img)
    similarities = image_features @ text_features.T
    num_images = len(img2txt)
    negative_tr = np.asarray([
        similarities[image_id, list(img2txt[(image_id + 1) % num_images])].mean()
        for image_id in range(num_images)
    ])
    negative_ir = np.asarray([
        similarities[(int(txt2img[text_id]) + 1) % num_images, text_id]
        for text_id in range(len(txt2img))
    ])
    return {
        'TR': select_threshold(positive_tr, negative_tr),
        'IR': select_threshold(positive_ir, negative_ir),
    }


def select_threshold(positive_scores, negative_scores):
    """Maximize validation balanced accuracy; lower scores are rejected."""
    candidates = np.unique(np.concatenate([positive_scores, negative_scores]))
    best_threshold = float(candidates[0])
    best_balanced_accuracy = -1.0
    for threshold in candidates:
        true_accept_rate = np.mean(positive_scores >= threshold)
        true_reject_rate = np.mean(negative_scores < threshold)
        balanced_accuracy = 0.5 * (true_accept_rate + true_reject_rate)
        if balanced_accuracy > best_balanced_accuracy:
            best_balanced_accuracy = balanced_accuracy
            best_threshold = float(threshold)
    return best_threshold


def binary_auc(clean_scores, adversarial_scores):
    """AUC for detecting adversarial samples with anomaly score=-similarity."""
    clean_anomaly = -np.asarray(clean_scores)
    adversarial_anomaly = -np.asarray(adversarial_scores)
    values = np.concatenate([clean_anomaly, adversarial_anomaly])
    labels = np.concatenate([
        np.zeros(clean_anomaly.size, dtype=np.int64),
        np.ones(adversarial_anomaly.size, dtype=np.int64),
    ])
    order = np.argsort(values, kind='mergesort')
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    positive_ranks = ranks[labels == 1].sum()
    num_positive = adversarial_anomaly.size
    num_negative = clean_anomaly.size
    return (positive_ranks - num_positive * (num_positive + 1) / 2.0) / (num_positive * num_negative)


def detection_metrics(clean_scores, adversarial_scores, threshold):
    clean_scores = np.asarray(clean_scores)
    adversarial_scores = np.asarray(adversarial_scores)
    false_positives = int(np.sum(clean_scores < threshold))
    true_positives = int(np.sum(adversarial_scores < threshold))
    false_negatives = adversarial_scores.size - true_positives
    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(adversarial_scores.size, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        'threshold': round(float(threshold), 6),
        'clean_similarity_mean': round(float(clean_scores.mean()), 6),
        'clean_similarity_std': round(float(clean_scores.std()), 6),
        'adversarial_similarity_mean': round(float(adversarial_scores.mean()), 6),
        'adversarial_similarity_std': round(float(adversarial_scores.std()), 6),
        'TPR': round(100.0 * recall, 2),
        'FPR': round(100.0 * false_positives / max(clean_scores.size, 1), 2),
        'Precision': round(100.0 * precision, 2),
        'Recall': round(100.0 * recall, 2),
        'F1': round(100.0 * f1, 2),
        'AUC': round(100.0 * binary_auc(clean_scores, adversarial_scores), 2),
        'clean_rejection_rate': round(100.0 * false_positives / max(clean_scores.size, 1), 2),
        'adversarial_rejection_rate': round(100.0 * true_positives / max(adversarial_scores.size, 1), 2),
        '_adversarial_rejected': adversarial_scores < threshold,
    }


def effective_asr(clean_success, adversarial_success, rejected):
    clean_success = np.asarray(clean_success, dtype=np.int64)
    adversarial_success = np.asarray(adversarial_success, dtype=np.int64)
    attacked_successfully = np.setdiff1d(clean_success, adversarial_success)
    accepted_attack_success = attacked_successfully[~np.asarray(rejected)[attacked_successfully]]
    return round(100.0 * accepted_attack_success.size / max(clean_success.size, 1), 2)


def save_detection_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

