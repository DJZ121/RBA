import json
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def _font(size):
    path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    return ImageFont.truetype(path, size) if os.path.exists(path) else ImageFont.load_default()


def _tensor_image(tensor):
    array = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray((array * 255).round().astype(np.uint8))


def _wrap(draw, text, x, y, font, fill, width, max_lines=None):
    line_height = getattr(font, 'size', 14) + 7
    lines, line = [], ''
    for word in str(text).split():
        candidate = f'{line} {word}'.strip()
        if line and draw.textbbox((0, 0), candidate, font=font)[2] > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        while lines[-1] and draw.textbbox((0, 0), lines[-1] + '...', font=font)[2] > width:
            lines[-1] = lines[-1][:-1].rstrip()
        lines[-1] += '...'
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        y += line_height
    return y


def _rank(scores, positives):
    order = np.argsort(scores)[::-1]
    positions = [int(np.where(order == int(index))[0][0]) + 1 for index in positives]
    return min(positions)


def _topk(scores, labels, k=10):
    order = np.argsort(scores)[::-1][:k]
    return [
        {'rank': rank, 'index': int(index), 'score': float(scores[index]), 'label': str(labels[int(index)])}
        for rank, index in enumerate(order, 1)
    ]


def _status(clean_rank, adversarial_rank, k):
    clean_hit = clean_rank <= k
    adversarial_hit = adversarial_rank <= k
    if clean_hit and not adversarial_hit:
        return 'ASR success'
    if clean_hit and adversarial_hit:
        return 'still correct'
    if not clean_hit and adversarial_hit:
        return 'not eligible: clean miss'
    return 'clean and adversarial miss'


def _save_pipeline_figure(path, model_name):
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.axis('off')
    steps = [
        'Clean Test-1K\nbaseline',
        'Word sensitivity\nranking',
        'Joint image/text\noptimization',
        'Semantic candidate\nfiltering',
        'Full-pool Top-10\nretrieval',
        'Clean-correct\nASR',
    ]
    for index, label in enumerate(steps):
        x = 0.015 + index * 0.164
        box = plt.Rectangle((x, 0.34), 0.135, 0.34, facecolor='#e7f5ff', edgecolor='#1971c2')
        ax.add_patch(box)
        ax.text(x + 0.0675, 0.51, label, ha='center', va='center', fontsize=10)
        if index < len(steps) - 1:
            ax.annotate('', xy=(x + 0.158, 0.51), xytext=(x + 0.138, 0.51),
                        arrowprops={'arrowstyle': '->', 'color': '#495057', 'lw': 1.5})
    ax.set_title(f'{model_name} diagnostic path (values collected from the main attack run)', fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _save_figures(records, output_dir, model_name):
    figure_dir = Path(output_dir) / 'figures'
    figure_dir.mkdir(parents=True, exist_ok=True)
    _save_pipeline_figure(figure_dir / '00_pipeline_overview.png', model_name)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for record in records:
        steps = [item['step'] for item in record['optimization']]
        losses = [item['loss_total'] for item in record['optimization']]
        ax.plot(steps, losses, linewidth=1.8, label=f"S{record['sample_id']}")
    ax.set_xlabel('Optimization step')
    ax.set_ylabel('Actual batch objective')
    ax.set_title('Optimization loss recorded during attack')
    ax.grid(alpha=0.25)
    ax.legend(ncol=5)
    fig.tight_layout()
    fig.savefig(figure_dir / '01_optimization_loss.png', dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(len(records), 1, figsize=(12, max(4, 2.4 * len(records))))
    axes = np.atleast_1d(axes)
    for ax, record in zip(axes, records):
        sensitivity = record['text_attack'][0]['word_sensitivity'][:8]
        words = [item['word'] for item in sensitivity][::-1]
        scores = [item['score'] for item in sensitivity][::-1]
        colors = ['#1971c2' if item['eligible'] else '#adb5bd' for item in sensitivity][::-1]
        ax.barh(words, scores, color=colors)
        ax.set_title(f"S{record['sample_id']} word sensitivity (blue = eligible)", loc='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(figure_dir / '02_word_sensitivity.png', dpi=220)
    plt.close(fig)

    selected, accepted, rejected = [], [], []
    for record in records:
        attempts = record['text_attack'][0]['replacement_attempts']
        candidates = attempts[0]['candidates'] if attempts else []
        selected.append(sum(bool(item.get('selected')) for item in candidates))
        accepted.append(sum(bool(item.get('accepted')) and not item.get('selected') for item in candidates))
        rejected.append(sum(not bool(item.get('accepted')) for item in candidates))
    x = np.arange(len(records))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x, rejected, label='rejected', color='#fa5252')
    ax.bar(x, accepted, bottom=rejected, label='accepted, not selected', color='#74c0fc')
    ax.bar(x, selected, bottom=np.array(rejected) + np.array(accepted), label='selected', color='#2f9e44')
    ax.set_xticks(x, [f'S{i + 1}' for i in range(len(records))])
    ax.set_ylabel('Number of recorded candidates')
    ax.set_title('Actual candidate filtering outcome')
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / '03_candidate_filtering.png', dpi=220)
    plt.close(fig)

    labels = [f"S{record['sample_id']}" for record in records]
    x = np.arange(len(records))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, direction in zip(axes, ('i2t', 't2i')):
        clean = [record[f'clean_{direction}_rank'] for record in records]
        adversarial = [record[f'adversarial_{direction}_rank'] for record in records]
        clean_display = np.minimum(clean, 11)
        adversarial_display = np.minimum(adversarial, 11)
        ax.plot(x, clean_display, marker='o', label='clean ground-truth rank', color='#1971c2')
        ax.plot(x, adversarial_display, marker='s', label='adversarial ground-truth rank', color='#e03131')
        ax.axhline(10, color='#868e96', linestyle='--', linewidth=1)
        ax.set_xticks(x, labels)
        ax.set_yticks(range(1, 12), [str(i) for i in range(1, 11)] + ['>10'])
        ax.invert_yaxis()
        ax.set_title(direction.upper())
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle('Ground-truth rank shift using the same candidates before and after attack')
    fig.tight_layout()
    fig.savefig(figure_dir / '04_ground_truth_rank_shift.png', dpi=220)
    plt.close(fig)

    columns = [(direction, k) for direction in ('i2t', 't2i') for k in (1, 5, 10)]
    status_to_value = {
        'ASR success': 3,
        'still correct': 2,
        'not eligible: clean miss': 1,
        'clean and adversarial miss': 0,
    }
    matrix = np.array([
        [status_to_value[record['status'][f'{direction}_R@{k}']] for direction, k in columns]
        for record in records
    ])
    fig, ax = plt.subplots(figsize=(11, 5.5))
    image = ax.imshow(matrix, cmap=matplotlib.colors.ListedColormap(['#dee2e6', '#ffd8a8', '#74c0fc', '#51cf66']),
                      vmin=0, vmax=3, aspect='auto')
    del image
    ax.set_xticks(range(len(columns)), [f'{direction.upper()} R@{k}' for direction, k in columns])
    ax.set_yticks(range(len(records)), labels)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            text = ['miss', 'n/a', 'hit', 'ASR'][value]
            ax.text(column, row, text, ha='center', va='center', fontsize=9)
    ax.set_title('Per-sample ASR eligibility and outcome')
    fig.tight_layout()
    fig.savefig(figure_dir / '05_topk_status_matrix.png', dpi=220)
    plt.close(fig)

    title_font, body_font, small_font = _font(21), _font(15), _font(13)
    rows = []
    for record in records:
        canvas = Image.new('RGB', (1700, 450), 'white')
        draw = ImageDraw.Draw(canvas)
        for column, key in enumerate(('clean_image', 'delta_image', 'adversarial_image')):
            image = Image.open(record[key]).convert('RGB').resize((224, 224), Image.Resampling.BICUBIC)
            canvas.paste(image, (24 + 250 * column, 56))
        draw.text((24, 16), f"Sample {record['sample_id']}: {Path(record['image_path']).name}",
                  font=title_font, fill='#212529')
        for xpos, label in zip((24, 274, 524), ('Clean', 'Amplified delta', 'Adversarial')):
            draw.text((xpos, 292), label, font=small_font, fill='#495057')
        draw.text((274, 316), f"L-inf {record['perturbation_linf']:.6f}", font=small_font, fill='#495057')
        draw.text((274, 338), f"mean |delta| {record['perturbation_mean_abs']:.6f}",
                  font=small_font, fill='#495057')
        x_text, y_text = 790, 55
        y_text = _wrap(draw, f"Clean query: {record['original_query']}", x_text, y_text,
                       body_font, '#1864ab', 850, 2)
        y_text = _wrap(draw, f"Adversarial query: {record['adversarial_query']}", x_text, y_text + 8,
                       body_font, '#c92a2a', 850, 2)
        y_text = _wrap(draw, f"I2T ground-truth rank: {record['clean_i2t_rank']} -> {record['adversarial_i2t_rank']}",
                       x_text, y_text + 14, body_font, '#343a40', 850, 1)
        y_text = _wrap(draw, f"T2I ground-truth rank: {record['clean_t2i_rank']} -> {record['adversarial_t2i_rank']}",
                       x_text, y_text + 8, body_font, '#343a40', 850, 1)
        _wrap(draw, f"Selected replacement: {record['selected_replacement'] or 'None'}", x_text, y_text + 14,
              body_font, '#2b8a3e', 850, 2)
        rows.append(canvas)
    for page, start in enumerate(range(0, len(rows), 5), 1):
        page_rows = rows[start:start + 5]
        sheet = Image.new('RGB', (1700, 450 * len(page_rows)), '#dee2e6')
        for index, row in enumerate(page_rows):
            sheet.paste(row, (0, index * 450))
        sheet.save(figure_dir / f'06_clean_delta_adversarial_examples_{page:02d}.png')


def save_retrieval_diagnostics(dataset, records, adversarial_images, adversarial_texts,
                               clean_scores_i2t, clean_scores_t2i,
                               adversarial_scores_i2t, adversarial_scores_t2i,
                               output_dir, model_name, eps):
    output_dir = Path(output_dir)
    example_dir = output_dir / 'examples'
    output_dir.mkdir(parents=True, exist_ok=True)
    example_dir.mkdir(parents=True, exist_ok=True)

    image_labels = [f"image #{index}: {Path(path).name}" for index, path in enumerate(dataset.image)]
    final_records = []
    for sample_id, record in enumerate(records, 1):
        image_id = record['image_id']
        text_id = record['text_ids'][0]
        ground_truth_text_ids = dataset.img2txt[image_id]
        clean_i2t_rank = _rank(clean_scores_i2t[image_id], ground_truth_text_ids)
        adversarial_i2t_rank = _rank(adversarial_scores_i2t[image_id], ground_truth_text_ids)
        clean_t2i_rank = _rank(clean_scores_t2i[text_id], [image_id])
        adversarial_t2i_rank = _rank(adversarial_scores_t2i[text_id], [image_id])

        clean = dataset[image_id][0]
        adversarial = adversarial_images[image_id].float() / 255.0
        delta = adversarial - clean
        amplified = torch.clamp(delta / (2 * eps) + 0.5, 0, 1)
        clean_path = example_dir / f'sample_{sample_id:02d}_clean.png'
        delta_path = example_dir / f'sample_{sample_id:02d}_delta_amplified.png'
        adversarial_path = example_dir / f'sample_{sample_id:02d}_adversarial.png'
        _tensor_image(clean).save(clean_path)
        _tensor_image(amplified).save(delta_path)
        _tensor_image(adversarial).save(adversarial_path)

        attempts = record['text_attack'][0]['replacement_attempts']
        selected_replacement = None
        if attempts:
            selected_replacement = attempts[0].get('selected')
        status = {}
        for direction, clean_rank, adversarial_rank in (
                ('i2t', clean_i2t_rank, adversarial_i2t_rank),
                ('t2i', clean_t2i_rank, adversarial_t2i_rank)):
            for k in (1, 5, 10):
                status[f'{direction}_R@{k}'] = _status(clean_rank, adversarial_rank, k)

        item = dict(record)
        item.update({
            'sample_id': sample_id,
            'image_path': dataset.image[image_id],
            'original_query': dataset.text[text_id],
            'adversarial_query': adversarial_texts[text_id],
            'selected_replacement': selected_replacement,
            'clean_i2t_rank': clean_i2t_rank,
            'adversarial_i2t_rank': adversarial_i2t_rank,
            'clean_t2i_rank': clean_t2i_rank,
            'adversarial_t2i_rank': adversarial_t2i_rank,
            'status': status,
            'clean_i2t_top10': _topk(clean_scores_i2t[image_id], dataset.text),
            'adversarial_i2t_top10': _topk(adversarial_scores_i2t[image_id], dataset.text),
            'clean_t2i_top10': _topk(clean_scores_t2i[text_id], image_labels),
            'adversarial_t2i_top10': _topk(adversarial_scores_t2i[text_id], image_labels),
            'perturbation_linf': float(delta.abs().max().item()),
            'perturbation_mean_abs': float(delta.abs().mean().item()),
            'clean_image': str(clean_path),
            'delta_image': str(delta_path),
            'adversarial_image': str(adversarial_path),
        })
        final_records.append(item)

    summary = {'model': model_name, 'samples': len(final_records), 'pool_images': len(dataset.image),
               'pool_texts': len(dataset.text), 'eps': eps}
    for direction in ('i2t', 't2i'):
        for k in (1, 5, 10):
            eligible = sum(record[f'clean_{direction}_rank'] <= k for record in final_records)
            successes = sum(record['status'][f'{direction}_R@{k}'] == 'ASR success' for record in final_records)
            summary[f'{direction}_R@{k}_eligible'] = eligible
            summary[f'{direction}_R@{k}_successes'] = successes
            summary[f'{direction}_R@{k}_asr'] = 100.0 * successes / eligible if eligible else None

    with open(output_dir / 'full_trace.json', 'w', encoding='utf-8') as handle:
        json.dump({'summary': summary, 'records': final_records}, handle, ensure_ascii=False, indent=2)
        handle.write('\n')

    report = [
        f'# {model_name} Flickr30K 十样本真实攻击诊断', '',
        f'- 检索池：{len(dataset.image)} 张图像 / {len(dataset.text)} 条文本',
        f'- 诊断样本：{len(final_records)}',
        f'- 图像扰动上限：{eps:.6f} ({eps * 255:.1f}/255)',
        '- ASR 口径：仅统计干净输入在对应 R@K 下检索正确、攻击后变为错误的样本。', '',
        '## 十样本汇总', '',
        '| Direction | K | Clean-correct eligible | Attack successes | ASR |',
        '|---|---:|---:|---:|---:|',
    ]
    for direction in ('i2t', 't2i'):
        for k in (1, 5, 10):
            value = summary[f'{direction}_R@{k}_asr']
            value_text = 'N/A' if value is None else f'{value:.2f}%'
            report.append(
                f"| {direction.upper()} | {k} | {summary[f'{direction}_R@{k}_eligible']} | "
                f"{summary[f'{direction}_R@{k}_successes']} | {value_text} |")
    report.append('')
    for record in final_records:
        report.extend([
            f"## Sample {record['sample_id']}: {Path(record['image_path']).name}", '',
            f"- 原文本：`{record['original_query']}`",
            f"- 对抗文本：`{record['adversarial_query']}`",
            f"- 最终替换：`{record['selected_replacement'] or 'None'}`",
            f"- I2T GT rank：{record['clean_i2t_rank']} -> {record['adversarial_i2t_rank']}",
            f"- T2I GT rank：{record['clean_t2i_rank']} -> {record['adversarial_t2i_rank']}",
            f"- 扰动：L-inf={record['perturbation_linf']:.6f}, mean_abs={record['perturbation_mean_abs']:.6f}", '',
            '### 敏感词排序', '',
            '| Rank | Word | Score | Eligible |', '|---:|---|---:|---|',
        ])
        for row in record['text_attack'][0]['word_sensitivity']:
            report.append(f"| {row['rank']} | `{row['word']}` | {row['score']:.8f} | {row['eligible']} |")
        report.extend(['', '### 候选词筛选（前 20，完整数据见 JSON）', '',
                       '| Rank | Candidate | Accepted | Selected | Word sim | Model text sim | Sentence sim | Reason |',
                       '|---:|---|---|---|---:|---:|---:|---|'])
        attempts = record['text_attack'][0]['replacement_attempts']
        candidates = attempts[0]['candidates'] if attempts else []
        for row in candidates[:20]:
            report.append(
                f"| {row['nearest_rank']} | `{row['candidate']}` | {row.get('accepted', False)} | "
                f"{row.get('selected', False)} | {row.get('word_embedding_similarity', float('nan')):.6f} | "
                f"{row.get('model_text_similarity', float('nan')):.6f} | "
                f"{row.get('sentence_semantic_similarity', float('nan')):.6f} | "
                f"{row.get('rejection_reason', '')} |")
        for title, key in (('Clean I2T Top-10', 'clean_i2t_top10'),
                           ('Adversarial I2T Top-10', 'adversarial_i2t_top10'),
                           ('Clean T2I Top-10', 'clean_t2i_top10'),
                           ('Adversarial T2I Top-10', 'adversarial_t2i_top10')):
            report.extend(['', f'### {title}', '', '| Rank | Index | Score | Label |', '|---:|---:|---:|---|'])
            for row in record[key]:
                report.append(f"| {row['rank']} | {row['index']} | {row['score']:.7f} | {row['label'].replace('|', '/')} |")
        report.append('')
    (output_dir / 'report.md').write_text('\n'.join(report), encoding='utf-8')
    _save_figures(final_records, output_dir, model_name)
    print(f'Saved exact diagnostic trace and figures to {output_dir}')
