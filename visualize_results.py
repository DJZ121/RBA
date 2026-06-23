"""
Visualize attack evaluation results.
Generates paper-style comparison charts for ASR and CLIP scores.
Usage: python visualize_results.py --result_dir outputs/result/
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# ============================================================
# Configuration
# ============================================================
MODEL_NAMES = ['ALBEF', 'TCL', 'BLIP', 'CLIP_ViT', 'CLIP_CNN', 'XVLM']
MODEL_LABELS = ['ALBEF', 'TCL', 'BLIP', 'CLIP-ViT', 'CLIP-CNN', 'X-VLM']
DATASETS = ['flickr30k', 'mscoco']

METRIC_COLORS = {
    'txt_r1': '#2196F3',   # blue
    'txt_r5': '#64B5F6',
    'txt_r10': '#90CAF9',
    'img_r1': '#FF5722',   # orange
    'img_r5': '#FF8A65',
    'img_r10': '#FFAB91',
}


def load_results(result_dir, source_model, dataset):
    """Load a single result Excel file."""
    path = os.path.join(result_dir, f'{source_model}_{dataset}.xlsx')
    if not os.path.exists(path):
        print(f'  [WARN] Missing: {path}')
        return None
    return pd.read_excel(path, index_col=0)


def parse_asr_table(all_results, metric='txt_r1'):
    """
    Build a matrix: rows=source_model, cols=victim_model, values=ASR.
    all_results: {(source, dataset): DataFrame}
    """
    sources = list(set(k[0] for k in all_results.keys()))
    sources.sort(key=lambda x: MODEL_NAMES.index(x) if x in MODEL_NAMES else 99)
    victims = list(MODEL_NAMES)

    table = np.zeros((len(sources), len(victims)))
    for i, src in enumerate(sources):
        for j, vic in enumerate(victims):
            key = (src, 'flickr30k')  # default to flickr30k
            if key in all_results:
                df = all_results[key]
                col_name = f'{vic} t2i' if metric.startswith('img') else f'{vic} i2t'
                if col_name in df.index:
                    idx_map = {'txt_r1': 0, 'txt_r5': 1, 'txt_r10': 2,
                               'img_r1': 0, 'img_r5': 1, 'img_r10': 2}
                    row_idx = idx_map.get(metric, 0)
                    if len(df.loc[col_name]) > row_idx:
                        table[i, j] = df.loc[col_name].iloc[row_idx]
    return table, sources, victims


def plot_asr_heatmap(ax, table, sources, victims, title, cmap='YlOrRd'):
    """Plot ASR as a heatmap with numbers."""
    im = ax.imshow(table, cmap=cmap, aspect='auto', vmin=0, vmax=100)
    for i in range(len(sources)):
        for j in range(len(victims)):
            val = table[i, j]
            color = 'white' if val > 50 else 'black'
            ax.text(j, i, f'{val:.1f}', ha='center', va='center', fontsize=9, color=color, fontweight='bold')
    ax.set_xticks(range(len(victims)))
    ax.set_xticklabels(victims, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(len(sources)))
    ax.set_yticklabels([MODEL_LABELS[MODEL_NAMES.index(s)] if s in MODEL_NAMES else s for s in sources], fontsize=9)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('Victim Model', fontsize=10)
    ax.set_ylabel('Source (Attack) Model', fontsize=10)
    plt.colorbar(im, ax=ax, shrink=0.8, label='ASR (%)')


def plot_grouped_bars(ax, table, sources, victims, title, color='#2196F3'):
    """Plot ASR as grouped bar chart."""
    x = np.arange(len(victims))
    width = 0.8 / len(sources)
    for i, src in enumerate(sources):
        offset = (i - len(sources) / 2 + 0.5) * width
        label = MODEL_LABELS[MODEL_NAMES.index(src)] if src in MODEL_NAMES else src
        bars = ax.bar(x + offset, table[i], width, label=label, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(victims, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('ASR (%)', fontsize=10)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(fontsize=7, loc='upper right')
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)


def plot_method_comparison(ax, source_models, datasets, all_results, victim='ALBEF', kind='txt_r1'):
    """Compare different source models attacking the same victim (Table 1 style)."""
    data = {}
    for src in source_models:
        data[src] = {'TR': 0, 'IR': 0}
        for ds in datasets:
            key = (src, ds)
            if key in all_results:
                df = all_results[key]
                # Text Retrieval
                tr_col = f'{victim} i2t'
                if tr_col in df.index:
                    data[src]['TR'] = max(data[src]['TR'], df.loc[tr_col].iloc[0])
                # Image Retrieval
                ir_col = f'{victim} t2i'
                if ir_col in df.index:
                    data[src]['IR'] = max(data[src]['IR'], df.loc[ir_col].iloc[0])

    src_labels = [MODEL_LABELS[MODEL_NAMES.index(s)] if s in MODEL_NAMES else s for s in source_models]
    tr_vals = [data[s]['TR'] for s in source_models]
    ir_vals = [data[s]['IR'] for s in source_models]

    x = np.arange(len(src_labels))
    w = 0.35
    ax.bar(x - w/2, tr_vals, w, label='TR (Text Retrieval)', color='#2196F3', alpha=0.85)
    ax.bar(x + w/2, ir_vals, w, label='IR (Image Retrieval)', color='#FF5722', alpha=0.85)
    # Annotate
    for i, (tr, ir) in enumerate(zip(tr_vals, ir_vals)):
        ax.text(i - w/2, tr + 1, f'{tr:.1f}', ha='center', fontsize=7)
        ax.text(i + w/2, ir + 1, f'{ir:.1f}', ha='center', fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(src_labels, fontsize=9)
    ax.set_ylabel('ASR (%)', fontsize=10)
    ax.set_title(f'Attack Success Rate against {victim}', fontsize=12, fontweight='bold')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)


def create_summary_figure(all_results, output_path):
    """Create a comprehensive 6-panel figure."""
    source_models = sorted(set(k[0] for k in all_results.keys()),
                           key=lambda x: MODEL_NAMES.index(x) if x in MODEL_NAMES else 99)

    fig = plt.figure(figsize=(20, 12))

    # Panel 1: ASR heatmap - TR @1 (flickr30k)
    ax1 = fig.add_subplot(2, 3, 1)
    table_tr1, srcs, vics = parse_asr_table(
        {k: v for k, v in all_results.items() if k[1] == 'flickr30k'}, 'txt_r1')
    plot_asr_heatmap(ax1, table_tr1, srcs, vics, 'ASR (%) - Text Retrieval R@1 (Flickr30K)')

    # Panel 2: ASR heatmap - IR @1 (flickr30k)
    ax2 = fig.add_subplot(2, 3, 2)
    table_ir1, srcs, vics = parse_asr_table(
        {k: v for k, v in all_results.items() if k[1] == 'flickr30k'}, 'img_r1')
    plot_asr_heatmap(ax2, table_ir1, srcs, vics, 'ASR (%) - Image Retrieval R@1 (Flickr30K)')

    # Panel 3: ASR heatmap - TR @1 (mscoco)
    ax3 = fig.add_subplot(2, 3, 3)
    table_tr1_coco, srcs_c, vics_c = parse_asr_table(
        {k: v for k, v in all_results.items() if k[1] == 'mscoco'}, 'txt_r1')
    plot_asr_heatmap(ax3, table_tr1_coco, srcs_c, vics_c, 'ASR (%) - Text Retrieval R@1 (MSCOCO)')

    # Panel 4: Per-victim bar chart (average over sources)
    ax4 = fig.add_subplot(2, 3, 4)
    avg_asr = table_tr1.mean(axis=0) if table_tr1.any() else np.zeros(len(vics))
    colors = ['#FF6B6B' if v == srcs[0] else '#4ECDC4' if v == srcs[0] else '#45B7D1'
              for v in vics]
    ax4.bar(vics, avg_asr, color=colors, alpha=0.85)
    for i, v in enumerate(avg_asr):
        ax4.text(i, v + 1, f'{v:.1f}', ha='center', fontsize=9, fontweight='bold')
    ax4.set_ylabel('Avg ASR (%) across all sources', fontsize=10)
    ax4.set_title('Average Attack Transferability (Flickr30K TR)', fontsize=12, fontweight='bold')
    ax4.set_ylim(0, 105)
    ax4.grid(axis='y', alpha=0.3)

    # Panel 5: White-box vs Black-box comparison
    ax5 = fig.add_subplot(2, 3, 5)
    if len(srcs) >= 1:
        # White-box: diagonal elements, Black-box: off-diagonal
        wb_scores = []
        bb_scores = []
        for i in range(len(srcs)):
            for j in range(len(vics)):
                if i == j:
                    wb_scores.append(table_tr1[i, j])
                else:
                    bb_scores.append(table_tr1[i, j])
        ax5.boxplot([wb_scores, bb_scores], labels=['White-box', 'Black-box'], patch_artist=True,
                    boxprops=dict(facecolor='#FFE0B2'), medianprops=dict(color='#E65100'))
        ax5.set_ylabel('ASR (%)', fontsize=10)
        ax5.set_title('White-box vs Black-box Attack Transferability', fontsize=12, fontweight='bold')
        ax5.grid(axis='y', alpha=0.3)

    # Panel 6: Method comparison (bar chart)
    ax6 = fig.add_subplot(2, 3, 6)
    if source_models:
        plot_method_comparison(ax6, source_models, ['flickr30k'], all_results,
                               victim=MODEL_NAMES[0], kind='txt_r1')

    plt.tight_layout(pad=3)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {output_path}')
    plt.close()


def create_simple_table(all_results, output_path):
    """Export a simple markdown table summarizing all results."""
    lines = []
    for ds in DATASETS:
        lines.append(f'\n## {ds.upper()}\n')
        for metric_name, metric_label in [('txt_r1', 'TR R@1'), ('img_r1', 'IR R@1')]:
            table, srcs, vics = parse_asr_table(
                {k: v for k, v in all_results.items() if k[1] == ds}, metric_name)
            lines.append(f'\n### {metric_label}\n')
            header = '| Source \\ Victim | ' + ' | '.join(vics) + ' |'
            sep = '|' + '|'.join(['---'] * (len(vics) + 1)) + '|'
            lines.append(header)
            lines.append(sep)
            for i, src in enumerate(srcs):
                vals = ' | '.join([f'{table[i,j]:.1f}' for j in range(len(vics))])
                lines.append(f'| {src} | {vals} |')

    with open(output_path, 'w') as f:
        f.write('# C-PGC Attack Success Rate Results\n')
        f.write('\n'.join(lines))
    print(f'Saved: {output_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize C-PGC evaluation results')
    parser.add_argument('--result_dir', type=str, default='./outputs/result',
                        help='Directory containing evaluation Excel files')
    parser.add_argument('--output_dir', type=str, default='./outputs/figures',
                        help='Directory to save figures')
    args = parser.parse_args()

    print(f'Reading results from: {args.result_dir}')
    all_results = {}
    for fname in sorted(os.listdir(args.result_dir)):
        if fname.endswith('.xlsx'):
            parts = fname.replace('.xlsx', '').rsplit('_', 1)
            if len(parts) == 2:
                src, ds = parts
                df = load_results(args.result_dir, src, ds)
                if df is not None:
                    all_results[(src, ds)] = df
                    print(f'  Loaded: {src} x {ds}')

    if not all_results:
        print('No results found! Please run eval.py first.')
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    # Generate figures
    create_summary_figure(all_results, os.path.join(args.output_dir, 'summary_comparison.png'))
    create_simple_table(all_results, os.path.join(args.output_dir, 'result_table.md'))

    # Also generate per-dataset detailed figures
    for ds in DATASETS:
        ds_results = {k: v for k, v in all_results.items() if k[1] == ds}
        if not ds_results:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for ax, metric, title_suffix in [
            (axes[0], 'txt_r1', 'Text Retrieval R@1'),
            (axes[1], 'img_r1', 'Image Retrieval R@1'),
        ]:
            table, srcs, vics = parse_asr_table(ds_results, metric)
            plot_asr_heatmap(ax, table, srcs, vics, f'ASR (%) - {title_suffix} ({ds})')
        plt.tight_layout()
        path = os.path.join(args.output_dir, f'asr_heatmap_{ds}.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'Saved: {path}')

    print('\nDone! All figures saved to:', args.output_dir)
