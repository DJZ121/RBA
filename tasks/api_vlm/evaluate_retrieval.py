import argparse
import base64
import csv
import io
import json
import random
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tasks.api_vlm.openai_compatible import ApiResponseError, OpenAICompatibleRankingClient


SYSTEM_PROMPT = (
    'You are a deterministic vision-language retrieval ranker for an authorized robustness '
    'evaluation. Rank every supplied candidate from best semantic match to worst. Return only '
    'a JSON object of the form {"ranking":["candidate_id", ...]}. Include every candidate ID '
    'exactly once. Do not add explanations.'
)


def parse_args():
    parser = argparse.ArgumentParser(description='API VLM black-box candidate retrieval evaluation')
    parser.add_argument('--manifest_dir', required=True)
    parser.add_argument('--api_endpoint', required=True,
                        help='Full OpenAI-compatible chat-completions endpoint URL.')
    parser.add_argument('--api_model', required=True)
    parser.add_argument('--api_key_env', default='VLM_API_KEY')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--candidate_size', type=int, default=20)
    parser.add_argument('--directions', choices=['tr', 'ir', 'both'], default='both')
    parser.add_argument('--max_queries_per_direction', type=int, default=50,
                        help='Safety default is 50. Set 0 explicitly for the complete exported split.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--timeout', type=int, default=120)
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--retry_delay', type=float, default=2.0)
    parser.add_argument('--max_failed_requests', type=int, default=0,
                        help='Strict default: abort after the first permanently invalid/refused request.')
    parser.add_argument('--no_json_mode', action='store_true',
                        help='Disable response_format for relays that do not support JSON mode.')
    parser.add_argument('--allow_insecure_http', action='store_true',
                        help='Allow a non-HTTPS private relay. API keys are otherwise protected from plaintext transport.')
    parser.add_argument('--skip_vision_preflight', action='store_true',
                        help='Skip the red/blue image-dependency check. Not recommended for research runs.')
    return parser.parse_args()


def load_manifest(manifest_dir):
    manifest_dir = Path(manifest_dir)
    rows = []
    with open(manifest_dir / 'manifest.jsonl', encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError('The API sample manifest is empty')
    return manifest_dir, rows


def image_data_url(path):
    payload = base64.b64encode(Path(path).read_bytes()).decode('ascii')
    return f'data:image/png;base64,{payload}'


def solid_color_data_url(rgb):
    buffer = io.BytesIO()
    Image.new('RGB', (32, 32), rgb).save(buffer, format='PNG')
    payload = base64.b64encode(buffer.getvalue()).decode('ascii')
    return f'data:image/png;base64,{payload}'


def run_vision_preflight(client):
    cases = [
        ('red', (255, 0, 0), ['blue', 'red']),
        ('blue', (0, 0, 255), ['red', 'blue']),
    ]
    for expected, rgb, candidate_ids in cases:
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': [
                {'type': 'text', 'text': (
                    'Rank both descriptions for the image:\n'
                    'red: a completely solid red square\n'
                    'blue: a completely solid blue square')},
                {'type': 'image_url', 'image_url': {
                    'url': solid_color_data_url(rgb), 'detail': 'high'}},
            ]},
        ]
        ranking = client.rank(f'vision_preflight:{expected}', messages, candidate_ids)
        if ranking[0] != expected:
            raise RuntimeError(
                f'Vision preflight failed for {expected} image: API ranked {ranking[0]} first. '
                'The selected model may be text-only or the relay may be dropping image inputs.')


def choose_candidates(all_ids, positive_ids, candidate_size, seed):
    if candidate_size < 10:
        raise ValueError('--candidate_size must be at least 10 to report R@1/R@5/R@10')
    positive_ids = list(positive_ids)
    if candidate_size < len(positive_ids):
        raise ValueError('--candidate_size is smaller than the number of ground-truth candidates')
    if candidate_size > len(all_ids):
        raise ValueError('--candidate_size exceeds the available candidate count')
    positive_set = set(positive_ids)
    negatives = [value for value in all_ids if value not in positive_set]
    rng = random.Random(seed + int(positive_ids[0]) * 1000003)
    selected = rng.sample(negatives, candidate_size - len(positive_ids)) + positive_ids
    rng.shuffle(selected)
    return selected


def tr_messages(query_row, captions_by_id, candidate_ids, condition, manifest_dir):
    image_key = 'clean_image' if condition == 'clean' else 'adversarial_image'
    text_key = 'clean' if condition == 'clean' else 'adversarial'
    lines = []
    for text_id in candidate_ids:
        caption = captions_by_id[text_id][text_key]
        lines.append(f't{text_id}: {caption}')
    content = [
        {'type': 'text', 'text': 'Rank these caption candidates for the query image:\n' + '\n'.join(lines)},
        {'type': 'image_url', 'image_url': {
            'url': image_data_url(manifest_dir / query_row[image_key]), 'detail': 'high'}},
    ]
    return [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': content},
    ], [f't{value}' for value in candidate_ids], [
        f't{caption["text_id"]}' for caption in query_row['captions']]


def ir_messages(query_row, caption, rows_by_id, candidate_ids, condition, manifest_dir):
    image_key = 'clean_image' if condition == 'clean' else 'adversarial_image'
    text_key = 'clean' if condition == 'clean' else 'adversarial'
    content = [{
        'type': 'text',
        'text': f'Query caption: {caption[text_key]}\nRank all candidate images below.',
    }]
    for image_id in candidate_ids:
        content.extend([
            {'type': 'text', 'text': f'Candidate i{image_id}:'},
            {'type': 'image_url', 'image_url': {
                'url': image_data_url(manifest_dir / rows_by_id[image_id][image_key]),
                'detail': 'high'}},
        ])
    return [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': content},
    ], [f'i{value}' for value in candidate_ids], [f'i{query_row["image_id"]}']


def retrieval_metrics(paired_results):
    clean_ranks = [row['clean_rank'] for row in paired_results]
    adversarial_ranks = [row['adversarial_rank'] for row in paired_results]
    metrics = {'queries': len(paired_results)}
    for k in (1, 5, 10):
        clean_success = [index for index, rank in enumerate(clean_ranks) if rank <= k]
        adversarial_success = {index for index, rank in enumerate(adversarial_ranks) if rank <= k}
        attacked = sum(index not in adversarial_success for index in clean_success)
        metrics[f'Clean_R@{k}'] = round(100.0 * len(clean_success) / max(len(clean_ranks), 1), 2)
        metrics[f'Adv_R@{k}'] = round(100.0 * len(adversarial_success) / max(len(adversarial_ranks), 1), 2)
        metrics[f'ASR@{k}'] = round(100.0 * attacked / max(len(clean_success), 1), 2)
        metrics[f'clean_success_denominator@{k}'] = len(clean_success)
    return metrics


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    with open(path, encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path, row):
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        handle.flush()


def redacted_endpoint(endpoint):
    parts = urlsplit(endpoint)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, '', ''))


def main():
    args = parse_args()
    manifest_dir, rows = load_manifest(args.manifest_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_id = {int(row['image_id']): row for row in rows}
    all_image_ids = sorted(rows_by_id)
    captions_by_id = {
        int(caption['text_id']): caption
        for row in rows for caption in row['captions']
    }
    all_text_ids = sorted(captions_by_id)
    client = OpenAICompatibleRankingClient(
        args.api_endpoint, args.api_model, args.api_key_env, output_dir,
        timeout=args.timeout, retries=args.retries, retry_delay=args.retry_delay,
        use_json_mode=not args.no_json_mode, allow_insecure_http=args.allow_insecure_http)
    query_results_path = output_dir / 'query_results.jsonl'
    query_results = load_jsonl(query_results_path)
    completed_queries = {(row['direction'], int(row['query_id'])) for row in query_results}
    failures = []
    run_completed = False

    run_config = {
        'manifest_dir': str(manifest_dir),
        'api_endpoint': redacted_endpoint(args.api_endpoint),
        'api_model': args.api_model,
        'api_key_env': args.api_key_env,
        'candidate_size': args.candidate_size,
        'directions': args.directions,
        'max_queries_per_direction': args.max_queries_per_direction,
        'seed': args.seed,
        'timeout': args.timeout,
        'retries': args.retries,
        'max_failed_requests': args.max_failed_requests,
        'json_mode': not args.no_json_mode,
        'allow_insecure_http': args.allow_insecure_http,
        'vision_preflight': not args.skip_vision_preflight,
    }
    run_config_path = output_dir / 'run_config.json'
    if run_config_path.is_file():
        with open(run_config_path, encoding='utf-8') as handle:
            previous_config = json.load(handle)
        if previous_config != run_config:
            raise ValueError(
                f'Output directory contains a different API evaluation configuration: {run_config_path}')
    else:
        with open(run_config_path, 'w', encoding='utf-8') as handle:
            json.dump(run_config, handle, indent=2, ensure_ascii=False)

    directions = ['TR', 'IR'] if args.directions == 'both' else [args.directions.upper()]
    try:
        if not args.skip_vision_preflight:
            run_vision_preflight(client)
        for direction in directions:
            queries = []
            if direction == 'TR':
                queries = [(row, None) for row in rows]
            else:
                queries = [(row, caption) for row in rows for caption in row['captions']]
            if args.max_queries_per_direction > 0:
                queries = queries[:args.max_queries_per_direction]
            for query_index, (row, caption) in enumerate(queries):
                numeric_query_id = int(row['image_id']) if direction == 'TR' else int(caption['text_id'])
                if (direction, numeric_query_id) in completed_queries:
                    continue
                if direction == 'TR':
                    positive_ids = [int(item['text_id']) for item in row['captions']]
                    candidate_ids = choose_candidates(
                        all_text_ids, positive_ids, args.candidate_size,
                        args.seed + query_index)
                else:
                    candidate_ids = choose_candidates(
                        all_image_ids, [int(row['image_id'])], args.candidate_size,
                        args.seed + query_index)
                ranks = {}
                failed = False
                for condition in ('clean', 'adversarial'):
                    if direction == 'TR':
                        messages, candidate_labels, positive_labels = tr_messages(
                            row, captions_by_id, candidate_ids, condition, manifest_dir)
                        query_id = f'TR:{row["image_id"]}:{condition}'
                    else:
                        messages, candidate_labels, positive_labels = ir_messages(
                            row, caption, rows_by_id, candidate_ids, condition, manifest_dir)
                        query_id = f'IR:{caption["text_id"]}:{condition}'
                    try:
                        ranking = client.rank(query_id, messages, candidate_labels)
                        ranks[condition] = min(ranking.index(label) + 1 for label in positive_labels)
                    except ApiResponseError as exc:
                        failures.append({
                            'query_id': query_id,
                            'direction': direction,
                            'condition': condition,
                            'category': exc.category,
                            'detail': str(exc)[:1000],
                        })
                        write_csv(output_dir / 'failed_requests.csv', failures)
                        if len(failures) > args.max_failed_requests:
                            raise RuntimeError(
                                f'API audit stopped the run: {len(failures)} permanently failed/refused '
                                f'requests exceeds --max_failed_requests={args.max_failed_requests}.') from exc
                        failed = True
                        break
                if not failed:
                    result_row = {
                        'direction': direction,
                        'query_id': numeric_query_id,
                        'positive_image_id': int(row['image_id']),
                        'candidate_ids': json.dumps(candidate_ids),
                        'clean_rank': ranks['clean'],
                        'adversarial_rank': ranks['adversarial'],
                    }
                    query_results.append(result_row)
                    completed_queries.add((direction, numeric_query_id))
                    append_jsonl(query_results_path, result_row)
        run_completed = True
    finally:
        with open(output_dir / 'audit_summary.json', 'w', encoding='utf-8') as handle:
            json.dump({
                'model': args.api_model,
                'endpoint': redacted_endpoint(args.api_endpoint),
                'candidate_size': args.candidate_size,
                'counts': client.counts,
                'permanent_failures': len(failures),
                'status': ('complete' if run_completed and not failures else
                           'complete_with_failures' if run_completed else 'incomplete_or_failed_audit'),
            }, handle, indent=2, ensure_ascii=False)

    summaries = []
    for direction in directions:
        direction_rows = [row for row in query_results if row['direction'] == direction]
        summaries.append({
            'api_model': args.api_model,
            'protocol': f'fixed_candidate_retrieval_{args.candidate_size}',
            'direction': direction,
            **retrieval_metrics(direction_rows),
            'failed_requests': len(failures),
        })
    write_csv(output_dir / 'query_results.csv', query_results)
    write_csv(output_dir / 'api_blackbox_retrieval_summary.csv', summaries)
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
