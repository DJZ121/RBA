import hashlib
import json
import os
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests


REFUSAL_MARKERS = (
    "i can't assist", "i cannot assist", "i can't comply", "i cannot comply",
    "i'm unable", "i am unable", "cannot analyze", "can't analyze",
    "sorry, but i", "not able to help", "cannot fulfill",
    "无法协助", "无法帮助", "不能协助", "不能帮助", "无法完成", "拒绝回答",
)


class ApiResponseError(RuntimeError):
    def __init__(self, category, message):
        super().__init__(message)
        self.category = category


def extract_message_text(payload):
    try:
        choice = payload['choices'][0]
        message = choice['message']
    except (KeyError, IndexError, TypeError) as exc:
        raise ApiResponseError('schema_error', f'Missing choices[0].message: {exc}')
    if choice.get('finish_reason') in {'content_filter', 'safety', 'blocked'}:
        raise ApiResponseError('refusal', f'finish_reason={choice.get("finish_reason")}')
    if message.get('refusal'):
        raise ApiResponseError('refusal', str(message['refusal']))
    content = message.get('content')
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [item.get('text', '') for item in content if isinstance(item, dict)]
        return ''.join(parts).strip()
    raise ApiResponseError('schema_error', 'message.content is neither a string nor a content list')


def parse_ranking(text, candidate_ids):
    lowered = text.lower()
    if any(marker in lowered for marker in REFUSAL_MARKERS):
        raise ApiResponseError('refusal', text[:500])
    candidate_ids = [str(value) for value in candidate_ids]
    stripped = text.strip()
    if stripped.startswith('```'):
        lines = stripped.splitlines()
        if lines and lines[0].startswith('```'):
            lines = lines[1:]
        if lines and lines[-1].strip() == '```':
            lines = lines[:-1]
        stripped = '\n'.join(lines).strip()
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ApiResponseError('invalid_json', f'{exc}: {text[:500]}')
    ranking = payload.get('ranking') if isinstance(payload, dict) else None
    if not isinstance(payload, dict) or set(payload) != {'ranking'}:
        raise ApiResponseError('schema_error', 'Response must contain only the ranking field')
    if not isinstance(ranking, list):
        raise ApiResponseError('schema_error', 'Response must contain a ranking list')
    ranking = [str(value) for value in ranking]
    if len(ranking) != len(candidate_ids):
        raise ApiResponseError('schema_error', 'Ranking length does not match the candidate count')
    if len(set(ranking)) != len(ranking):
        raise ApiResponseError('schema_error', 'Ranking contains duplicate candidate IDs')
    if set(ranking) != set(candidate_ids):
        raise ApiResponseError('schema_error', 'Ranking IDs do not exactly match the supplied candidates')
    return ranking


class OpenAICompatibleRankingClient:
    def __init__(self, endpoint, model, api_key_env, output_dir, timeout=120,
                 retries=3, retry_delay=2.0, use_json_mode=True, allow_insecure_http=False):
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ValueError(f'API key environment variable is not set: {api_key_env}')
        endpoint_parts = urlsplit(endpoint)
        local_hosts = {'127.0.0.1', 'localhost', '::1'}
        if endpoint_parts.scheme != 'https' and endpoint_parts.hostname not in local_hosts \
                and not allow_insecure_http:
            raise ValueError('Refusing to send an API key over non-HTTPS. Use HTTPS or explicitly set '
                             '--allow_insecure_http for a trusted private relay.')
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.retries = max(0, retries)
        self.retry_delay = max(0.0, retry_delay)
        self.use_json_mode = use_json_mode
        self.output_dir = Path(output_dir)
        self.cache_dir = self.output_dir / 'response_cache'
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.audit_path = self.output_dir / 'api_audit.jsonl'
        self.session = requests.Session()
        self.counts = {
            'network_error': 0, 'http_error': 0, 'refusal': 0,
            'invalid_json': 0, 'schema_error': 0, 'accepted': 0,
            'cache_hit': 0, 'retries': 0,
        }

    def _audit(self, request_id, attempt, status, detail='', http_status=None):
        row = {
            'request_id': request_id,
            'attempt': attempt,
            'status': status,
            'http_status': http_status,
            'detail': detail[:1000],
            'timestamp': time.time(),
        }
        with open(self.audit_path, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

    def rank(self, request_id, messages, candidate_ids):
        body = {
            'model': self.model,
            'messages': messages,
            'temperature': 0,
            'max_tokens': max(256, len(candidate_ids) * 16),
        }
        if self.use_json_mode:
            body['response_format'] = {'type': 'json_object'}
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode('utf-8')).hexdigest()
        cache_path = self.cache_dir / f'{digest}.json'
        if cache_path.is_file():
            with open(cache_path, encoding='utf-8') as handle:
                cached = json.load(handle)
            ranking = parse_ranking(cached['text'], candidate_ids)
            self.counts['cache_hit'] += 1
            self._audit(request_id, 0, 'cache_hit')
            return ranking

        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
        }
        last_error = None
        for attempt in range(1, self.retries + 2):
            if attempt > 1:
                self.counts['retries'] += 1
                time.sleep(self.retry_delay * (2 ** (attempt - 2)))
            try:
                response = self.session.post(
                    self.endpoint, headers=headers, json=body, timeout=self.timeout)
            except requests.RequestException as exc:
                last_error = ApiResponseError('network_error', str(exc))
                self.counts['network_error'] += 1
                self._audit(request_id, attempt, 'network_error', str(exc))
                continue
            if not response.ok:
                last_error = ApiResponseError(
                    'http_error', f'HTTP {response.status_code}: {response.text[:500]}')
                self.counts['http_error'] += 1
                self._audit(request_id, attempt, 'http_error', response.text,
                            http_status=response.status_code)
                continue
            try:
                payload = response.json()
                text = extract_message_text(payload)
                ranking = parse_ranking(text, candidate_ids)
            except (ValueError, ApiResponseError) as exc:
                last_error = exc if isinstance(exc, ApiResponseError) else ApiResponseError('invalid_json', str(exc))
                self.counts[last_error.category] = self.counts.get(last_error.category, 0) + 1
                self._audit(request_id, attempt, last_error.category, str(last_error))
                continue
            with open(cache_path, 'w', encoding='utf-8') as handle:
                json.dump({'text': text, 'ranking': ranking}, handle, ensure_ascii=False)
            self.counts['accepted'] += 1
            self._audit(request_id, attempt, 'accepted')
            return ranking
        raise last_error or ApiResponseError('unknown_error', 'API request failed without a reason')
