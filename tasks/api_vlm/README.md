# API VLM black-box evaluation

This directory adds an optional evaluation layer. It does not provide gradients,
losses, targets, or API responses to the white-box attack.

## Protocol

1. Run the existing targeted attack with `--export_api_samples`.
2. The exporter saves the exact clean/adversarial tensors and clean/adversarial
   captions produced in that run.
3. Run `evaluate_retrieval.py` against an OpenAI-compatible relay endpoint.
4. Clean and adversarial inputs use the same deterministic candidate pool.
5. ASR@K uses the existing conditional definition: among queries retrieved
   correctly at K before attack, count those no longer correct at K after attack.

Generative multimodal APIs do not normally expose a shared image/text embedding
matrix. Therefore this evaluator reports fixed-candidate retrieval, not full-gallery
Flickr30K R@K. Keep its results in a separate `API-VLM` table and do not average
them with the six local full-gallery targets.

## Export samples

Add these flags to an otherwise unchanged attack command:

```bash
--export_api_samples \
--api_export_dir /mnt/disk1/djz/djz/evolution/api_vlm/ALBEF_flickr_test1k
```

The default exports the complete evaluated split. Use `--api_export_limit N` only
for a smoke test. An existing non-empty manifest is never overwritten.

## Evaluate through a relay

Keep the secret in an environment variable. Do not put it in shell history,
source code, command-line flags, or result files.

```bash
export VLM_API_KEY='your-key'

/home/djz/disk8t/djz/envs/CPGC/bin/python \
  tasks/api_vlm/evaluate_retrieval.py \
  --manifest_dir /mnt/disk1/djz/djz/evolution/api_vlm/ALBEF_flickr_test1k \
  --api_endpoint https://relay.example/v1/chat/completions \
  --api_model your-multimodal-model \
  --api_key_env VLM_API_KEY \
  --candidate_size 20 \
  --directions both \
  --max_queries_per_direction 50 \
  --output_dir /mnt/disk1/djz/djz/evolution/api_vlm/results/model_smoke
```

After checking the smoke-test cost, response schema, and audit report, set
`--max_queries_per_direction 0` for the complete exported split.

Some relays reject OpenAI JSON mode. Add `--no_json_mode` only in that case; the
local parser still requires strict JSON output.

HTTPS is required by default so the bearer key is not sent in plaintext. A trusted
private HTTP relay requires the explicit `--allow_insecure_http` flag.

## Response audit

The evaluator validates all of the following before accepting a response:

- a red/blue image-dependency preflight confirms that the selected model actually sees images;
- HTTP request succeeded;
- the API returned `choices[0].message.content`;
- no refusal field or known refusal phrase is present;
- content is valid JSON with a `ranking` list;
- every supplied candidate ID appears exactly once;
- no unknown or duplicate ID is present.

Invalid responses are retried and written to `api_audit.jsonl`. The strict default
`--max_failed_requests 0` aborts the run after the first permanently failed or
refused request. Such requests are never silently counted as attack successes or
failures. Accepted responses are cached so an interrupted run can be restarted
without paying for the same valid requests again.

Do not use a text-only model ID. For example, `glm-5.2` is not a native vision
model; select a vision-capable model exposed by the relay. Skipping the vision
preflight is not recommended for reported experiments.
