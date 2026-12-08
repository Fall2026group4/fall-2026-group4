"""Numerical parity: the deployed site (Modal) against the local research backend (EC2), through the public HTTP API.

Identical requests go to both. Every field of the responses is compared:
* numbers by absolute difference;
* strings, booleans and token sequences exactly;
* timing fields are ignored.

Requests are paced to stay inside the public rate limits (predict 20/min, generate 4/min per visitor).

    python parity_check.py --local http://127.0.0.1:8000 --remote https://<deployed-url> --out parity.json

Criteria (fixed before the first run):
* PASS if every string, boolean and token sequence is equal and every number differs by at most 1e-5;
* "bit-identical" is reported when the largest difference is 0.
"""
import argparse, json, time, urllib.request

TIMING = ('elapsed_ms', 'timing', 'prefill_ms', 'decode_ms', 'ms_per_token', 'metrics_ms', 'load_seconds')
TOL = 1e-5
PROMPTS = [
    'The capital of France is',
    'In 1969, Neil Armstrong became the first person to',
    'def fibonacci(n):\n    if n < 2:\n        return n\n    return',
    'Sparse autoencoders decompose model activations into',
    'The quick brown fox jumps over the lazy',
    'Ünïcödé “quotes” — and emoji 🙂 are handled by the',
]
GENERATIONS = [
    ('gpt2', 'Once upon a time', 64, {'method': 'greedy'}),
    ('gemma', 'Once upon a time', 64, {'method': 'greedy'}),
    ('gpt2', 'The history of science shows that', 128, {'method': 'sample', 'temperature': 0.7, 'top_p': 0.9, 'seed': 7}),
    ('gemma', 'The history of science shows that', 128, {'method': 'sample', 'temperature': 0.7, 'top_p': 0.9, 'seed': 7}),
]


def post(url, payload, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()


def sse(text):
    events, ev = [], None
    for line in text.splitlines():
        if line.startswith('event:'):
            ev = line.split(':', 1)[1].strip()
        elif line.startswith('data:'):
            events.append((ev, json.loads(line[5:])))
    return events


def diff(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in TIMING:
                continue
            if k not in a or k not in b:
                out['mismatch'].append(f'{path}.{k}: missing on one side')
            else:
                diff(a[k], b[k], f'{path}.{k}', out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out['mismatch'].append(f'{path}: length {len(a)} != {len(b)}')
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f'{path}[{i}]', out)
    elif isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or a is None:
        if a != b:
            out['mismatch'].append(f'{path}: {a!r} != {b!r}')
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        d = abs(a - b)
        out['n_numbers'] += 1
        if d > out['max_abs']:
            out['max_abs'], out['max_at'] = d, path
        if d > TOL:
            out['mismatch'].append(f'{path}: {a} vs {b} (|d|={d:.3g})')
    elif a != b:
        out['mismatch'].append(f'{path}: {a!r} != {b!r}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--local', required=True); ap.add_argument('--remote', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    results = []
    for model in ('gpt2', 'gemma'):
        for p in PROMPTS:
            row = {'kind': 'predict', 'model': model, 'prompt': p, 'mismatch': [], 'n_numbers': 0, 'max_abs': 0.0, 'max_at': None}
            loc = json.loads(post(f'{a.local}/api/predict', {'model': model, 'text': p}))
            rem = json.loads(post(f'{a.remote}/api/predict', {'model': model, 'text': p}))
            diff(loc, rem, 'predict', row)
            results.append(row)
            print(f"predict {model:5s} max|d|={row['max_abs']:.2e} mismatches={len(row['mismatch'])}  {p[:40]!r}", flush=True)
            time.sleep(3.5)
    for model, p, n, dec in GENERATIONS:
        payload = {'model': model, 'text': p, 'max_new': n, 'decoding': dec}
        row = {'kind': 'generate', 'model': model, 'prompt': p, 'max_new': n, 'decoding': dec, 'mismatch': [], 'n_numbers': 0,
               'max_abs': 0.0, 'max_at': None}
        loc, rem = sse(post(f'{a.local}/api/generate', payload)), sse(post(f'{a.remote}/api/generate', payload))
        row['events'] = [len(loc), len(rem)]
        diff([list(e) for e in loc], [list(e) for e in rem], 'generate', row)
        results.append(row)
        print(f"generate {model:5s} {n} {dec['method']:6s} events {len(loc)}/{len(rem)} max|d|={row['max_abs']:.2e} "
              f"mismatches={len(row['mismatch'])}", flush=True)
        time.sleep(20)
    summary = {'requests': len(results), 'pass': sum(not r['mismatch'] for r in results),
               'numbers_compared': sum(r['n_numbers'] for r in results),
               'max_abs_diff': max(r['max_abs'] for r in results), 'tolerance': TOL,
               'bit_identical': all(r['max_abs'] == 0 and not r['mismatch'] for r in results)}
    json.dump({'summary': summary, 'results': results}, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
