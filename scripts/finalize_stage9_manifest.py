"""Create or verify the portable Stage 9 release evidence manifest (read-only verification)."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/stage9/stage9_final_manifest.json'
FILES = [
    'README.md', 'pyproject.toml', 'specification/benchmark_specification_v1.0.md',
    'results/stage8/stage8_final_manifest.json',
    'results/stage9/replay_comparison.csv', 'results/stage9/replay_summary.json',
    'scripts/compare_stage9_replays.py', 'scripts/finalize_stage9_manifest.py',
] + ['environment/stage9_final/' + n for n in (
    'requirements_final.txt', 'environment_manifest.json', 'model_assets_manifest.json',
)] + ['docs/stages/stage9/' + n for n in (
    'reproducibility_protocol.md', 'environment_restoration_report.md', 'replay_report.md',
    'analytical_reproducibility_report.md', 'reproduction_guide.md', 'stage9_final_report.md',
    'stage9_closeout.md', 'stage_9.typ',
)]

def load(p):
    return json.loads(p.read_text(encoding='utf-8'))

def digest(name):
    with (ROOT / name).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def build():
    old = load(ROOT / 'results/stage8/stage8_final_manifest.json')['sha256']
    if len(old) != 109:
        raise ValueError('Expected 109 historical hashes')
    for name, expected in old.items():
        if digest(name) != expected:
            raise ValueError(f'Historical SHA-256 mismatch: {name}')
    replay = load(ROOT / 'results/stage9/replay_summary.json')
    if replay['counts'] != {'exact': 11} or len(replay['runs']) != 11:
        raise ValueError('Expected 11 exact control replays')
    expected = {'869cc2c136042b9e','327f58e0ac2bb26e','23c184239176c761','0c72bd9eea6b6d05','9da9c6edc6106b3b','07824df336aebe74','ad9dfefce41dead6','174b2e8af78cc0f8','2f03242cb8d0150d','70478d780e951f44','b21f4bcef3f3e340'}
    if {r['run_id'] for r in replay['runs']} != expected or any(r['classification'] != 'exact' or r['errors'] or r['unavailable'] for r in replay['runs']):
        raise ValueError('Unexpected replay evidence')
    print('Stage 8 final manifest: 109/109 verified')
    return {'schema_version':'stage9.closeout.v1', 'release_tag_target':'v1.0',
            'status':'release_candidate_evidence_frozen', 'scope':'portable_release_evidence',
            'accepted_steps':{'9.1':'a366447','9.2':'def665e','9.3':'784cc70','9.4':'647f6b1'},
            'replay_classification':replay['counts'], 'historical_hash_count':len(old),
            'sha256':{name:digest(name) for name in sorted(FILES)}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify', action='store_true')
    args=p.parse_args()
    current=build()
    if args.verify:
        if load(OUT) != current:
            raise ValueError('Stage 9 manifest mismatch')
        print(f'Stage 9 final manifest: {len(FILES)}/{len(FILES)} verified')
    else:
        with OUT.open('x', encoding='utf-8') as f:
            json.dump(current,f,indent=2,sort_keys=True,ensure_ascii=False)
            f.write('\n')
        print(f'Stage 9 final manifest: {len(FILES)} files frozen')

if __name__ == '__main__':
    main()
