"""Publish original, already verified Student EMA weights as Release assets."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import time
import urllib.request

REPOSITORY = 'loosiu/Recoverability-KD'
SOURCE_COMMIT = 'b0ae1ae62f5ba401d6a5d2cefe42532b1a48c772'
TAG = 'original-five-seed-v1'
PUBLIC_URL = 'https://github.com/' + REPOSITORY + '/releases/tag/' + TAG
KEYS = ['AP25', 'AP50_tiny', 'AP50_tiny1', 'AP50_tiny2', 'AP50_tiny3', 'AP50_small', 'AP50']


def fetch_manifest(local_path=None):
    if local_path:
        return json.loads(Path(local_path).read_text())
    url = 'https://raw.githubusercontent.com/' + REPOSITORY + '/' + SOURCE_COMMIT + '/weights/manifest.json'
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def prepare(folder, manifest_path=None, metadata_only=False):
    manifest = fetch_manifest(manifest_path)
    rows = sorted(manifest['checkpoints'], key=lambda row: (row['arm'] != 'no_kd', row['seed']))
    assert {(r['arm'], r['seed']) for r in rows} == {(a, s) for a in ['no_kd', 'full'] for s in range(5)}
    assert len(rows) == 10 and all(r['bytes'] < 2 * 1024 ** 3 for r in rows)
    folder.mkdir(parents=True, exist_ok=True)
    metrics = list(rows[0]['metrics_percent'])
    with (folder / 'per_seed_metrics.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model', 'seed', 'selected_epoch'] + metrics)
        for row in rows:
            writer.writerow([row['arm'], row['seed'], row['epoch']] + [row['metrics_percent'][k] for k in metrics])
    with (folder / 'summary_metrics.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model', 'metric', 'n', 'mean', 'sample_std'])
        for arm in ['no_kd', 'full']:
            for key in metrics:
                values = [r['metrics_percent'][key] for r in rows if r['arm'] == arm]
                writer.writerow([arm, key, 5, statistics.mean(values), statistics.stdev(values)])
    notes = '''# Original five-seed Student checkpoints

Best validation-AP50 **Student EMA** weights for **Full (TFD + CQD, 15%)** and the **matched No-KD control**, seeds **0–4**. Every seed is included. Each model uses only the current RGB–Thermal pair at inference.

These assets reproduce the paper's **original-supervision, historical 4,900/1,225 train/validation results**. The original validation split informed checkpoint and screening-threshold selection. They are separate from retrospective-holdout models and the revised-loss runs started on December 29, 2026.

## Per-seed results

AP values are percentages. Each run uses the same validation-AP50-selected EMA checkpoint for every metric.

| Model | Seed | Epoch | AP25 all | AP50 tiny | Tiny1 | Tiny2 | Tiny3 | Small | AP50 all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
'''
    for row in rows:
        label = 'No-KD' if row['arm'] == 'no_kd' else 'Full'
        notes += f"| {label} | {row['seed']} | {row['epoch']} | " + ' | '.join(f"{row['metrics_percent'][k]:.2f}" for k in KEYS) + ' |\n'
    notes += '\n## Five-seed summary\n\nMean ± **sample standard deviation** over seeds 0–4 (ddof=1).\n\n| Model | AP25 all | AP50 tiny | Tiny1 | Tiny2 | Tiny3 | Small | AP50 all |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for arm, label in [('no_kd', 'No-KD'), ('full', 'Full')]:
        cells = []
        for key in KEYS:
            values = [r['metrics_percent'][key] for r in rows if r['arm'] == arm]
            cells.append(f'{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}')
        notes += '| ' + label + ' | ' + ' | '.join(cells) + ' |\n'
    notes += '''
## Download and use

Download any `full_seedN.pth` or `no_kd_seedN.pth` file from **Assets** below (about 325 MiB each, about 3.18 GiB for all ten). The two CSV assets contain full-precision per-seed results and the corresponding mean/sample standard deviation, including additional global and class-wise metrics.

```bash
python tools/evaluate.py --checkpoint /path/to/full_seed0.pth --output outputs/full_seed0_eval
```

Full seed0 is the default README example because it is the first seed; it is not used as a substitute for the five-seed results. No-KD is the Student from the matched joint-training control with TFD and CQD disabled. Files contain deployment weights and a portable configuration; Teacher, optimizer and RNG states are excluded. The existing weights were exported without changing their FP32 tensor values. No retraining or checkpoint reselection was performed for this release.
'''
    (folder / 'RELEASE_NOTES.md').write_text(notes)
    if metadata_only:
        return rows
    assert shutil.disk_usage(folder).free > sum(r['bytes'] for r in rows) + 512 * 1024 ** 2, 'Insufficient temporary disk space'

    def download(row):
        target = folder / (row['arm'] + '_seed' + str(row['seed']) + '.pth')
        if target.exists() and target.stat().st_size == row['bytes'] and digest(target) == row['sha256']:
            return
        url = 'https://media.githubusercontent.com/media/' + REPOSITORY + '/' + SOURCE_COMMIT + '/' + row['file']
        partial = target.with_suffix('.partial')
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=180) as response, partial.open('wb') as stream:
                    shutil.copyfileobj(response, stream, 8 * 1024 * 1024)
                assert partial.stat().st_size == row['bytes']
                assert digest(partial) == row['sha256']
                partial.replace(target)
                print('Prepared', target.name, target.stat().st_size, flush=True)
                return
            except Exception:
                partial.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(download, rows))
    return rows


def publish(folder):
    assert os.environ.get('GITHUB_REPOSITORY') == REPOSITORY
    assert os.environ.get('GH_TOKEN'), 'Missing workflow authentication'
    rows = fetch_manifest()['checkpoints']
    csv_files = [folder / 'per_seed_metrics.csv', folder / 'summary_metrics.csv']
    expected = {f"{r['arm']}_seed{r['seed']}.pth": (r['bytes'], r['sha256']) for r in rows}
    expected.update({p.name: (p.stat().st_size, digest(p)) for p in csv_files})
    list_endpoint = 'repos/' + REPOSITORY + '/releases?per_page=100'
    def find_release():
        releases = json.loads(subprocess.check_output(['gh', 'api', list_endpoint], text=True))
        matches = [r for r in releases if r['tag_name'] == TAG]
        assert len(matches) <= 1
        return matches[0] if matches else None
    release = find_release()
    if release is None:
        subprocess.run(['gh', 'release', 'create', TAG, '--repo', REPOSITORY, '--target', SOURCE_COMMIT,
                        '--draft', '--title', 'Original five-seed checkpoints', '--notes-file', str(folder / 'RELEASE_NOTES.md')], check=True)
        release = find_release()
    assert release is not None
    # Drafts can have no published Git tag yet; look them up by release ID.
    endpoint = 'repos/' + REPOSITORY + '/releases/' + str(release['id'])
    existing = {a['name']: a for a in release['assets']}
    def matches(asset, size, value):
        return asset and asset['state'] == 'uploaded' and asset['size'] == size and (
            not asset.get('digest') or asset['digest'] == 'sha256:' + value)
    missing = [name for name, (size, value) in expected.items() if not matches(existing.get(name), size, value)]
    if missing:
        if any(name.endswith('.pth') for name in missing):
            prepare(folder)
        subprocess.run(['gh', 'release', 'upload', TAG, '--repo', REPOSITORY, '--clobber'] +
                       [str(folder / name) for name in missing], check=True)
    remote = json.loads(subprocess.check_output(['gh', 'api', endpoint], text=True))
    assert {a['name'] for a in remote['assets']} == set(expected)
    assert all(matches(a, *expected[a['name']]) for a in remote['assets'])
    subprocess.run(['gh', 'release', 'edit', TAG, '--repo', REPOSITORY, '--draft=false', '--latest',
                    '--notes-file', str(folder / 'RELEASE_NOTES.md')], check=True)
    print('Published', PUBLIC_URL, flush=True)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as stream:
            stream.write('Published [all ten original checkpoints](' + PUBLIC_URL + ') with per-seed and summary CSV assets.\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('release-assets'))
    parser.add_argument('--manifest')
    parser.add_argument('--metadata-only', action='store_true')
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if args.publish:
        publish(args.output)
    else:
        prepare(args.output, args.manifest, args.metadata_only)
