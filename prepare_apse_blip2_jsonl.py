"""Convert APSE-IPIK BLIP-2 caches to TG-HGB image-level JSONL.

Run from the TG-HGB repository root. No ground-truth caption text is used.
Existing historical JSONL files are read-only. New outputs are never overwritten.
"""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

FIELDS = ('Global', 'Background', 'Entity')
PROMPTS = (
    'What does this image describe from a global perspective?',
    'What information is depicted in the background of this image?',
    'What entities are present in this image?',
)


def load_archive(path):
    records = {}
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = PurePosixPath(member.name).name
            if not name.endswith('_captions.json'):
                raise ValueError(f'Unexpected file in cache: {member.name}')
            key = name[:-len('_captions.json')]
            if key in records:
                raise ValueError(f'Duplicate cache ID: {key}')
            obj = json.load(archive.extractfile(member))
            if not all(isinstance(obj.get(k.lower()), str) for k in FIELDS):
                raise ValueError(f'Invalid description: {member.name}')
            # Preserve text verbatim, including an empty background if present.
            records[key] = {k: obj[k.lower()] for k in FIELDS}
    return records


def dataset_index(dataset, root):
    """Return image_name -> (split, cache ID, image path). Read only IDs/splits."""
    index = {}
    def add(name, split, key, path):
        value = (split, key, path)
        if name in index and index[name] != value:
            raise ValueError(f'Conflicting image mapping: {name}')
        index[name] = value
    if dataset == 'f30k':
        with (root / 'annotations.csv').open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                name = (row.get('filename') or row.get('image_name') or '').strip()
                split = row['split'].strip()
                if not name or split not in ('train', 'val', 'test'):
                    raise ValueError(f'Unexpected image name or split: {name!r}, {split!r}')
                add(name, split, Path(name).stem, root / 'images' / name)
    else:
        import numpy as np
        capdir = root / 'annotations'
        def read_coco(part):
            obj = json.loads((capdir / f'captions_{part}.json').read_text(encoding='utf-8'))
            return ({int(x['id']): int(x['image_id']) for x in obj['annotations']},
                    {int(x['id']): x['file_name'] for x in obj['images']})
        tables = {p: read_coco(p) for p in ('train2014', 'val2014')}
        # Same train+restval / val / test caption-ID splits as src/data.py.
        for split, part, ids_file in (
            ('train', 'train2014', 'coco_train_ids.npy'),
            ('train', 'val2014', 'coco_restval_ids.npy'),
            ('val', 'val2014', 'coco_val_ids_5cap.npy'),
            ('test', 'val2014', 'coco_test_ids_5cap.npy'),
        ):
            anns, imgs = tables[part]
            for ann_id in np.load(capdir / ids_file, allow_pickle=False).reshape(-1):
                img_id = anns[int(ann_id)]
                name = imgs[img_id]
                add(name, split, str(img_id), root / 'images' / part / name)
    keys = [v[1] for v in index.values()]
    if len(set(keys)) != len(keys):
        raise ValueError('Ambiguous cache IDs in annotation index')
    return index


def read_jsonl(path):
    if path is None:
        return {}
    result = {}
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            name = item['image_name']
            if name in result:
                raise ValueError(f'Duplicate image_name in {path}: {name}')
            if not all(isinstance(item.get(k), str) for k in FIELDS):
                raise ValueError(f'Missing/non-string description in {path}: {name}')
            result[name] = item
    return result


def compare(records, historical):
    common = records.keys() & historical.keys()
    field_matches = {k: sum(records[n][k] == historical[n][k] for n in common) for k in FIELDS}
    differing = sorted(n for n in common if any(records[n][k] != historical[n][k] for k in FIELDS))
    return {'compared_images': len(common), 'exact_triplet_matches': len(common)-len(differing),
            'exact_field_matches': field_matches, 'missing_in_historical': len(records.keys()-historical.keys()),
            'first_differing_names': differing[:20]}


def generate_missing(dataset, names, index):
    # Explicit opt-in; fresh descriptions are NOT guaranteed to match historical ones.
    import torch
    from PIL import Image
    from transformers import Blip2Processor, Blip2ForConditionalGeneration
    model_name = 'Salesforce/blip2-flan-t5-xl'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    processor = Blip2Processor.from_pretrained(model_name)
    model = Blip2ForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    prompts = list(PROMPTS)
    if dataset == 'f30k':
        prompts = [PROMPTS[0] + 'Answer is limited to 30 words',
                   PROMPTS[1] + 'Answer is limited to 30 words',
                   PROMPTS[2] + ' Answer is limited to 30 words']
    result = {}
    with torch.inference_mode():
        for i, name in enumerate(sorted(names), 1):
            with Image.open(index[name][2]) as im:
                image = im.convert('RGB')
            item = {}
            for field, prompt in zip(FIELDS, prompts):
                inputs = processor(image, prompt, return_tensors='pt').to(device, dtype)
                generated = model.generate(**inputs)
                item[field] = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
            result[name] = item
            if i % 100 == 0:
                print(f'Generated {i}/{len(names)} missing descriptions', flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['f30k', 'coco'], required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True, help='Dataset folder, e.g. datasets/f30k')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--historical-jsonl', type=Path, help='Read-only exact text comparison against historical data')
    p.add_argument('--eval-jsonl', type=Path, help='Existing image-only eval descriptions; verify their provenance first')
    p.add_argument('--generate-missing', action='store_true', help='Explicitly generate missing val/test descriptions using APSE prompts')
    p.add_argument('--train-only', action='store_true', help='Write only training cache; NOT usable for full TG-HGB evaluation')
    a = p.parse_args()
    if a.train_only and (a.eval_jsonl or a.generate_missing):
        p.error('--train-only cannot be combined with eval inputs')
    report_path = a.output.with_suffix('.audit.json')
    if a.output.exists() or report_path.exists():
        p.error('Output or audit file already exists; choose a fresh path')
    cache = load_archive(a.archive)
    index = dataset_index(a.dataset, a.data_root)
    train = {n for n, (s, _, _) in index.items() if s == 'train'}
    eval_names = set(index) - train
    records = {n: cache[key] for n, (s, key, _) in index.items() if key in cache}
    missing_train = train - records.keys()
    unexpected_eval = eval_names & records.keys()
    unused_cache = set(cache) - {v[1] for v in index.values()}
    print('Split sizes:', dict(collections.Counter(v[0] for v in index.values())))
    print('Archive entries:', len(cache), 'missing train:', len(missing_train),
          'eval overlap:', len(unexpected_eval), 'unmapped cache:', len(unused_cache))
    if missing_train or unexpected_eval or unused_cache:
        raise ValueError('Archive does not exactly match the training split; verify dataset/ID mapping before using it')
    historical = read_jsonl(a.historical_jsonl)
    historical_train = compare(records, historical) if a.historical_jsonl else None
    if historical_train:
        print('Historical training comparison:', json.dumps(historical_train, ensure_ascii=False))
    sources = {n: 'uploaded_apse_blip2_archive' for n in records}
    if not a.train_only:
        existing = read_jsonl(a.eval_jsonl)
        for n in sorted(eval_names & existing.keys()):
            if existing[n].get('reference_caption'):
                raise ValueError(f'Nonempty reference_caption in evaluation file: {n}')
            records[n] = {k: existing[n][k] for k in FIELDS}
            sources[n] = 'user_supplied_eval_jsonl_unverified_provenance'
        missing = eval_names - records.keys()
        if missing and a.generate_missing:
            records.update(generate_missing(a.dataset, missing, index))
            sources.update({n: 'new_apse_protocol_blip2_generation' for n in missing})
        elif missing:
            raise SystemExit(f'Missing {len(missing)} val/test descriptions. No output written. Supply verified --eval-jsonl, explicitly use --generate-missing, or use --train-only.')
    if not a.train_only and set(records) != set(index):
        raise RuntimeError('Incomplete coverage')
    report = {'dataset': a.dataset, 'split_counts': dict(collections.Counter(v[0] for v in index.values())),
              'output_counts': dict(collections.Counter(index[n][0] for n in records)),
              'source_counts': dict(collections.Counter(sources.values())),
              'empty_fields': {k: sum(not x[k] for x in records.values()) for k in FIELDS},
              'historical_train_comparison': historical_train,
              'historical_all_output_comparison': compare(records, historical) if a.historical_jsonl else None,
              'warning': 'Matching text does not independently establish generator provenance. Freshly generated text is not a historical reproduction.'}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8', newline='\n') as f:
        for n in sorted(records):
            f.write(json.dumps({'image_name': n, **records[n]}, ensure_ascii=False) + '\n')
    report['output_sha256'] = hashlib.sha256(a.output.read_bytes()).hexdigest()
    with report_path.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
