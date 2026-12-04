"""Generate the pilot notebook via the experiment skill's nb_builder.py."""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path


def parse_drive_file(value):
    import re
    from urllib.parse import urlparse, parse_qs
    value = value.strip()
    parsed = urlparse(value)
    if parsed.scheme:
        if parsed.scheme != 'https' or parsed.hostname != 'drive.google.com':
            raise ValueError('Use a Google Drive file link or file ID.')
        query = parse_qs(parsed.query)
        match = re.search(r'/file/d/([A-Za-z0-9_-]+)', parsed.path)
        file_id = match.group(1) if match else query.get('id', [''])[0]
        resource_key = query.get('resourcekey', [''])[0]
    else:
        file_id, resource_key = value, ''
    if not re.fullmatch(r'[A-Za-z0-9_-]{10,200}', file_id):
        raise ValueError('The link must identify the ZIP file, not My Drive or a folder.')
    if resource_key and not re.fullmatch(r'[A-Za-z0-9_-]{1,200}', resource_key):
        raise ValueError('Invalid Drive resource key.')
    return file_id, resource_key


def download_drive_archive(link, destination):
    """Read a private archive using the Google account explicitly authenticated in Colab."""
    import hashlib
    import zipfile
    from pathlib import Path
    from google.colab import auth
    import google.auth
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
    from googleapiclient.errors import HttpError
    file_id, resource_key = parse_drive_file(link)
    auth.authenticate_user()
    credentials, _ = google.auth.default()
    service = build('drive', 'v3', credentials=credentials, cache_discovery=False)
    def request_with_key(request):
        if resource_key:
            request.headers['X-Goog-Drive-Resource-Keys'] = f'{file_id}/{resource_key}'
        return request
    try:
        info = request_with_key(service.files().get(fileId=file_id, supportsAllDrives=True,
            fields='size,md5Checksum,mimeType')).execute()
        if info.get('mimeType') == 'application/vnd.google-apps.folder':
            raise ValueError('Provide a ZIP file link, not a folder link.')
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix('.zip.part')
        with temporary.open('wb') as stream:
            request = request_with_key(service.files().get_media(fileId=file_id, supportsAllDrives=True))
            downloader = MediaIoBaseDownload(stream, request, chunksize=16*1024*1024)
            done = False
            while not done:
                progress, done = downloader.next_chunk()
                if progress:
                    print(f'Archive download: {progress.progress():.0%}', flush=True)
        if 'size' in info and temporary.stat().st_size != int(info['size']):
            raise ValueError('Incomplete archive download.')
        if info.get('md5Checksum'):
            digest = hashlib.md5()
            with temporary.open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    digest.update(block)
            if digest.hexdigest() != info['md5Checksum']:
                raise ValueError('Archive download checksum mismatch.')
        if not zipfile.is_zipfile(temporary):
            raise ValueError('The downloaded file is not a readable ZIP archive.')
        temporary.replace(destination)
        return destination
    except HttpError as error:
        if error.resp.status in (403, 404):
            raise PermissionError('The authenticated account cannot download this Drive file. '
                'Share the ZIP with that account as Viewer, or copy it into the mounted My Drive '
                'and use ARCHIVE_PATH. Public sharing is not required.') from error
        raise


def resolve_archive(my_drive, archive_path='', archive_drive_url='', download=None):
    from pathlib import Path
    if archive_path.strip() and archive_drive_url.strip():
        raise ValueError('Set only one of ARCHIVE_PATH and ARCHIVE_DRIVE_URL.')
    if archive_path.strip():
        path = Path(archive_path.strip()).expanduser()
        if not path.is_file():
            raise FileNotFoundError('ARCHIVE_PATH is not a file visible to this runtime. '
                                    'Check the mounted Google account and copy the ZIP into its My Drive.')
        return path
    if archive_drive_url.strip():
        parse_drive_file(archive_drive_url)
        download = download or download_drive_archive
        return download(archive_drive_url, Path('/content/aufe-input/GAIC.zip'))
    matches = []
    for path in Path(my_drive).rglob('GAIC.zip'):
        if path.is_file():
            matches.append(path)
        if len(matches) == 5:
            break
    if not matches:
        raise FileNotFoundError('No GAIC.zip found in the mounted My Drive. If training with another '
            'Google account, share/copy the ZIP to that account and set ARCHIVE_PATH, or set '
            'ARCHIVE_DRIVE_URL and authenticate an account with file access. Public sharing is not required.')
    if len(matches) > 1:
        raise ValueError('Multiple GAIC.zip files found. Set ARCHIVE_PATH to one of: '
                         + ', '.join(str(p) for p in matches))
    return matches[0]


def notebook_spec(revision):
    sections = []
    def md(title, body):
        sections.append(dict(kind='markdown', title=title, body=body))
    def code(title, body):
        sections.append(dict(kind='code', title=title, body=body))
    md('Scope and limits', '''This is a **development pilot**, not a reproduction of the rejected AUFE tables.
It compares **A** (active all-token adapter, no CLIP loss) and **O** (identical model,
outside-token CLIP loss), seed 101, five epochs each. UNIC composition and EMA losses
are retained. The frozen CLIP teacher and its full source images are training-only.

No improved result, novelty, statistical significance or conference acceptance is established.
Do not use this pilot as the final paper table. The final 12-run grid remains gated by
data checks, measured compute, and a separately frozen final protocol.

Local verification used synthetic CPU fixtures. Real GAIC archive contents, CUDA training,
Google Drive I/O and CLIP downloads have **not** been executed by the notebook author.
Data validation deliberately stops on incompatible annotations instead of guessing a conversion.
Only exact training-source duplicate detection is implemented; near-duplicate and train/test
pixel duplicate audits remain required before a final experiment.

**Cost:** GPU allocation, units/hour and total time are unknown until measured. This notebook
extracts a teacher cache and runs one A epoch, then pauses before the remaining nine epochs.
Choose an available GPU with sufficient memory; A100 is preferable but not guaranteed.
Keep `MICRO_BATCH=2` and `ACCUMULATION=8` fixed across all arms: upstream `loss_tokens`
sums over micro-batch examples, so changing `MICRO_BATCH` changes its effective weight even
when `MICRO_BATCH * ACCUMULATION == 16`. Full 32k-view development evaluation runs only on
final epoch 4 (with a 128-view benchmark on calibration epoch 0). Float32 is fixed.''')
    code('Get the pinned source', f'''import os, sys, subprocess, json, time, hashlib, shutil, zipfile
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
REPO = Path('/content/AUFE-Q4-034')
CODE_REVISION = '{revision}'
def command(*args, cwd=None):
    subprocess.run([str(x) for x in args], cwd=cwd, check=True)
if not REPO.exists():
    command('git', 'clone', 'https://github.com/VoDucNhatku/AUFE-Q4-034.git', REPO)
if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'], cwd=REPO, text=True).strip():
    raise RuntimeError('Checkout contains local edits; use a fresh Colab runtime or preserve the edits first.')
command('git', 'fetch', 'origin', CODE_REVISION, cwd=REPO)
command('git', 'checkout', '--detach', CODE_REVISION, cwd=REPO)
command('git', 'submodule', 'update', '--init', '--recursive', cwd=REPO)
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip() == CODE_REVISION
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO/'UNIC',text=True).strip() == 'd7ffa6147322d28d2e7acff18bea03bca5c9131b'
command(sys.executable, '-m', 'pip', 'install', '-q', '-r', REPO/'requirements-spatial-pilot.txt')
os.chdir(REPO)
sys.path.insert(0, str(REPO))
import torch
assert torch.cuda.is_available(), 'Runtime > Change runtime type > GPU, then reconnect.'
print('Pinned source:', CODE_REVISION)
print('GPU:', torch.cuda.get_device_name(0), 'torch:', torch.__version__)
command(sys.executable, '-m', 'UNIC_Q4.tests.test_spatial_pilot', cwd=REPO)''')
    md('Private data and output', '''Mount your own Drive. Your data, cache and checkpoints stay in your Drive;
this notebook never pushes them to GitHub. Set `ARCHIVE_PATH` if automatic discovery
cannot find exactly one `GAIC.zip`. You need the dataset's usage rights.

**Training with another Google account:** share the ZIP from its owner's Drive with the
training account as Viewer. In the training account, make a copy in My Drive, rename it
`GAIC.zip`, and set its mounted path. Alternatively, set `ARCHIVE_DRIVE_URL` to the private
file link; authenticate an account that has access when prompted. The archive downloads
to temporary runtime storage; outputs still save to the mounted Drive. Public sharing is
not required. Read-only Drive shortcuts/Shared with me may not be discovered recursively.

Outputs survive a disconnected runtime at completed epoch boundaries. Resume by running the
same notebook with the same run name, source revision and settings. An interrupted epoch restarts.
Do not unpickle checkpoint files obtained from unknown sources.''')
    archive_helpers = '\n\n'.join(inspect.getsource(fn) for fn in
        (parse_drive_file, download_drive_archive, resolve_archive))
    code('Mount Drive and inspect the archive', '''from google.colab import drive
drive.mount('/content/drive')
''' + archive_helpers + '''
ARCHIVE_PATH = '' # @param {type:"string"}
ARCHIVE_DRIVE_URL = '' # @param {type:"string"}
RUN_NAME = 'pilot-v2-seed101' # @param {type:"string"}
if not RUN_NAME or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in RUN_NAME):
    raise ValueError('Use a simple run name containing letters, digits, hyphens or underscores.')
MY_DRIVE = Path('/content/drive/MyDrive')
OUTPUT = MY_DRIVE / 'AUFE-spatial-pilot' / RUN_NAME
OUTPUT.mkdir(parents=True, exist_ok=True)
ARCHIVE = resolve_archive(MY_DRIVE, ARCHIVE_PATH, ARCHIVE_DRIVE_URL)
from UNIC_Q4.spatial_data import sha256, save_json
archive_hash = sha256(ARCHIVE)
DATA = Path('/content/aufe-data')
DATA.mkdir(parents=True, exist_ok=True)
marker = DATA / '.extracted-sha256'
if marker.exists() and marker.read_text() != archive_hash:
    raise RuntimeError('Different archive already extracted; start a fresh runtime.')
with zipfile.ZipFile(ARCHIVE) as z:
    infos = z.infolist()
    required = sum(i.file_size for i in infos)
    if not marker.exists():
        if required + 4*2**30 > shutil.disk_usage(DATA).free:
            raise RuntimeError('Insufficient local disk for extraction plus cache/weights.')
        for info in infos:
            if not (DATA / info.filename).resolve().is_relative_to(DATA.resolve()):
                raise ValueError('Archive member escapes extraction directory.')
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError('Archive symlinks are not accepted.')
        damaged = z.testzip()
        if damaged:
            raise ValueError('ZIP CRC check failed: '+damaged)
        z.extractall(DATA)
        marker.write_text(archive_hash)
print('Archive entries:', len(infos), 'uncompressed GiB:', round(required/2**30,2))
save_json(OUTPUT/'archive-provenance.json', dict(sha256=archive_hash, size=ARCHIVE.stat().st_size,
                                               entries=len(infos), uncompressed_bytes=required))
save_json(OUTPUT/'runtime.json', dict(python=sys.version, torch=torch.__version__,
    gpu=torch.cuda.get_device_name(0), code_revision=CODE_REVISION))
(OUTPUT/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))''')
    code('Find released annotations and audit the development split', '''# Public links are from the official UNIC README. No private Drive file IDs are embedded.
PUBLIC_ANNOTATIONS = '1xkZFXOTV4zebm660Dgprl_yaKxWAHh0H'
def find_annotations():
    return list(DATA.rglob('instances_train.json')), list(DATA.rglob('instances_test.json'))
train_ann, test_ann = find_annotations()
if not train_ann or not test_ann:
    import gdown
    gdown.download_folder(id=PUBLIC_ANNOTATIONS, output=str(DATA/'official-annotations'), quiet=False)
    train_ann, test_ann = find_annotations()
if len(train_ann) != 1 or len(test_ann) != 1:
    raise FileNotFoundError('Need exactly one instances_train.json and instances_test.json from UNIC. '
                            'Official source: https://github.com/liuxiaoyu1104/UNIC')
MANIFEST = OUTPUT / 'manifest.json'
from UNIC_Q4.spatial_data import prepare, SpatialDataset
manifest = prepare(train_ann[0], test_ann[0], DATA, OUTPUT/'manifest-candidate.json')
if MANIFEST.exists() and sha256(MANIFEST) != sha256(OUTPUT/'manifest-candidate.json'):
    raise RuntimeError('Data/view membership changed; use a new run name and investigate.')
shutil.copyfile(OUTPUT/'manifest-candidate.json', MANIFEST)
development = SpatialDataset(manifest, 'dev')
training = SpatialDataset(manifest, 'train')
sample, full, target = training[0]
assert all(torch.isfinite(t).all() for t in (sample,full,target['boxes']))
print('Train sources:', len(training), 'development views:', len(development))
print('Example student/full tensor shapes:', tuple(sample.shape), tuple(full.shape))
print('No official test evaluation is run in this notebook.')''')
    md('Teacher cache', '''Frozen `openai/clip-vit-large-patch14`, last patch tokens with post-layer normalization.
Full-frame bicubic resize to 224x224 introduces aspect-ratio distortion; no center crop is used.
The 32D PCA/scaling fit uses at most 200 training sources after development exclusion.
Original and flipped teacher images are encoded separately. Teacher/cache hashes are verified.
This downloads a large public model and uses GPU compute. The extraction time is unmeasured.
Completed caches can be reused; interrupted extraction is recomputed.''')
    code('Resolve the immutable teacher revision and extract', '''from huggingface_hub import HfApi
TEACHER = OUTPUT / 'teacher'
PRIOR_TEACHER = MY_DRIVE / 'AUFE-spatial-pilot' / 'pilot-v1-seed101' / 'teacher'
revision_file = OUTPUT/'teacher-revision.txt'
prior_meta = json.loads((PRIOR_TEACHER/'teacher.json').read_text()) if (PRIOR_TEACHER/'teacher.json').exists() else {}
if revision_file.exists():
    TEACHER_REVISION = revision_file.read_text().strip()
elif prior_meta.get('manifest_sha256') == sha256(MANIFEST) and 'revision' in prior_meta:
    TEACHER_REVISION = prior_meta['revision']
else:
    TEACHER_REVISION = HfApi().model_info('openai/clip-vit-large-patch14').sha
revision_file.write_text(TEACHER_REVISION+'\\n')
if not (TEACHER/'teacher.json').exists() and prior_meta.get('manifest_sha256') == sha256(MANIFEST) and prior_meta.get('revision') == TEACHER_REVISION:
    TEACHER = PRIOR_TEACHER
    print('Reusing verified prior teacher cache:', TEACHER)
print('Frozen teacher revision:', TEACHER_REVISION)
cache_start = time.monotonic()
command(sys.executable, '-m', 'UNIC_Q4.precompute_spatial_teacher',
        '--manifest', MANIFEST, '--output', TEACHER, '--revision', TEACHER_REVISION, cwd=REPO)
print('Cache step seconds:', round(time.monotonic()-cache_start,1))''')
    code('Check an actual training batch on the GPU', '''from UNIC_Q4.spatial_model import build_spatial, model_args
from UNIC_Q4.spatial_targets import spatial_loss
from util.misc import collate_fn
torch.cuda.empty_cache()
dataset = SpatialDataset(manifest, 'train', 101, TEACHER)
samples, full, targets = collate_fn([dataset[0]])
targets = [{k:v.cuda() for k,v in t.items()} for t in targets]
model, criterion = build_spatial('O', model_args('cuda'))
model, criterion = model.cuda(), criterion.cuda()
model.train()
outputs = model(samples.to('cuda'), True, 'soft')
with torch.no_grad():
    full_outputs = model(full.to('cuda'), False, 'soft')
losses = criterion(outputs, targets, full_outputs, 'soft')
aux, coverage = spatial_loss(outputs['aes_map'],targets,'O',101,0)
loss = sum(v*criterion.weight_dict[k] for k,v in losses.items() if k in criterion.weight_dict)+aux
assert torch.isfinite(loss), 'Nonfinite batch loss'
loss.backward()
if coverage[0][2] > 0:
    assert model.transformer.spatial.project.weight.grad.abs().sum() > 0, 'Auxiliary head disconnected'
else:
    assert float(aux.detach()) == 0, 'Zero-support sample must have zero auxiliary loss'
    print('First sample has no matched teacher support; retained, with zero auxiliary loss.')
print('Actual-data GPU backward passed; coverage [visible, outside, sampled]:', coverage)
print('Loss:', float(loss.detach()), 'allocated GiB:', torch.cuda.max_memory_allocated()/2**30)
del model, criterion, outputs, full_outputs, samples, full, targets, loss, losses, aux, dataset
import gc
gc.collect()
torch.cuda.empty_cache()''')
    code('Run one calibration epoch of the planned A pilot', '''MICRO_BATCH = 2 # @param {type:"integer"}
ACCUMULATION = 8 # @param {type:"integer"}
assert MICRO_BATCH == 2 and ACCUMULATION == 8, 'Keep MICRO_BATCH=2, ACCUMULATION=8 fixed so upstream loss_tokens weight stays invariant.'
WEIGHTS = Path('/content/aufe-weights')
WEIGHTS.mkdir(exist_ok=True)
DETR = WEIGHTS/'detr-r50-e632da11.pth'
if not DETR.exists():
    torch.hub.download_url_to_file('https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth', str(DETR), hash_prefix='e632da11')
COMMON_INIT = OUTPUT/'common-init-seed101.pth'
def train_command(arm, calibration=False):
    args = [sys.executable, '-u', '-m', 'UNIC_Q4.train_spatial', '--manifest', MANIFEST,
        '--teacher', TEACHER, '--init', COMMON_INIT, '--detr-pretrain', DETR,
        '--output', OUTPUT/arm, '--arm', arm, '--seed', '101', '--epochs', '5',
        '--batch-size', str(MICRO_BATCH), '--grad-accum', str(ACCUMULATION)]
    if calibration:
        args += ['--stop-after-epoch', '1', '--benchmark-dev-views', '128']
    return args
start_calibration = time.monotonic()
timing_path = OUTPUT/'calibration-timing.json'
was_calibrated = (OUTPUT/'A'/'epoch-00.json').exists()
command(*train_command('A', calibration=True), cwd=REPO)
calibration = json.loads((OUTPUT/'A'/'epoch-00.json').read_text())
if not was_calibrated:
    elapsed = time.monotonic()-start_calibration
    save_json(timing_path, dict(seconds=elapsed, scope='first A calibration including subprocess initialization'))
elif timing_path.exists():
    elapsed = json.loads(timing_path.read_text())['seconds']
elif calibration.get('observed_epoch_seconds') is not None:
    elapsed = calibration['observed_epoch_seconds']
else:
    raise RuntimeError('Calibration timing was interrupted and cannot be reconstructed. '
                       'Measure a complete epoch under a fresh run name before estimating cost.')
train_sec = calibration['train']['seconds']
bench = calibration.get('dev_benchmark') or {}
sec_per_view = bench.get('seconds_per_view', max(0.0, elapsed - train_sec) / max(1, len(development)))
print('A epoch training seconds:', round(train_sec, 1))
print('A calibration wall seconds (includes init + 128-view dev benchmark):', round(elapsed, 1))
if bench:
    print('Measured dev eval sec/view (128 views):', round(sec_per_view, 4),
          '-> est. full 32k-view eval minutes:', round(len(development) * sec_per_view / 60, 1))
print('Peak GPU GiB:', calibration['train']['peak_gpu_gib'])
def completed_epochs(arm):
    epochs = sorted(int(p.stem.split('-')[-1]) for p in (OUTPUT/arm).glob('epoch-*.json'))
    if epochs != list(range(len(epochs))):
        raise RuntimeError('Nonconsecutive epoch evidence; inspect the run before continuing.')
    return len(epochs)
remaining_epochs = sum(max(0,5-completed_epochs(arm)) for arm in ('A','O'))
remaining_evals = sum(0 if (OUTPUT/arm/'epoch-04.json').exists() else 1 for arm in ('A','O'))
remaining_hours_estimate = (remaining_epochs * train_sec + remaining_evals * len(development) * sec_per_view) / 3600 * 1.25
print('Rough remaining estimate with 25% reserve (NOT a guarantee):',
      remaining_epochs, 'train epochs +', remaining_evals, 'final evals ->', round(remaining_hours_estimate, 2), 'hours')''')
    md('Continue the paired pilot after reading the measurement', '''Set `RUN_REMAINING=True` below to resume A through epoch 5, then train O for 5 epochs.
Both arms start from the same saved initialization and use matched data/augmentation RNG.
The sample-count-matched CLIP loss uses its own RNG. All completed epochs save checkpoints,
raw per-view development predictions and source-averaged metrics to Drive.

Read Colab's actual compute-unit burn rate from its resource panel and optionally enter it below.
The estimate uses A's observed wall time; O, checkpoint I/O and future runtime conditions may differ.
Do not change precision, batch size or accumulation between arms; use a new run name for a changed protocol.''')
    code('Complete A/O (explicit notebook switch)', '''RUN_REMAINING = False # @param {type:"boolean"}
OBSERVED_UNITS_PER_HOUR = 0.0 # @param {type:"number"}
AVAILABLE_UNITS = 400.0 # @param {type:"number"}
if OBSERVED_UNITS_PER_HOUR > 0:
    estimated_units = remaining_hours_estimate * OBSERVED_UNITS_PER_HOUR
    print('Estimated remaining units including reserve:', round(estimated_units,1))
    if estimated_units > AVAILABLE_UNITS:
        raise RuntimeError('Estimated pilot exceeds available units; do not launch remaining epochs.')
else:
    print('Unit cost unknown: read the current burn rate in the Colab resource panel.')
if RUN_REMAINING:
    for arm in ('A','O'):
        command(*train_command(arm), cwd=REPO)
else:
    print('Paused after calibration. Set RUN_REMAINING=True to continue the paired pilot.')''')
    code('Read only observed final pilot values', '''results = {}
for arm in ('A','O'):
    path = OUTPUT/arm/'epoch-04.json'
    if path.exists():
        results[arm] = json.loads(path.read_text())['dev']
    else:
        print(arm, 'incomplete: no epoch-4 result')
if set(results) == {'A','O'}:
    for arm, result in results.items():
        print(arm, json.dumps(result,indent=2))
    delta = 100*(results['O']['acc1_5@0.85']-results['A']['acc1_5@0.85'])
    print('Observed development O-A delta (percentage points):', round(delta,3))
    print('One seed, five epochs: exploratory direction only; no final superiority or significance claim.')
print('Private outputs:', OUTPUT)''')
    return dict(paper_id='aufe-spatial-pilot',title='AUFE Spatial Distillation — A/O Development Pilot',
        mode='reproduce',repo_url=None,dependencies=[],dataset_files=[],weight_files=[],
        needs_hf_token=False,sections=sections,
        manual_steps=['Runtime > Change runtime type > GPU. A100 recommended if available.',
            'Connect your Drive containing GAIC.zip; retain dataset usage rights.',
            'Run sequentially. Read calibration output before enabling RUN_REMAINING.',
            'Never publish your executed notebook outputs, dataset, credentials or private paths.'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--builder', type=Path, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('notebooks'))
    args = parser.parse_args()
    spec = notebook_spec(args.revision)
    loader = importlib.util.spec_from_file_location('experiment_nb_builder', args.builder)
    builder = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(builder)
    notebook = builder.build(spec)
    # Override the builder's generic reproduction claim: this is an unvalidated proposal.
    notebook['cells'][0] = builder.md('# '+spec['title']+'\n\nDevelopment implementation; '
        'no new GPU result has been produced by the author. Generated with the experiment notebook builder.')
    for i, cell in enumerate(notebook['cells']):
        cell['id'] = hashlib.sha256(f"{i}:{''.join(cell['source'])}".encode()).hexdigest()[:16]
    notebook['metadata'].update(accelerator='GPU', colab=dict(name='AUFE spatial pilot',provenance=[]))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    target = args.output_dir/'aufe-spatial-pilot-reproduce.ipynb'
    target.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    target.with_suffix('.spec.json').write_text(json.dumps(spec,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(target)


if __name__ == '__main__':
    main()
