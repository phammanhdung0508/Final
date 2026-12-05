"""Vast.ai fallback GPU for any Amazon4U Kaggle training run, for when Kaggle's quota is spent.

A Kaggle bundle's `kernel.py` holds every source file, so the same approved bundle runs
unchanged on one rented RTX A4000. `--adapter` names the training family that built the bundle
(`kg_gnn_v3_hillclimb`, `kg_gnn_v3`, `training`, ...): its own approval check gates the launch,
and its own `collect` checks and files the outputs, into `<its runs folder>-vast/`. The input
datasets are found locally by the manifest digests the kernel pins.

Kaggle GPU-second ledgers are untouched. Vast.ai spending has one dollar ledger for every
family, `data/reports/vast-ledger/` of the checkout holding the bundle, and a launch is refused past `--budget-usd`.

Renting costs money, so `launch` without `--yes` only prints the offer it would rent. Every
rented instance is destroyed when the run ends, fails or passes `--max-hours`.

Results are not comparable with Kaggle T4 runs at the 0.001 level: a comparison on Vast.ai
needs its own baselines on the same GPU type.

Usage:
  python -m multiautoresearch.adapters.amazon4u_vast offers
  python -m multiautoresearch.adapters.amazon4u_vast launch --adapter kg_gnn_v3_hillclimb \\
      --bundle <dir> --approval <file> --ssh-key ~/.ssh/vastai_ed25519 --budget-usd 5 [--yes]

The API key is read by the `vastai` CLI from its own config; this module never reads it.
"""

import argparse
import hashlib
import importlib
import json
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from multiautoresearch.adapters import amazon4u_graph_check as gc
from multiautoresearch.adapters.amazon4u import Amazon4UError
from multiautoresearch.adapters.amazon4u_profile import _read_regular, _sha256, _write_once, load_bundle

GPU = 'RTX_A4000'
IMAGE = 'pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime'
PIP = ['pyarrow', 'cloudpickle', 'dill', 'tqdm']
REGIONS = ('US', 'CA', 'GB', 'DE', 'FR', 'NL', 'PL', 'SE', 'FI', 'NO', 'CZ', 'ES', 'IT', 'BE', 'AT', 'CH')
QUERY = (f'gpu_name={GPU} num_gpus=1 verified=true rentable=true reliability>0.98 cuda_vers>=12.8 '
         'inet_down>=200 disk_space>=30')
REMOTE = '/workspace/amazon4u'
BOOT_SECONDS = 900
POLL_SECONDS = 60


class VastCli:
    """The `vastai` command line, JSON in and out."""

    def __init__(self, executable='vastai', run=subprocess.run):
        self.executable, self._run = executable, run

    def __call__(self, *args):
        done = self._run([self.executable, *args, '--raw'], capture_output=True, text=True, timeout=120)
        if done.returncode != 0:
            raise Amazon4UError(f'vastai {args[0]} {args[1] if len(args) > 1 else ""} failed: '
                                f'{(done.stderr or done.stdout).strip()[:300]}')
        # Some commands (destroy) print nothing under --raw.
        return json.loads(done.stdout) if done.stdout.strip() else {}


def offers(vast, max_price):
    """Rentable A4000 offers in the allowed regions at or under `max_price` $/h, cheapest first."""
    found = vast('search', 'offers', f'{QUERY} dph_total<={max_price}', '-o', 'dph_total')
    return [o for o in found if str(o.get('geolocation', '')).rsplit(', ', 1)[-1] in REGIONS]


def family(adapter, project):
    """The adapter's approval check, output collector and Vast.ai results folder in `project`."""
    if not re.fullmatch(r'[a-z0-9_]+', adapter):
        raise Amazon4UError(f'bad adapter name {adapter!r}')
    module = importlib.import_module(f'multiautoresearch.adapters.amazon4u_{adapter}')
    reports = Path(project) / Path(module.REPORTS).relative_to(module.ROOT)
    approve = getattr(module, 'approve', None) or module.approver(reports)
    return approve, getattr(module, 'collect', gc.collect), reports.with_name(reports.name + '-vast')


def project_of(bundle_dir):
    """The checkout whose `data/` holds the bundle; bundles live under `data/reports/`."""
    for parent in Path(bundle_dir).resolve().parents:
        if parent.name == 'data' and (parent / 'processed').is_dir():
            return parent.parent
    raise Amazon4UError(f'{bundle_dir} is not inside a project data/ folder')


def datasets(bundle_dir, roots=None):
    """Local folders holding the manifests the kernel pins, one per Kaggle dataset source."""
    bundle_dir = Path(bundle_dir)
    if roots is None:
        data = project_of(bundle_dir) / 'data'
        roots = (data / 'processed', data / 'reports')
    kernel = (bundle_dir / 'kernel.py').read_text()
    if not re.search(r'^def main\(.*\binputs=', kernel, re.M):
        raise Amazon4UError('this kernel reads fixed Kaggle paths; only kernels taking `inputs` run on Vast.ai')
    pinned = set(re.findall(r'"([0-9a-f]{64})"', kernel))
    sources = json.loads((bundle_dir / 'kernel-metadata.json').read_text())['dataset_sources']
    found = {}
    for root in roots:
        for path in sorted(Path(root).rglob('*manifest.json')):
            if {'runs', 'bundles'} & set(path.parts) or not path.is_file():
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in pinned:
                found.setdefault(digest, path.parent)
    if len(found) != len(sources):
        raise Amazon4UError(f'found {len(found)} local datasets for {len(sources)} Kaggle sources {sources}')
    return sorted(found.values())


def spent_usd(ledger):
    """Dollars booked: the actual cost of finished runs, the full booking of unfinished ones."""
    total = 0.0
    for path in sorted(Path(ledger).glob('*.json')):
        entry = json.loads(path.read_text())
        total += entry.get('actual_usd', entry['booked_usd'])
    return round(total, 4)


class Remote:
    def __init__(self, host, port, key, known_hosts, shell=subprocess.run):
        self.target, self.shell = f'root@{host}', shell
        self.opts = ['-i', str(key), '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=accept-new',
                     '-o', f'UserKnownHostsFile={known_hosts}', '-o', 'ConnectTimeout=20']
        self.port = str(port)

    def run(self, command, timeout=600, check=True):
        done = self.shell(['ssh', *self.opts, '-p', self.port, self.target, command],
                          capture_output=True, text=True, timeout=timeout)
        if check and done.returncode != 0:
            raise Amazon4UError(f'remote command failed: {(done.stderr or done.stdout).strip()[:300]}')
        return done

    def put(self, local, remote):
        self._copy([str(local), f'{self.target}:{remote}'])

    def get(self, remote, local):
        self._copy([f'{self.target}:{remote}', str(local)])

    def _copy(self, paths):
        done = self.shell(['scp', '-r', *self.opts, '-P', self.port, *paths], capture_output=True, text=True,
                          timeout=1800)
        if done.returncode != 0:
            raise Amazon4UError(f'copy failed: {(done.stderr or done.stdout).strip()[:300]}')


def launch(adapter, bundle_dir, approval_path, ssh_key, *, budget_usd, max_price=0.15, max_hours=1.5,
           yes=False, ledger=None, data_roots=None, vast=None, shell=subprocess.run,
           clock=time.monotonic, sleep=time.sleep, out=print):
    approve, collect, reports = family(adapter, project_of(bundle_dir))
    ledger = Path(ledger or project_of(bundle_dir) / 'data/reports/vast-ledger')
    vast = vast or VastCli()
    manifest, manifest_sha = load_bundle(bundle_dir)
    approval_raw = _read_regular(Path(approval_path), 65536)
    approve(json.loads(approval_raw), manifest, manifest_sha)
    run = manifest['run']
    inputs = datasets(bundle_dir, data_roots)
    choices = offers(vast, max_price)
    if not choices:
        raise Amazon4UError(f'no {GPU} offer at or under ${max_price}/h in the allowed regions')
    offer = choices[0]
    booked = round(offer['dph_total'] * max_hours, 4)
    spent = spent_usd(ledger) if ledger.exists() else 0.0
    summary = {'adapter': adapter, 'run': run, 'offer_id': offer['id'], 'gpu': offer.get('gpu_name'),
               'region': offer.get('geolocation'), 'usd_per_hour': offer['dph_total'],
               'max_hours': max_hours, 'booked_usd': booked, 'spent_usd_before': spent, 'budget_usd': budget_usd}
    if spent + booked > budget_usd:
        raise Amazon4UError(f'Vast.ai budget: ${spent} spent plus ${booked} booked exceeds ${budget_usd}')
    key_ready = Path(ssh_key).is_file()
    if not yes:
        out(json.dumps({'dry_run': True, 'ssh_key_found': key_ready, **summary}))
        return None
    if not key_ready:
        raise Amazon4UError(f'SSH key {ssh_key} not found; create it and add its public key to Vast.ai')
    ledger.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    entry_path = ledger / f'{adapter}-run-{run}.json'
    entry = {**summary, 'bundle_manifest_sha256': manifest_sha, 'approval_sha256': _sha256(approval_raw),
             'image': IMAGE}
    _write_once(entry_path, entry)
    created = vast('create', 'instance', str(offer['id']), '--image', IMAGE, '--disk', '30', '--ssh', '--direct',
                   '--label', f'amazon4u-{adapter}-run-{run}')
    instance = created['new_contract']
    start = clock()
    deadline = start + max_hours * 3600
    try:
        info = _wait_running(vast, instance, clock, sleep, min(deadline, start + BOOT_SECONDS))
        remote = Remote(info['ssh_host'], info['ssh_port'], ssh_key, ledger / 'known_hosts', shell)
        _wait_ssh(remote, clock, sleep, min(deadline, start + BOOT_SECONDS))
        _upload(remote, Path(bundle_dir), inputs)
        remote.run(_start_command())
        while True:
            if clock() > deadline:
                raise Amazon4UError(f'run {run} passed {max_hours} h; instance destroyed')
            sleep(POLL_SECONDS)
            if remote.run(f'test -e {REMOTE}/exit_code', check=False).returncode == 0:
                break
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'kernel.log'
            remote.get(f'{REMOTE}/kernel.log', log)
            text = log.read_text(errors='replace')
            with open(ledger / f'{adapter}-run-{run}.kernel.log', 'x') as f:
                f.write(text)
            code = remote.run(f'cat {REMOTE}/exit_code', check=False).stdout.strip()
            if code != '0':
                raise Amazon4UError(f'run {run} exited with code {code or "unknown"}; last log lines: '
                                    + ' | '.join(text.strip().splitlines()[-5:]))
            download = Path(tmp) / 'out'
            remote.get(f'{REMOTE}/out', download)
            fields = {'run': run, 'platform': 'vast.ai', 'adapter': adapter, 'instance': instance,
                      'offer_id': offer['id'], 'bundle_manifest_sha256': manifest_sha}
            record = collect(download, reports / f'run-{run}', manifest=manifest, record_fields=fields,
                             log={'logs': text})
        return record
    finally:
        hours = (clock() - start) / 3600
        cost = {'instance': instance, 'hours': round(hours, 4), 'actual_usd': round(offer['dph_total'] * hours, 4)}
        try:
            vast('destroy', 'instance', str(instance), '--yes')
        except Exception:
            _settle(entry_path, {**cost, 'destroyed': False})
            out(f'WARNING: instance {instance} was NOT destroyed and is still billing; '
                f'run `vastai destroy instance {instance}` now')
            raise
        _settle(entry_path, {**cost, 'destroyed': True})


def _settle(path, fields):
    entry = {**json.loads(path.read_text()), **fields}
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(entry, indent=1, sort_keys=True))
    tmp.replace(path)


def _wait_ssh(remote, clock, sleep, until):
    """Vast.ai reports `running` before the machine's SSH accepts logins."""
    while True:
        try:
            if remote.run('true', timeout=60, check=False).returncode == 0:
                return
        except subprocess.TimeoutExpired:
            pass
        if clock() > until:
            raise Amazon4UError('instance SSH did not accept logins in time')
        sleep(15)


def _wait_running(vast, instance, clock, sleep, until):
    while True:
        info = vast('show', 'instance', str(instance))
        if info.get('actual_status') == 'running' and info.get('ssh_host'):
            return info
        if clock() > until:
            raise Amazon4UError(f'instance {instance} not running in time (status {info.get("actual_status")})')
        sleep(15)


def _upload(remote, bundle_dir, inputs):
    remote.run(f'mkdir -p {REMOTE}/input')
    remote.put(bundle_dir / 'kernel.py', f'{REMOTE}/kernel.py')
    for i, path in enumerate(inputs):
        remote.put(path, f'{REMOTE}/input/{i}-{path.name}')


PYTHONS = ('/opt/conda/bin/python', '/usr/local/bin/python', 'python3', 'python')


def _start_command():
    """Run the kernel with the first Python that imports torch; the image's system Python may
    refuse pip installs (PEP 668), so fall back to --break-system-packages. Writes exit_code last:
    2 no torch, 3 install failed, else the kernel's own code."""
    py = ("import sys; from pathlib import Path; sys.path.insert(0, '" + REMOTE + "'); import kernel; "
          "kernel.main(out=Path('" + REMOTE + "/out'), inputs=Path('" + REMOTE + "/input'))")
    pkgs = ' '.join(PIP)
    script = (
        f'cd {REMOTE} && mkdir -p out; PY=; '
        f'for p in {" ".join(PYTHONS)}; do '
        f'if command -v $p >/dev/null 2>&1 && $p -c "import torch" 2>/dev/null; then PY=$p; break; fi; done; '
        f'if [ -z "$PY" ]; then echo "no Python with torch"; echo 2 > exit_code; exit; fi; '
        f'echo "python: $PY"; $PY -c "import sys, torch; print(sys.version, torch.__version__, torch.cuda.is_available())"; '
        f'$PY -m pip install -q {pkgs} || $PY -m pip install -q --break-system-packages {pkgs} '
        f'|| {{ echo 3 > exit_code; exit; }}; '
        f'$PY -c {shlex.quote(py)}; echo $? > exit_code')
    return f'nohup bash -c {shlex.quote(script)} > {REMOTE}/kernel.log 2>&1 < /dev/null &'


def main(argv=None):
    parser = argparse.ArgumentParser(prog='amazon4u_vast')
    sub = parser.add_subparsers(dest='command', required=True)
    o = sub.add_parser('offers')
    o.add_argument('--max-price', type=float, default=0.15)
    lp = sub.add_parser('launch')
    for name in ('--adapter', '--bundle', '--approval', '--ssh-key'):
        lp.add_argument(name, required=True)
    lp.add_argument('--budget-usd', type=float, required=True)
    lp.add_argument('--max-price', type=float, default=0.15)
    lp.add_argument('--max-hours', type=float, default=1.5)
    lp.add_argument('--yes', action='store_true', help='rent the machine; without it, only print the offer')
    args = parser.parse_args(argv)
    if args.command == 'offers':
        for offer in offers(VastCli(), args.max_price)[:5]:
            print(json.dumps({k: offer.get(k) for k in ('id', 'gpu_name', 'gpu_ram', 'dph_total', 'reliability2',
                                                       'geolocation', 'inet_down', 'cuda_max_good')}))
        return 0
    record = launch(args.adapter, args.bundle, args.approval, Path(args.ssh_key).expanduser(), budget_usd=args.budget_usd,
                    max_price=args.max_price, max_hours=args.max_hours, yes=args.yes)
    if record is not None:
        print(json.dumps({'run': record['run'], 'result_status': record['result_status'],
                          'NDCG@10': record['best_validation_NDCG@10']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
