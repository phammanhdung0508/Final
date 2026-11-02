"""The frozen final test (protocol v2.2.0, docs/final-test-plan.md), one condition per run.

Every model in `configs/final-test-plan.json` is scored on the local CPU. A learned model
is first re-scored on validation and must reproduce its recorded validation metrics
exactly; its test report comes from the same representations. Per-user metrics of learned
models are averaged over their 3 seeds before the paired bootstraps (10,000 resamples,
seed 12345, shared across contrasts and metrics within a comparison family).

`--split validation` runs the whole pipeline on validation instead, as a dry run: the test
file is not opened. `--split test` reads the test file, pinned by its SHA-256, and filters
each user's training and validation items. The test file is never copied or uploaded.

Usage: python -m scripts.final_test --split {validation,test} --condition {all_ratings,rating_ge_4} \\
    --out <new file> [--root <checkout holding data/>]
"""

import argparse
import gc
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from scripts import graph_facts
from scripts.checkpoint_real_data import build
from scripts.checkpoint_storage import _decode, _policy
from scripts.graph_check_run import load_model, variant_graph
from scripts.graph_variants import DESIGNS, SchemaHeteroGNN
from scripts.kg_accessory import accessory_tokens
from scripts.kg_only_fast import FastKGOnly, evaluate_kg_only, evaluate_popularity
from scripts.kg_v2_validation import paired_bootstrap
from scripts.profiling_data import CONDITIONS, ProfilingData, _read_split
from scripts.rq_behaviour import behaviour, product_types, seed_mean, summarize
from scripts.training_run import BATCH_SIZE
from scripts.vectorized_evaluation import evaluate_model

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'configs/final-test-plan.json'
DATA = 'data/reports/profiling-mi-v1/dataset-flat'
MANIFEST_SHA256 = '1066146b398cad130f1f27c420f705495cb3a6f3213a4ad708b447e92163a7bc'
FACTS = 'data/processed/graph-facts-mi-v1'
FACTS_SHA256 = '5780def3dae30560a28a8c551fd5b948885edb5943785e50a101649c2bf26961'
KG_ONLY_SELECTION = 'data/reports/kg-v2-enrichment-v1/validation-C.json'
SCHEMA = 'amazon4u-final-test-v1'
METRICS = ('NDCG@5', 'NDCG@10', 'NDCG@20', 'HitRate@5', 'HitRate@10', 'HitRate@20')
GROUPS = (('3', 3, 3), ('4-5', 4, 5), ('6-9', 6, 9), ('10+', 10, 10 ** 9))
SHARES = ('same_type_main', 'same_type_second', 'past_brand')


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


def load_test(plan, root):
    path = root / plan['test_split']['file']
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != plan['test_split']['sha256']:
        raise ValueError('test split differs from its pinned SHA-256')
    return [(u, p, r) for u, p, r, _ in _read_split(path)]


def compact(report, histories, types, brands):
    """Keep what the analysis needs from one evaluator report."""
    return {'overall': report['overall_metrics'], 'audit': report['audit'],
            'per_user': {r['user_id']: {m: r['metrics'][m] for m in METRICS} for r in report['per_user_results']},
            'behaviour': behaviour(report, histories, types, brands)}


class Scorer:
    def __init__(self, plan, condition, split, root):
        self.plan, self.condition, self.split, self.root = plan, condition, split, root
        self.facts = root / FACTS
        self.data = ProfilingData(root / DATA, MANIFEST_SHA256)
        self.validation = self.data.validation_targets()
        if split == 'test':
            self.targets = load_test(plan, root)
            self.history = {}
            for u, p, _, _ in self.data.validation:
                self.history.setdefault(u, []).append(p)
        else:
            self.targets, self.history = self.validation, None
        self.train_history = {}
        for u, p, *_ in self.data.train:
            self.train_history.setdefault(u, []).append(p)
        self.types = product_types(self.data.product_categories)
        self.brands = {p: b[2:] for p, b in self.data.product_brands.items()}

    def keep(self, report):
        return compact(report, self.train_history, self.types, self.brands)

    def fixed(self, name):
        context = self.data.context(self.condition)
        record = json.loads((self.root / KG_ONLY_SELECTION).read_text())['conditions'][self.condition]
        if name == 'Popularity':
            def run(targets, history):
                return evaluate_popularity(context, targets, validation_history=history)
            expected = record['Popularity']['overall_metrics']
        else:
            mixture = self.plan['models']['KG-only']['mixture'][self.condition]
            if mixture != record['C. accessory links']['selected_mixture']:
                raise ValueError('KG-only mixture is not the one selected on validation')
            brands, attributes, roles = graph_facts.load(self.facts, FACTS_SHA256)
            fast = FastKGOnly(context, self.data.product_categories, brands, attributes, accessory_tokens(roles))

            def run(targets, history):
                return evaluate_kg_only(fast, tuple(mixture), targets, validation_history=history)
            expected = record['C. accessory links']['mixtures'][str(mixture)]['overall_metrics']
        report = run(self.validation, None)
        if report['overall_metrics'] != expected:
            raise RuntimeError(f'{name} does not reproduce its recorded validation result')
        if self.split == 'test':
            report = run(self.targets, self.history)
        return [self.keep(report)]

    def learned(self, name):
        spec = self.plan['models'][name]
        reports = []
        for run in spec[self.condition]:
            run_dir = self.root / spec['runs'] / f'run-{run}'
            reports.append(self._lightgcn(run_dir) if name == 'LightGCN' else self._gnn(run_dir, spec))
            gc.collect()
            log(f'{self.condition} {name} {run_dir.name} reproduced validation and scored {self.split}')
        return reports

    def _score(self, model, expected, run_dir):
        report = evaluate_model(model, self.validation, chunk_users=512)
        if report['overall_metrics'] != expected:
            raise RuntimeError(f'{run_dir} does not reproduce its recorded validation result')
        if self.split == 'test':
            report = evaluate_model(model, self.targets, chunk_users=512, validation_history=self.history)
        return self.keep(report)

    def _gnn(self, run_dir, spec):
        result = json.loads((run_dir / 'result.json').read_text())
        rs = result['spec']
        if (rs['graph'], rs['condition'], rs.get('design', 'frozen')) != (spec['graph'], self.condition, spec['design']):
            raise ValueError(f'{run_dir} is not a {spec["graph"]} {spec["design"]} {self.condition} run')
        saved = load_model(run_dir / 'best_model.pt', result['model']['sha256'])
        if saved['epoch'] != result['selected_epoch']:
            raise ValueError(f'{run_dir} saved model is not the selected epoch')
        graph = variant_graph(self.data, rs['graph'], self.condition, self.facts if rs['graph'] == 'kg_v2_c' else None,
                              FACTS_SHA256)
        model = SchemaHeteroGNN(graph, rs['seed'], torch.device('cpu'), DESIGNS[spec['design']])
        with torch.no_grad():
            for key, p in model.named_parameters():
                p.copy_(saved['parameters'][key])
        return self._score(model, result['selected_validation'], run_dir)

    def _lightgcn(self, run_dir):
        result = json.loads((run_dir / 'result.json').read_text())
        rs = result['spec']
        if (rs['method'], rs['condition']) != ('LightGCN', self.condition):
            raise ValueError(f'{run_dir} is not a LightGCN {self.condition} run')
        trainer, expectations, _ = build(self.data, rs['method'], self.condition, seed=rs['seed'],
                                         batch_size=BATCH_SIZE[rs['method']], fingerprint=None, version=2,
                                         learning_rate=rs['learning_rate'])
        best = _decode((run_dir / 'final.a4ucp').read_bytes(), _policy(expectations['io_policy']))['best_model']
        if best['epoch'] != result['selected_epoch']:
            raise ValueError(f'{run_dir} checkpoint is not the selected epoch')
        with torch.no_grad():
            for key, p in trainer.model.named_parameters():
                p.copy_(best['state_dict'][key])
        return self._score(trainer.model, result['selected_validation']['overall_metrics'], run_dir)


def seed_summary(reports):
    out = {'per_seed': [r['overall'] for r in reports]}
    if len(reports) > 1:
        keys = reports[0]['overall'].keys()
        out['mean'] = {k: statistics.mean(r['overall'][k] for r in reports) for k in keys}
        out['sample_sd'] = {k: statistics.stdev(r['overall'][k] for r in reports) for k in keys}
    return out


def per_user_mean(reports, metric):
    users = reports[0]['per_user'].keys()
    if any(r['per_user'].keys() != users for r in reports):
        raise ValueError('seeds must rank the same eligible users')
    return {u: sum(r['per_user'][u][metric] for r in reports) / len(reports) for u in users}


def shares(rows, key, members=None):
    return {u: r[key] for u, r in rows.items() if r[key] is not None and (members is None or u in members)}


def contrast(a, b, resamples):
    common = a.keys() & b.keys()
    return paired_bootstrap({u: a[u] for u in common}, {u: b[u] for u in common}, resamples=resamples)


def analyse(plan, models, purchases, resamples):
    names = list(models)
    audits = {json.dumps(r['audit'], sort_keys=True) for reps in models.values() for r in reps}
    if len(audits) != 1:
        raise ValueError('models do not share one eligible population')
    metric = {m: {n: per_user_mean(models[n], m) for n in names} for m in ('NDCG@10', 'HitRate@10')}
    if any(v.keys() != metric['NDCG@10'][names[0]].keys() for v in metric['NDCG@10'].values()):
        raise ValueError('models do not rank the same eligible users')
    rows = {n: seed_mean([r['behaviour'] for r in reps]) if len(reps) > 1 else reps[0]['behaviour']
            for n, reps in models.items()}
    out = {'population': json.loads(audits.pop()),
           'models': {n: seed_summary(models[n]) for n in names},
           'contrasts': {}, 'RQ1': {}, 'RQ2': {}, 'RQ3': {}}
    for family, pairs in plan['contrasts'].items():
        out['contrasts'][family] = {f'{a} - {b}': {m: paired_bootstrap(metric[m][a], metric[m][b], resamples=resamples)
                                                   for m in metric} for a, b in pairs}
    rq_pairs = plan['rq_contrasts']
    ndcg = metric['NDCG@10']
    for label, lo, hi in GROUPS:
        members = {u for u in ndcg[names[0]] if lo <= purchases.get(u, 0) <= hi}
        sub = {n: {u: v for u, v in ndcg[n].items() if u in members} for n in names}
        out['RQ2'][label] = {'users': len(members), 'NDCG@10': {n: sum(v.values()) / len(v) for n, v in sub.items()},
                             'contrasts': {f'{a} - {b}': paired_bootstrap(sub[a], sub[b], resamples=resamples)
                                           for a, b in rq_pairs}}
    summaries = {n: summarize(r) for n, r in rows.items()}
    out['RQ1'] = {'means': {n: s['RQ1'] for n, s in summaries.items()},
                  'contrasts_main_level': {f'{a} - {b}': contrast(shares(rows[a], 'same_type_main'),
                                                                  shares(rows[b], 'same_type_main'), resamples)
                                           for a, b in rq_pairs}}
    loyal = {u for u, r in rows[names[0]].items() if r['loyalty'] >= 2}
    out['RQ3'] = {'means': {n: s['RQ3'] for n, s in summaries.items()},
                  'contrasts_loyal_2plus_past_brand': {
                      f'{a} - {b}': contrast(shares(rows[a], 'past_brand', loyal), shares(rows[b], 'past_brand', loyal),
                                             resamples) for a, b in rq_pairs}}
    return out


def run(split, condition, *, root=ROOT, resamples=None):
    plan = json.loads(PLAN.read_text())
    resamples = resamples or plan['bootstrap']['replicates']
    if plan['bootstrap']['seed'] != 12345:
        raise ValueError('bootstrap seed differs from the frozen plan')
    scorer = Scorer(plan, condition, split, Path(root))
    models = {}
    for name, spec in plan['models'].items():
        models[name] = scorer.fixed(name) if spec['kind'] == 'deterministic' else scorer.learned(name)
        log(f'{condition} {name} done')
    purchases = {u: len(v) for u, v in scorer.train_history.items()}
    return {'schema_version': SCHEMA, 'protocol_version': plan['protocol_version'], 'plan': 'configs/final-test-plan.json',
            'plan_sha256': hashlib.sha256(PLAN.read_bytes()).hexdigest(), 'category': plan['category'],
            'split': split, 'condition': condition, 'dataset_manifest_sha256': MANIFEST_SHA256,
            'test_split_sha256': plan['test_split']['sha256'] if split == 'test' else None,
            'bootstrap': {'replicates': resamples, 'seed': 12345, 'generator': 'torch.Generator, randint, percentile'},
            **analyse(plan, models, purchases, resamples)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=('validation', 'test'), required=True)
    ap.add_argument('--condition', choices=CONDITIONS, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--root', default=str(ROOT), help='project checkout holding data/ (a worktree has none)')
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; overwrite refused')
    result = run(args.split, args.condition, root=args.root)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    log(f'{args.split} {args.condition} written to {out}')


if __name__ == '__main__':
    main()
