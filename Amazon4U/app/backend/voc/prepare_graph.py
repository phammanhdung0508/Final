import argparse
import os
import shutil
import tempfile
from pathlib import Path

from .graph import ProductGraphFacts


def prepare(source: Path, output_dir: Path) -> ProductGraphFacts:
    source = source.resolve()
    output_dir = output_dir.absolute()
    source_graph = ProductGraphFacts(source)
    if os.path.lexists(output_dir):
        if output_dir.is_symlink() or not output_dir.is_dir():
            raise ValueError('Refusing to replace a non-directory graph output.')
        table = output_dir / 'graph-facts.parquet'
        manifest = output_dir / 'graph-facts-manifest.json'
        if not table.is_file() or not manifest.is_file():
            raise ValueError(f'Graph output is incomplete; use a fresh output directory: {output_dir}')
        existing = ProductGraphFacts(table)
        if existing.source['table_sha256'] != source_graph.source['table_sha256']:
            raise ValueError(f'Graph output already exists with different facts; use a fresh directory: {output_dir}')
        return existing

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.voc-graph-', dir=output_dir.parent))
    try:
        shutil.copyfile(source, stage / 'graph-facts.parquet')
        shutil.copyfile(source.with_name('graph-facts-manifest.json'), stage / 'graph-facts-manifest.json')
        graph = ProductGraphFacts(stage / 'graph-facts.parquet')
        if graph.source['table_sha256'] != source_graph.source['table_sha256']:
            raise ValueError('Prepared graph checksum changed while copying.')
        if os.path.lexists(output_dir):
            raise ValueError(f'Graph output appeared during preparation; refusing to replace it: {output_dir}')
        os.rename(stage, output_dir)
        return ProductGraphFacts(output_dir / 'graph-facts.parquet')
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Prepare the approved local VOC product graph artifact')
    parser.add_argument('--source', type=Path, required=True,
                        help='Checked kg-v3-graph-mi-v8 graph-facts.parquet')
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='New app/data directory for the read-only graph artifact')
    args = parser.parse_args(argv)
    graph = prepare(args.source, args.output_dir)
    print(f'{args.output_dir}: prepared {graph.source["name"]} ({graph.source["table_sha256"]})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
