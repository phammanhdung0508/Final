"""Write data/demo-shopper-v1.json for the demo login from the offline KG + GNN check.

Input is demo-shopper.json from Amazon4U/data/reports/fretline-demo-shopper-v1/score_demo.py,
which reads the training split only. Titles come from the local archive catalog. Refuses to
overwrite the output.

Usage, from app/:
  backend/.venv/bin/python -m backend.export_demo_shopper \
    --report ../data/reports/fretline-demo-shopper-v1/demo-shopper.json \
    --archive data/catalog-musical-instruments-v2.sqlite --output data/demo-shopper-v1.json
"""
import argparse
import datetime
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ('report', 'archive', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    with closing(sqlite3.connect(args.archive.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        def title(asin):
            row = db.execute('SELECT title FROM products WHERE parent_asin=?', (asin,)).fetchone()
            return row[0] if row else 'Unknown listing'
        history = [{'parent_asin': item['parent_asin'], 'title': title(item['parent_asin']), 'rating': item['rating'],
                    'date': datetime.datetime.fromtimestamp(item['timestamp_ms'] / 1000, datetime.UTC).date().isoformat()}
                   for item in report['history']]
    output = {'version': 1, 'label': 'Demo shopper',
              'source': 'Amazon4U Musical_Instruments training split only (5core last_out train.csv)',
              'rule': report['rule'], 'model': report['model'], 'history': history,
              'recommended': [item['parent_asin'] for item in report['kgGnnTop']]}
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(output, handle, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
