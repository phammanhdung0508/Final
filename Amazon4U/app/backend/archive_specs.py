"""Build and read a local index of non-price specifications from archived listings."""
import argparse
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path


FIELDS = {
    'Brand': ('Brand',),
    'Model': ('Model Name', 'Item model number'),
    'Model number': ('Model Number', 'Item model number'),
    'Color': ('Color', 'Color Name'),
    'Material': ('Material', 'Material Type', 'Body Material'),
    'Dimensions': ('Product Dimensions', 'Item Dimensions LxWxH', 'Item Dimensions'),
    'Weight': ('Item Weight',),
    'Country of origin': ('Country Origin', 'Country of Origin'),
    'Number of keys': ('Number of Keys',),
    'Number of strings': ('Number of Strings',),
    'Handedness': ('Hand Orientation',),
    'Instrument key': ('Instrument Key', 'Key'),
    'Connector type': ('Connector Type',),
    'Connectivity': ('Connectivity Technology',),
    'Compatible devices': ('Compatible Devices',),
    'Microphone form factor': ('Microphone Form Factor',),
    'Polar pattern': ('Polar Pattern',),
    'Headphone form factor': ('Headphones Form Factor', 'Form Factor', 'Ear Placement'),
    'Impedance': ('Impedance',),
    'Frequency response': ('Frequency Response', 'Frequency Range'),
    'Signal-to-noise ratio': ('Signal-to-Noise Ratio',),
    'Number of channels': ('Number Channels', 'Number of Channels'),
    'Power source': ('Power Source',),
    'Power output': ('Output Wattage', 'Wattage'),
    'Voltage': ('Voltage',),
    'Batteries': ('Batteries', 'Number Batteries'),
    'Included components': ('Included Components',),
}


def select_specs(details):
    if not isinstance(details, dict):
        return {}
    specs = {}
    for label, keys in FIELDS.items():
        for key in keys:
            value = details.get(key)
            if type(value) not in (str, int, float):
                continue
            text = ' '.join(str(value).split())
            if text and len(text) <= 600 and text not in {'N/A', 'Not Applicable'}:
                specs[label] = text
                break
    if specs.get('Model') == specs.get('Model number'):
        specs.pop('Model number', None)
    return specs


def build_index(archive, metadata, output):
    if output.exists():
        raise FileExistsError(output)
    uri = archive.resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        ids = {row[0] for row in db.execute('SELECT parent_asin FROM products')}

    def rows():
        with metadata.open(encoding='utf-8') as source:
            for line in source:
                listing = json.loads(line)
                asin = listing.get('parent_asin')
                if asin in ids and (specs := select_specs(listing.get('details'))):
                    yield asin, json.dumps(specs, ensure_ascii=False)

    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=f'.{output.name}.') as staged:
        with closing(sqlite3.connect(staged.name)) as db, db:
            db.execute('CREATE TABLE listing_specs(asin TEXT PRIMARY KEY, specs TEXT NOT NULL)')
            db.executemany('INSERT OR IGNORE INTO listing_specs VALUES (?,?)', rows())
            count = db.execute('SELECT count(*) FROM listing_specs').fetchone()[0]
        output.hardlink_to(staged.name)
    return count


def specs_lookup(index):
    uri = index.resolve().as_uri() + '?mode=ro'

    def lookup(asin):
        with closing(sqlite3.connect(uri, uri=True)) as db:
            row = db.execute('SELECT specs FROM listing_specs WHERE asin=?', (asin,)).fetchone()
        return json.loads(row[0]) if row else {}

    return lookup


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--metadata', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(f'{build_index(args.archive, args.metadata, args.output)} listings with specs')
