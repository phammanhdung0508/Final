import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq


GRAPH_SCHEMA = 'amazon4u-graph-facts-v3'
GRAPH_NAME = 'kg-v3-graph-mi-v8'
GRAPH_TABLE_SHA256 = 'b16e7b232e55f3d22e301d7c2c8b1b8fd0d8f3f5de8f08622856f8306242b662'
_GRAPH_RELATIONS = frozenset({'attribute', 'brand', 'category', 'is_family', 'serves_family', 'series'})
_PRODUCT_ID = re.compile(r'^[A-Z0-9]{10}$')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_MAX_VALUE_CHARS = 1200


@dataclass(frozen=True)
class GraphFact:
    relation: str
    value: str


class ProductGraphFacts:
    def __init__(self, table: Path):
        table = table.resolve()
        manifest_path = table.with_name('graph-facts-manifest.json')
        if table.name != 'graph-facts.parquet' or not table.is_file() or not manifest_path.is_file():
            raise ValueError('A graph-facts table and adjacent manifest are required.')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if (type(manifest) is not dict or manifest.get('schema_version') != GRAPH_SCHEMA
                or manifest.get('table') != table.name or manifest.get('test_split_included') is not False
                or manifest.get('training_products') != 24556
                or type(manifest.get('table_sha256')) is not str
                or manifest.get('table_sha256') != GRAPH_TABLE_SHA256
                or not _SHA256.fullmatch(manifest['table_sha256'])):
            raise ValueError('The product graph manifest is not an approved training-only v3 artifact.')
        with table.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        if digest != manifest['table_sha256']:
            raise ValueError('The product graph checksum does not match its manifest.')
        parquet = pq.ParquetFile(table)
        if parquet.schema_arrow.names != ['subject', 'relation', 'value']:
            raise ValueError('The product graph table has an unexpected schema.')
        facts: dict[str, list[GraphFact]] = defaultdict(list)
        for batch in parquet.iter_batches(columns=['subject', 'relation', 'value'], batch_size=4096):
            for subject, relation, value in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(),
                                                batch.column(2).to_pylist()):
                if (type(subject) is not str or not _PRODUCT_ID.fullmatch(subject)
                        or type(relation) is not str or type(value) is not str or not value
                        or len(value) > _MAX_VALUE_CHARS):
                    raise ValueError('The product graph contains an invalid fact.')
                if relation in _GRAPH_RELATIONS:
                    facts[subject].append(GraphFact(relation, value))
        self._facts = {product_id: tuple(sorted(rows, key=lambda item: (item.relation, item.value)))
                       for product_id, rows in facts.items()}
        self.source = {
            'name': GRAPH_NAME,
            'schema': GRAPH_SCHEMA,
            'table_sha256': digest,
            'training_products': manifest.get('training_products'),
        }

    def for_product(self, product_id: str) -> tuple[GraphFact, ...]:
        return self._facts.get(product_id, ())
