import json
from pathlib import Path

import pytest

from backend.prepare_store import DESIGN_DEMO_IDS, prepare


APP = Path(__file__).resolve().parents[1]
SOURCE = APP / 'data/catalog-musical-instruments-v2.sqlite'
RESEARCH = Path(__file__).resolve().parents[5] / 'data'
DRAFT = RESEARCH / 'reports/fretline-catalog-draft-v1/draft.json'
TRAINING = RESEARCH / 'raw/benchmark/5core/last_out/Musical_Instruments.train.csv'


@pytest.mark.skipif(not (SOURCE.is_file() and DRAFT.is_file() and TRAINING.is_file()), reason='Needs the local archive')
def test_a_corrected_catalog_list_still_builds_and_reports_the_change(tmp_path):
    reviewed = json.loads(DRAFT.read_text())
    reviewed['classes'][DESIGN_DEMO_IDS[0]] = 'part'
    reviewed['status'] = 'confirmed'
    reviewed['names'] = {DESIGN_DEMO_IDS[1]: 'IYV IP-350'}
    corrected = tmp_path / 'confirmed.json'
    corrected.write_text(json.dumps(reviewed))
    report = prepare(SOURCE, corrected, TRAINING, tmp_path / 'store.sqlite')
    assert report['catalogReviewStatus'] == 'confirmed'
    assert DESIGN_DEMO_IDS[0] not in report['demoIds'] and report['demoMatchesDesign'] is False
    assert report['namedByReview'] == 1 and report['namedByRule'] == report['completeGuitars'] - 1
