import re
import unicodedata
from typing import NamedTuple


_ROLE = re.compile(r'\b(system|developer|assistant|user|tool|function|human|model)\s*:', re.IGNORECASE)
_DELIMITERS = str.maketrans('<>&[]`\\', '‹›⅋⟦⟧ˋ∖')
_IGNORABLE = re.compile(r'[\u034f\u115f\u1160\u17b4\u17b5\u3164\ufe00-\ufe0f\uffa0\U000e0100-\U000e01ef]')


class ArchiveText(NamedTuple):
    text: str
    fenced: str


def fence(text: str, limit: int) -> ArchiveText:
    text = unicodedata.normalize('NFKC', text[:limit * 2])
    text = ''.join(' ' if char.isspace() else char for char in text
                   if char.isspace() or not unicodedata.category(char).startswith('C'))
    text = ' '.join(_IGNORABLE.sub('', text).split()).translate(_DELIMITERS)
    text = _ROLE.sub(r'\1∶', text)[:limit].rstrip()
    return ArchiveText(text, f'<archive_data>{text}</archive_data>')
