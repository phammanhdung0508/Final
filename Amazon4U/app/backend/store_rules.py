import html
import re
from dataclasses import asdict, dataclass
from decimal import Decimal


AMP = ('B0BK6Q2HDN', 'Boss Katana Mini', 9999)
CABLE = ('B00F584WNI', 'ChromaCast 10 ft cable', 1099)


@dataclass(frozen=True)
class Filters:
    budget: int | None = None
    hand: str = 'right'
    brand: str = ''
    amp: bool = False
    cable: bool = False
    sound: str = ''
    goal: str = ''


@dataclass(frozen=True)
class RankRow:
    parent_asin: str
    popularity_count: int
    eligible: bool
    setup_total: int
    hand: str
    brand: str
    amp: bool
    cable: bool


RANK_COLUMNS = tuple(RankRow.__dataclass_fields__)
FILLER = frozenset('a an about and for my they he she to it the is are play want i guitar year old total'.split())
GENERIC = re.compile(r'\b(?:electric guitars?|guitar|solid[- ]body|full[- ]size|beginner|starter|\d+[- ]?inch(?:es)?|'
                     r'\d+\s*(?:"|”)|6[- ]strings?|right[- ]hand(?:ed)?|by fender)\b', re.I)
QUOTE_MIN_LENGTH, QUOTE_MAX_LENGTH = 30, 200
GENRES = frozenset('rock metal blues jazz punk country funk pop'.split())
MUSIC_CONTEXT = re.compile(r'\b(?:play\w*|music|songs?|sound\w*|tones?|band|riffs?|chords?|metal|blues|jazz|punk|classic rock|heavy)\b', re.I)


def short_name(title, brand):
    head = re.split(r'\s[|–-]\s|[,(|]', title, maxsplit=1)[0]
    words = ' '.join(GENERIC.sub(' ', head).split()).strip(' -')
    if not words.casefold().startswith(brand.casefold()):
        words = f'{brand} {words}'.strip()
    return ' '.join(words.split()[:5])


def setup_total(price, amp, cable):
    return None if price is None else price + (0 if amp else AMP[2]) + (0 if cable else CABLE[2])


def pickup_class(value):
    value = str(value or '').casefold().strip()
    if value in ('h-s', 'h-s-s', 'h-s-h', 'hs', 'hss', 'hsh') or re.search(r'\bhss\b|\bp[ -]?90\b', value):
        return 'mixed'
    if value in ('s', 's-s', 's-s-s') or re.search(r'\b(?:3 single[ -]coil|split single)\b', value):
        return 'single-coil'
    if value in ('h', 'h-h') or re.search(r'\bhumbuck\w*\b', value):
        return 'humbucker'
    return 'not listed'


def sound_line(pickup, sound):
    guide = {'single-coil': 'often bright', 'humbucker': 'often warm', 'mixed': 'a mix of tones'}.get(pickup)
    if guide is None:
        return 'Not listed'
    tone = 'bright' if pickup == 'single-coil' else 'warm' if pickup == 'humbucker' else ''
    prefix = '' if not sound else f'✓ {sound.title()} · ' if tone == sound else f'Partly {sound} · ' if pickup == 'mixed' else 'Different pickup guide · '
    return f'{prefix}{pickup} (listing) · {guide} (Fretline guide)'


def failed_filters(row, filters):
    return tuple(name for name, failed in (
        ('hand', filters.hand != 'any' and row.hand not in (filters.hand, 'both')),
        ('brand', bool(filters.brand) and filters.brand.casefold() != row.brand.casefold()),
        ('amp', filters.amp and not row.amp), ('cable', filters.cable and not row.cable),
    ) if failed)


def popularity_key(row):
    return (-row.popularity_count, row.parent_asin)


def retrieve(rows):
    return [row for row in rows if row.eligible and row.hand]


def filter_candidates(candidates, filters):
    checked = [(row, failed_filters(row, filters)) for row in candidates]
    return [row for row, failed in checked if not failed], [(row, failed[0]) for row, failed in checked if len(failed) == 1]


def rank(rows):
    return sorted(rows, key=popularity_key)


def rerank(ranked, budget):
    within = [row for row in ranked if budget is None or row.setup_total <= budget]
    over = sorted((row for row in ranked if budget is not None and row.setup_total > budget), key=lambda row: row.setup_total)
    return within, over


def shortlist(rows, filters):
    matches, near = filter_candidates(retrieve(rows), filters)
    within, over = rerank(rank(matches), filters.budget)
    near = sorted(near, key=lambda pair: popularity_key(pair[0]))
    count_by_filter = [(key, sum(failed == key for _, failed in near)) for key in ('hand', 'brand', 'amp', 'cable')]
    return {'ids': [row.parent_asin for row in (within + over)[:4]], 'matched': len(matches),
            'within': len(within), 'eligibleIds': [row.parent_asin for row in within + over],
            'close': [(row.parent_asin, failed) for row, failed in near[:3]] if len(matches) == 1 else [],
            'fixes': [(key, count) for key, count in count_by_filter if count][:3] if not matches else []}


def normalized(text):
    return ' '.join(re.findall(r'[^\W_]+', text.casefold()))


def model_aliases(title, brand):
    name = normalize_model(re.split(r'[,|(/]', title, maxsplit=1)[0])
    maker = normalize_model(brand)
    if not maker or not (name == maker or name.startswith(maker + ' ')):
        return (maker,) if maker else ()
    name = name[len(maker):].strip()
    name = re.sub(r'^by fender\s+|^\d+ strings?\s+', '', name)
    model = re.split(r'\b(?:electric guitar|solid body|beginner electric|hss pickup)\b', name, maxsplit=1)[0].strip()
    words = model.split()
    aliases = [maker]
    aliases.extend(maker + ' ' + ' '.join(words[:i]) for i in range(1, min(5, len(words)) + 1))
    if len(words) >= 2 and words[0].isalpha() and words[1].isdecimal():
        aliases.append(' '.join(words[:2]))
    return tuple(dict.fromkeys(aliases))


def normalize_model(value):
    return re.sub(r'\bseries\b\s*', '', normalized(value)).strip()


def exact_model(query, title, brand):
    return normalize_model(query) in model_aliases(title, brand)


def is_negated(before):
    clause = re.split(r'[.!?,;:]|\b(?:but|however)\b', before.casefold(), flags=re.I)[-1]
    tail = re.findall(r"[\w]+(?:'[\w]+)?", clause.replace('’', "'"))[-3:]
    return any(word in ('no', 'not', 'never', 'without') or word.endswith("n't") for word in tail)


def interpret(text, brands):
    remaining = text
    values = {}
    rules = (
        ('budget', r'(?<![\w$])(?:(?:about|under|up to)\s+\$?\s*|\$\s*)((?:\d{1,3}(?:,\d{3}){1,2}|\d{1,6})(?:\.\d{1,2})?)(?!\d|[.,]\d|\w)(?:\s+total)?',
         lambda m: int(Decimal(m[1].replace(',', '')) * 100)),
        ('hand', r'\b(left|right)[ -]hand(?:ed)?\b', lambda m: m[1].lower()),
        ('sound', r'\b(bright|warm|twangy|heavy)\b', lambda m: {'twangy':'bright','heavy':'warm'}.get(m[1].lower(),m[1].lower())),
        ('amp', r'\b(?:with an? amp(?:lifier)?|amp included|kit)\b', lambda _: True),
        ('cable', r'\b(?:with a cable|cable included)\b', lambda _: True),
        ('goal', r'\b(?:first guitar|beginner|for my kid)\b', lambda _: 'first guitar'),
    )
    for key, pattern, transform in rules:
        matched = next((m for m in re.finditer(pattern, remaining, re.I) if not is_negated(remaining[:m.start()])), None)
        if matched:
            value = transform(matched)
            if key != 'budget' or 0 < value <= 99999999:
                values[key] = value
                remaining = remaining[:matched.start()] + ' ' + remaining[matched.end():]
    if brands:
        brand_pattern = '|'.join(re.escape(brand) for brand in sorted(brands, key=lambda brand: (-len(brand), brand)))
        match = next((m for m in re.finditer(r'(?<!\w)(' + brand_pattern + r')(?!\w)', remaining, re.I)
                      if not is_negated(remaining[:m.start()])), None)
        if match:
            values['brand'] = next(b for b in brands if b.casefold() == match[1].casefold())
            remaining = remaining[:match.start()] + ' ' + remaining[match.end():]
    vague = bool(re.search(r'\b(?:cheap|affordable|not too expensive)\b', remaining, re.I)) and 'budget' not in values
    age = re.search(r'\b(\d{1,2})[- ]year[- ]old\b|\bage\s+(\d{1,2})\b', remaining, re.I)
    if age:
        remaining = remaining[:age.start()] + ' ' + remaining[age.end():]
    words = [word for word in normalized(remaining).split() if word not in FILLER]
    if age:
        words.append('age ' + (age[1] or age[2]))
    return {'filters': asdict(Filters(**values)), 'youSaid': list(dict.fromkeys(words)),
            'budgetChoices': [15000, 25000, 40000] if vague else []}


def review_lines(text):
    clean = re.sub(r'<br\s*/?>', '\n', html.unescape(text), flags=re.I)
    return [line.strip() for line in clean.split('\n') if line.strip()]


def sentences(text):
    clean = re.sub(r'<br\s*/?>', '\n', html.unescape(text), flags=re.I)
    return [line.strip() for line in re.split(r'(?<=[.!?])\s+|\n', clean) if line.strip()]


def quote_matches(text, words):
    if not QUOTE_MIN_LENGTH <= len(text) <= QUOTE_MAX_LENGTH:
        return False
    for word in words:
        if re.fullmatch(r'age \d{1,2}', word):
            n = word.split()[1]
            if re.search(rf'\b(?:{n}[- ]year[- ]old|age\s+{n})\b', text, re.I):
                return True
        elif word and not word.isdecimal():
            for match in re.finditer(r'(?<!\w)' + re.escape(word) + r'(?!\w)', text, re.I):
                rest = text[:match.start()] + ' ' + text[match.end():]
                if word not in GENRES or MUSIC_CONTEXT.search(rest):
                    return True
    return False


def money(cents):
    return f'${cents // 100:,}.{cents % 100:02}'


def comparison_summary(products, filters):
    lines = []
    if filters.budget is not None:
        within = [row['name'] for row in products if row['setup_total'] <= filters.budget]
        lines.append(f'Within {money(filters.budget)}: {", ".join(within)}.' if within else f'None of these fits {money(filters.budget)}.')
    least = min(row['setup_total'] for row in products)
    lines.append(f'Lowest total: {", ".join(row["name"] for row in products if row["setup_total"] == least)} at {money(least)}.')
    if filters.sound:
        sounding = [row['name'] for row in products if sound_line(row['pickup'], filters.sound).startswith('✓')]
        lines.append('Has the sound you asked for: ' + (', '.join(sounding) or 'none listed') + '.')
    return lines
