import re
from dataclasses import dataclass, field
from typing import Literal, Protocol

from .store_rules import is_negated


@dataclass(frozen=True)
class Decision:
    intent: Literal['compare', 'cart', 'filters', 'evidence', 'unknown']
    topic: str = ''
    positions: tuple[int, ...] = ()
    interpretation: Literal['local', 'chatgpt', 'chatgpt_unavailable'] = field(default='local', compare=False)


class AssistantProvider(Protocol):
    def decide(self, text: str) -> Decision: ...


GOAL_PHRASE = re.compile(r"\b(?:a|as a|my|your|his|her|their|our|for a)\s+(?:(?:good|great|decent|nice)\s+)?first\s+guitar\b")
ORDINALS = {'first': 0, 'second': 1, 'third': 2, 'fourth': 3, 'fifth': 4, 'sixth': 5, 'seventh': 6, 'eighth': 7}
NAME_NOISE = frozenset({'kit', 'pack', 'series', 'guitar', 'the', 'and'})


def named_guitars(text: str, names: dict[str, str]) -> list[str]:
    words = lambda value: set(re.findall(r"[a-z0-9][a-z0-9-]*", value.casefold())) - NAME_NOISE
    asked = words(text)
    owners: dict[str, set[str]] = {}
    for asin, name in names.items():
        for word in words(name):
            owners.setdefault(word, set()).add(asin)
    unique = {word: next(iter(asins)) for word, asins in owners.items() if len(asins) == 1}
    return [asin for asin in names if any(unique.get(word) == asin for word in asked)]


SPEC_TOPICS = {
    'connector': ('Connector type', r'\b(?:connectors?|xlr|usb|plugs?)\b'),
    'keys': ('Number of keys', r'\b(?:number of keys|how many keys|key count)\b'),
    'weight': ('Weight', r'\b(?:weight|weigh(?:s|t)?|how heavy)\b'),
    'dimensions': ('Dimensions', r'\b(?:dimensions|how big|physical size)\b'),
    'power': ('Power source', r'\b(?:power source|how is .{0,30}powered|phantom power)\b'),
    'brand': ('Brand', r'\b(?:brand|who makes)\b'),
}
UNVERIFIED_TOPICS = re.compile(r'\b(?:fit|fits|compatible|compatibility|stock|available now)\b', re.I)


def buyer_positions(text: str) -> tuple[int, ...]:
    query = GOAL_PHRASE.sub(' ', text.casefold().replace('’', "'"))
    group = re.search(r'\b(?:first|top)\s+(two|three|four|[234])\b', query)
    if group:
        count = {'two': 2, 'three': 3, 'four': 4}.get(group[1]) or int(group[1])
        return tuple(range(count))
    return tuple(dict.fromkeys(ORDINALS[word] for word in re.findall(r'\b(' + '|'.join(ORDINALS) + r')\b', query)))


class LocalDemoProvider:
    def decide(self, text: str) -> Decision:
        query = text.casefold().replace('’', "'")
        goal = bool(GOAL_PHRASE.search(query))
        query = GOAL_PHRASE.sub(' ', query)
        positions = buyer_positions(text)
        commands = (
            ('compare', r'\b(?:compare|side by side)\b'),
            ('cart', r'\badd\b.*\bcart\b'),
            ('filters', r"\b(?:lower|raise|set|change|make|show me|filter|i want|i'd like|i would like|i prefer|only)\b"
                        r'(?=.*(?:\d|\b(?:left|right|bright|warm|amp|cable)\b))'),
        )
        for intent, pattern in commands:
            if match := re.search(pattern, query):
                if is_negated(query[:match.start()]):
                    return Decision('unknown')
                return Decision(intent, positions=positions if intent != 'filters' else ())
        if UNVERIFIED_TOPICS.search(query):
            return Decision('unknown')
        if re.search(r'\b(?:tune|tuning)\b', query):
            return Decision('evidence', 'tuning', positions)
        if goal or re.search(r'\b(?:beginner|reviews?|buyers)\b', query):
            return Decision('evidence', 'beginner' if goal or 'beginner' in query else 'reviews', positions)
        if re.search(r'\b(?:pickup|pickups)\b', query):
            return Decision('evidence', 'pickups', positions)
        for topic, (_, pattern) in SPEC_TOPICS.items():
            if re.search(pattern, query):
                return Decision('evidence', topic, positions)
        if re.search(r'\b(?:price|cost|total|budget|how much)\b', query):
            return Decision('evidence', 'price', positions)
        if re.search(r'\b(?:specs|specifications|tell me about|what is this)\b', query):
            return Decision('evidence', 'overview', positions)
        if re.search(r'\b(?:amp|cable|included|includes|bundle)\b', query):
            return Decision('evidence', 'setup', positions)
        return Decision('unknown')
