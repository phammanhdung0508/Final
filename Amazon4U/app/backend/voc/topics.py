import json
import re
from dataclasses import dataclass
from pathlib import Path

from .models import TopicMatch


@dataclass(frozen=True)
class CompiledTerm:
    value: str
    pattern: re.Pattern[str]


@dataclass(frozen=True)
class CompiledRule:
    topic_id: str
    topic_label: str
    rule_id: str
    terms: tuple[CompiledTerm, ...]


@dataclass(frozen=True)
class TopicConfig:
    minimum_count: int
    rules: tuple[CompiledRule, ...]


def load_topic_config(path: Path) -> TopicConfig:
    raw = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict) or type(raw.get('minimum_count')) is not int or raw['minimum_count'] < 1:
        raise ValueError('Topic config needs a positive minimum_count')
    topics = raw.get('topics')
    if not isinstance(topics, list) or not topics:
        raise ValueError('Topic config needs a nonempty topics list')
    rules = []
    topic_ids = set()
    rule_ids = set()
    for topic in topics:
        if not isinstance(topic, dict):
            raise ValueError('Each topic must be an object')
        topic_id, label, topic_rules = topic.get('id'), topic.get('label'), topic.get('rules')
        if (not isinstance(topic_id, str) or not re.fullmatch(r'[a-z][a-z0-9_]{1,63}', topic_id)
                or topic_id in topic_ids or not isinstance(label, str) or not label.strip()
                or not isinstance(topic_rules, list) or not topic_rules):
            raise ValueError('Invalid or duplicate topic definition')
        topic_ids.add(topic_id)
        for rule in topic_rules:
            if not isinstance(rule, dict):
                raise ValueError('Each topic rule must be an object')
            rule_id, terms = rule.get('id'), rule.get('terms')
            if (not isinstance(rule_id, str) or not re.fullmatch(r'[a-z][a-z0-9_]{1,63}', rule_id)
                    or rule_id in rule_ids or not isinstance(terms, list) or not terms):
                raise ValueError('Invalid or duplicate topic rule')
            compiled = []
            seen_terms = set()
            for term in terms:
                if not isinstance(term, str) or not term.strip() or len(term) > 100:
                    raise ValueError('Topic terms must be nonempty strings of at most 100 characters')
                value = term.strip()
                if value.casefold() in seen_terms:
                    raise ValueError(f'Duplicate topic term in rule {rule_id}')
                seen_terms.add(value.casefold())
                pattern = re.compile(r'(?<!\w)' + re.escape(value) + r'(?!\w)', re.IGNORECASE)
                compiled.append(CompiledTerm(value, pattern))
            rule_ids.add(rule_id)
            rules.append(CompiledRule(topic_id, label.strip(), rule_id, tuple(compiled)))
    return TopicConfig(raw['minimum_count'], tuple(rules))


def match_topics(title: str, text: str, rules: tuple[CompiledRule, ...]) -> tuple[TopicMatch, ...]:
    content = f'{title}\n{text}'
    matches = []
    for rule in rules:
        for term in rule.terms:
            if term.pattern.search(content):
                matches.append(TopicMatch(rule.topic_id, rule.topic_label, rule.rule_id, term.value))
    return tuple(matches)
