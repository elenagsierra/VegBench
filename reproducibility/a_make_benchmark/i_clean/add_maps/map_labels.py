"""Resolve map labels to reference alliances using the survey notebook's rules."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from map_common import DEFAULT_REFERENCE, field_key, json_text, read_csv, value_text

TYPE_WORDS = {'alliance', 'association', 'forest', 'woodland', 'shrubland', 'shrub',
              'scrub', 'grassland', 'herbaceous', 'meadow', 'series', 'vegetation',
              'type', 'stand', 'community'}
MANUAL_MATCHES = {
    'Salvia mellifera': 'Salvia mellifera - (Artemisia californica)',
    'Artemisia californica – Salvia mellifera': 'Salvia mellifera - (Artemisia californica)',
    'Chrysolepis sempervirens': 'Quercus vacciniifolia - Chrysolepis sempervirens',
    'Ceanothus integerrimus': 'Ceanothus cordulatus - Ceanothus integerrimus',
    'Ribes quercetorum': 'Ribes quercetorum - Rhus trilobata - Frangula californica',
    'Cephalanthus occidentalis': 'Cephalanthus occidentalis - Rosa californica',
    'Ceanothus cordulatus': 'Ceanothus cordulatus - Ceanothus integerrimus',
    'Rosa californica': 'Cephalanthus occidentalis - Rosa californica',
}
# Explicit, ordered aliases: arbitrary strings such as map class descriptions
# are never silently treated as alliance names.
FIELD_ALIASES = {
    'MCVAlliance': ('MCVAlliance', 'NVCSAlliance', 'NVCSAllian'),
    'MCVName': ('MCVName', 'NVCSName'),
    'MCVLevel': ('MCVLevel', 'NVCSLevel'),
    'CaCode': ('CaCode', 'Alliance_CaCode', 'Association_CaCode'),
    'FieldAlliance': ('FieldAlliance',),
    'FieldAssociation': ('FieldAssociation',),
}
LABEL_FIELDS = {field_key(alias) for aliases in FIELD_ALIASES.values() for alias in aliases}


def label_field(name):
    """Recognize known labels, including truncated and joined-table GDB fields."""
    if field_key(name) in LABEL_FIELDS:
        return field_key(name)
    for aliases in FIELD_ALIASES.values():
        for alias in aliases:
            if name.casefold().endswith('_' + alias.casefold()):
                return field_key(alias)
    return ''


def alpha(value):
    text = value_text(value)
    return ''.join(c for c in text.replace('_x000D_', '').replace(' and ', '')
                   .replace(' [pending]', '') if c.isalpha()).lower()


def stripped(value):
    words = value_text(value).split()
    while len(words) > 1 and alpha(words[-1]) in TYPE_WORDS:
        words.pop()
    return ' '.join(words)


@dataclass(frozen=True)
class Label:
    alliance: str = ''
    field: str = ''
    raw: str = ''
    rule: str = ''
    conflicts: tuple = ()


class LabelCleaner:
    def __init__(self, reference=DEFAULT_REFERENCE, *, manual_matches=MANUAL_MATCHES):
        columns, rows = read_csv(reference)
        required = {'alliance', 'association', 'alliance_ca_code', 'association_ca_code',
                    'common_name', 'nvcs_2009', 'mcv_1995'}
        if missing := required - set(columns):
            raise ValueError(f'Reference lacks columns: {sorted(missing)}')
        self.lookups = {}
        self.ambiguous = {}
        for column in required:
            grouped = {}
            for row in rows:
                raw = value_text(row[column])
                key = raw if column.endswith('_ca_code') else alpha(raw)
                if key and row['alliance']:
                    grouped.setdefault(key, set()).add(row['alliance'])
            self.lookups[column] = {key: next(iter(labels)) for key, labels in grouped.items()
                                    if len(labels) == 1}
            self.ambiguous[column] = {key for key, labels in grouped.items() if len(labels) > 1}
        known = {row['alliance'] for row in rows}
        if missing := set(manual_matches.values()) - known:
            raise ValueError(f'Manual corrections absent from reference: {sorted(missing)}')
        # The notebook uses exact stripped spelling for manual overrides.
        self.manual = {name.strip(): target for name, target in manual_matches.items()}
        self._clean = lru_cache(maxsize=50_000)(self._resolve)

    def name(self, raw, column):
        lookup = self.lookups[column]
        if alpha(raw) in self.ambiguous[column]:
            return ''
        return lookup.get(alpha(raw)) or lookup.get(alpha(stripped(raw)), '')

    def clean(self, row):
        values = {}
        for name in sorted(row, key=len, reverse=True):
            if key := label_field(name):
                values[key] = (name, value_text(row[name]))
        return self._clean(tuple(sorted((key, name, text) for key, (name, text) in values.items())))

    def _resolve(self, signature):
        values = {key: (name, text) for key, name, text in signature}
        candidates = []

        def fields(canonical):
            return [values[field_key(alias)] for alias in FIELD_ALIASES[canonical]
                    if values.get(field_key(alias), ('', ''))[1]]

        def add(raw, column, name, rule):
            alliance = self.name(raw, column)
            if alliance:
                candidates.append((alliance, name, raw, rule))

        def at_level(name, level):
            native = 'NVCSLevel' if label_field(name).startswith('nvcs') else 'MCVLevel'
            alternate = 'MCVLevel' if native == 'NVCSLevel' else 'NVCSLevel'
            actual = (values.get(field_key(native), ('', ''))[1]
                      or values.get(field_key(alternate), ('', ''))[1])
            return level in actual.casefold()

        for name, raw in fields('MCVAlliance'):
            add(raw, 'alliance', name, 'alliance_name')
            if raw in self.manual:
                candidates.append((self.manual[raw], name, raw, 'manual_match'))
        for name, raw in fields('MCVName'):
            if at_level(name, 'alliance'):
                add(raw, 'alliance', name, 'level_alliance_name')
            if at_level(name, 'association'):
                add(raw, 'association', name, 'level_association_parent')
        for name, raw in fields('CaCode'):
            # As in the notebook, association codes are tried first.
            alliance = (self.lookups['association_ca_code'].get(raw)
                        or self.lookups['alliance_ca_code'].get(raw))
            if alliance:
                candidates.append((alliance, name, raw, 'ca_code'))
        for name, raw in fields('FieldAlliance'):
            add(raw, 'alliance', name, 'field_alliance_name')
            add(raw, 'association', name, 'field_association_parent')
        for name, raw in fields('FieldAssociation'):
            add(raw, 'association', name, 'association_parent')
            add(raw, 'alliance', name, 'association_as_alliance')
        for column in ('common_name', 'nvcs_2009', 'mcv_1995'):
            for name, raw in fields('MCVAlliance') + fields('MCVName'):
                if at_level(name, 'alliance'):
                    add(raw, column, name, column)
        if not candidates:
            return Label(field=';'.join(name for name, _ in values.values()),
                         raw=json_text(dict(values.values())), rule='unmatched')
        winner = candidates[0]
        conflicts = tuple(candidate for candidate in candidates[1:] if candidate[0] != winner[0])
        return Label(*winner, conflicts)
