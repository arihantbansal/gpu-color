"""Small helpers over fontTools for writing GSUB, GPOS, and GDEF tables."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from fontTools.otlLib import builder as otl
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables import otTables as ot

IGNORE_BASES, IGNORE_LIGATURES, IGNORE_MARKS, USE_FILTER = 0x2, 0x4, 0x8, 0x10
BASE, LIGATURE, MARK = 1, 2, 3  # GDEF glyph classes


class Shift(ot.SingleSubst):
    """Replace each covered glyph with the one `delta` places along in the font."""

    def __init__(self, coverage: ot.Coverage, delta: int) -> None:
        super().__init__()
        self.shared_coverage, self.delta = coverage, delta

    def preWrite(self, font: TTFont) -> dict:
        self.Format = 1
        return {"Coverage": self.shared_coverage, "DeltaGlyphID": self.delta % 65536}


def class_def(kind: type, classes: dict[str, int]):
    table = kind()
    table.classDefs = classes
    return table


def records(calls: Iterable[tuple[int, int]]) -> list[ot.SubstLookupRecord]:
    """Lookups to run at positions of a match: (position, lookup) pairs."""
    result = []
    for position, lookup in calls:
        record = ot.SubstLookupRecord()
        record.SequenceIndex, record.LookupListIndex = position, lookup
        result.append(record)
    return result


def extend(lookup: ot.Lookup) -> None:
    """Give a lookup's subtables 32-bit offsets. The tables are too big for 16-bit ones."""
    for i, subtable in enumerate(lookup.SubTable):
        extension = ot.ExtensionSubst()
        extension.Format = 1
        extension.ExtensionLookupType = lookup.LookupType
        extension.ExtSubTable = subtable
        lookup.SubTable[i] = extension
    lookup.LookupType = 7


class Gsub:
    """Collects lookups. Feature lookups run in the order they were added."""

    def __init__(self, font: TTFont) -> None:
        self.glyph_map = font.getReverseGlyphMap()
        self.lookups: list[ot.Lookup] = []
        self.features: dict[str, list[int]] = {}
        self.filters: list[ot.Coverage] = []

    def coverage(self, glyphs: Iterable[str]) -> ot.Coverage:
        return otl.buildCoverage(glyphs, self.glyph_map)

    def filter(self, glyphs: Iterable[str]) -> int:
        """A mark set. A lookup using it sees no other marks."""
        self.filters.append(self.coverage(glyphs))
        return len(self.filters) - 1

    def add(
        self,
        subtables: Sequence,
        feature: str | None = None,
        flags: int = 0,
        mark_filter: int | None = None,
    ) -> int:
        """Add a lookup. Without a feature it only runs when another lookup calls it."""
        lookup = otl.buildLookup(list(subtables), flags, mark_filter)
        extend(lookup)
        self.lookups.append(lookup)
        index = len(self.lookups) - 1
        if feature:
            self.features.setdefault(feature, []).append(index)
        return index

    def single(self, mapping: dict[str, str], feature: str | None = None) -> int:
        return self.add([otl.buildSingleSubstSubtable(mapping)], feature)

    def multiple(
        self, mapping: dict[str, Sequence[str]], feature: str | None = None
    ) -> int:
        return self.add([otl.buildMultipleSubstSubtable(mapping)], feature)

    def shift(self, coverage: ot.Coverage, delta: int) -> int:
        return self.add([Shift(coverage, delta)])

    def sequence(self, glyph_sets: Sequence, calls: Iterable[tuple[int, int]]):
        """When glyphs from these sets follow each other, run the calls."""
        table = ot.ContextSubst()
        table.Format = 3
        table.Coverage = [self.coverage(glyphs) for glyphs in glyph_sets]
        table.GlyphCount = len(table.Coverage)
        table.SubstLookupRecord = records(calls)
        table.SubstCount = len(table.SubstLookupRecord)
        return table

    def sequence_by_class(
        self,
        first: Iterable[str],
        classes: dict[str, int],
        rules: dict[int, tuple[list[int], list[tuple[int, int]]]],
    ):
        """One rule per class of first glyph: (classes that must follow, calls)."""
        table = ot.ContextSubst()
        table.Format = 2
        table.Coverage = self.coverage(first)
        table.ClassDef = class_def(ot.ClassDef, classes)
        table.SubClassSet = [None] * (max(classes.values()) + 1)
        table.SubClassSetCount = len(table.SubClassSet)
        for first_class, (following, calls) in rules.items():
            rule = ot.SubClassRule()
            rule.Class, rule.GlyphCount = following, len(following) + 1
            rule.SubstLookupRecord = records(calls)
            rule.SubstCount = len(rule.SubstLookupRecord)
            rule_set = ot.SubClassSet()
            rule_set.SubClassRule, rule_set.SubClassRuleCount = [rule], 1
            table.SubClassSet[first_class] = rule_set
        return table

    def by_neighbor(
        self,
        targets: Iterable[str],
        neighbors: dict[str, int],
        calls: dict[int, int],
        after: bool,
    ):
        """Run calls[class of the glyph after (or before) a target], or calls[0]."""
        targets = list(targets)
        table = ot.ChainContextSubst()
        table.Format = 2
        table.Coverage = self.coverage(targets)
        near, far = ("LookAhead", "Backtrack") if after else ("Backtrack", "LookAhead")
        setattr(table, f"{near}ClassDef", class_def(ot.ClassDef, neighbors))
        setattr(table, f"{far}ClassDef", class_def(ot.ClassDef, {}))
        table.InputClassDef = class_def(ot.ClassDef, {t: 1 for t in targets})
        rules = ot.ChainSubClassSet()
        rules.ChainSubClassRule = []
        # The rule without a neighbor always matches, so it goes last.
        for neighbor in sorted(calls, key=lambda c: (c == 0, c)):
            context = [neighbor] if neighbor else []
            rule = ot.ChainSubClassRule()
            setattr(rule, near, context)
            setattr(rule, f"{near}GlyphCount", len(context))
            setattr(rule, far, [])
            setattr(rule, f"{far}GlyphCount", 0)
            rule.Input, rule.InputGlyphCount = [], 1
            rule.SubstLookupRecord = records([(0, calls[neighbor])])
            rule.SubstCount = 1
            rules.ChainSubClassRule.append(rule)
        rules.ChainSubClassRuleCount = len(rules.ChainSubClassRule)
        table.ChainSubClassSet = [None, rules]
        table.ChainSubClassSetCount = 2
        return table

    def in_context(
        self,
        targets: Iterable[str],
        lookup: int,
        before: Iterable[str],
        after: Iterable[str] = (),
    ):
        """Run a lookup on each target after a glyph in `before` (and before `after`)."""
        table = ot.ChainContextSubst()
        table.Format = 3
        table.BacktrackCoverage, table.BacktrackGlyphCount = [self.coverage(before)], 1
        table.InputCoverage, table.InputGlyphCount = [self.coverage(targets)], 1
        table.LookAheadCoverage = [self.coverage(after)] if after else []
        table.LookAheadGlyphCount = len(table.LookAheadCoverage)
        table.SubstLookupRecord, table.SubstCount = records([(0, lookup)]), 1
        return table

    def backward(self, mapping: dict[str, str], ahead: Iterable[str]):
        """Working from the end, replace glyphs that come before one in `ahead`."""
        table = ot.ReverseChainSingleSubst()
        table.Format = 1
        table.Coverage = self.coverage(mapping)
        table.BacktrackCoverage, table.BacktrackGlyphCount = [], 0
        table.LookAheadCoverage, table.LookAheadGlyphCount = [self.coverage(ahead)], 1
        table.Substitute = [mapping[g] for g in table.Coverage.glyphs]
        table.GlyphCount = len(table.Substitute)
        return table


def layout_table(tag: str, features: dict[str, list[int]], lookups: list):
    """A GSUB or GPOS table whose features apply to every script."""
    names = sorted(features)
    feature_records = []
    for name in names:
        record = ot.FeatureRecord()
        record.FeatureTag, record.Feature = name, ot.Feature()
        record.Feature.FeatureParams = None
        record.Feature.LookupListIndex = features[name]
        record.Feature.LookupCount = len(features[name])
        feature_records.append(record)

    script_records = []
    for script in ("DFLT", "latn"):
        record = ot.ScriptRecord()
        record.ScriptTag, record.Script = script, ot.Script()
        language = record.Script.DefaultLangSys = ot.DefaultLangSys()
        language.LookupOrder, language.ReqFeatureIndex = None, 0xFFFF
        language.FeatureIndex = list(range(len(names)))
        language.FeatureCount = len(names)
        record.Script.LangSysRecord, record.Script.LangSysCount = [], 0
        script_records.append(record)

    table = newTable(tag)
    root = table.table = getattr(ot, tag)()
    root.Version = 0x00010000
    root.ScriptList, root.FeatureList = ot.ScriptList(), ot.FeatureList()
    root.LookupList = ot.LookupList()
    root.ScriptList.ScriptRecord = script_records
    root.ScriptList.ScriptCount = len(script_records)
    root.FeatureList.FeatureRecord = feature_records
    root.FeatureList.FeatureCount = len(feature_records)
    root.LookupList.Lookup, root.LookupList.LookupCount = lookups, len(lookups)
    return table


def gdef_table(classes: dict[str, int], filters: list[ot.Coverage]):
    table = newTable("GDEF")
    root = table.table = ot.GDEF()
    root.Version = 0x00010002
    root.GlyphClassDef = class_def(ot.GlyphClassDef, classes)
    root.AttachList = root.LigCaretList = root.MarkAttachClassDef = None
    root.MarkGlyphSetsDef = ot.MarkGlyphSetsDef()
    root.MarkGlyphSetsDef.MarkSetTableFormat = 1
    root.MarkGlyphSetsDef.Coverage = filters
    root.MarkGlyphSetsDef.MarkSetCount = len(filters)
    return table
