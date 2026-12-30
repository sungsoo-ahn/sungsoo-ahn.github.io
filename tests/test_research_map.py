import copy
import importlib.util
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('research_map', ROOT / 'scripts/research_map.py')
map_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(map_module)


class ResearchMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.publications, cls.pool = map_module.load_inputs()
        cls.group = map_module.group_names(map_module.load_homepage())

    def errors_for(self, mutate):
        data = copy.deepcopy(self.data)
        mutate(data)
        return map_module.validate(data, self.publications, self.pool)
    def test_openreview_source_exceptions_are_narrow(self):
        for key in ('ram2027diffusion', 'seong2027exfitbench', 'woo2026pxrdbench'):
            errors = self.errors_for(lambda data: next(w for w in data['works'] if w['id'] == key)['sources'][0].update(url='https://openreview.net/pdf?id=unrelated'))
            self.assertTrue(any(f'{key}: prefer arXiv' in error for error in errors))

    def test_corpus_and_reports_are_consistent(self):
        self.assertEqual(map_module.validate(self.data, self.publications, self.pool), [])
        reports = map_module.render_reports(self.data, self.publications, self.pool, self.group)
        for path, name in map_module.REPORTS.items():
            self.assertEqual((ROOT / path).read_text(), reports[name])

    def test_new_publication_requires_an_annotation(self):
        publication = {**self.publications[0], 'id': 'newpaper'}
        errors = map_module.validate(self.data, self.publications + [publication], self.pool)
        self.assertTrue(any('newpaper: expected one station' in e for e in errors))

    def test_paper_hover_requires_a_publication_abstract(self):
        publications = copy.deepcopy(self.publications)
        ids = self.data['works'][0]['publication_ids']
        for pub in publications:
            if pub['id'] in ids:
                pub.pop('abstract', None)
        errors = map_module.validate(self.data, publications, self.pool)
        self.assertTrue(any('publication abstract is required' in error for error in errors))

    def test_duplicate_station_assignment_is_rejected(self):
        errors = self.errors_for(lambda d: d['works'][1]['publication_ids'].append(d['works'][0]['publication_ids'][0]))
        self.assertTrue(any('found 2' in e for e in errors))

    def test_connection_requires_both_endpoint_sources(self):
        errors = self.errors_for(lambda d: d['relationships'][0]['evidence'].pop())
        self.assertTrue(any('needs evidence from both endpoints' in e for e in errors))

    def test_idea_window_and_selected_idea_names_are_validated(self):
        for value in (0, -1, True, '5'):
            self.assertTrue(any('idea_window_years' in e for e in self.errors_for(lambda d: d.update(idea_window_years=value))))
        for value in ('', None, []):
            self.assertTrue(any('map_idea' in e for e in self.errors_for(lambda d: d['relationships'][0].update(map_idea=value))))

    def test_invalid_evidence_index_is_rejected(self):
        errors = self.errors_for(lambda d: d['relationships'][0]['evidence'][0].update(source=10))
        self.assertTrue(any('evidence source is out of range' in e for e in errors))

    def test_keywords_and_theme_assignments_cannot_drift(self):
        errors = self.errors_for(lambda d: d['works'][0]['keywords'].append('missing_keyword'))
        self.assertTrue(any('unknown keyword missing_keyword' in e for e in errors))
        errors = self.errors_for(lambda d: d['works'][0]['memberships'][0].update(theme='missing_theme'))
        self.assertTrue(any('unknown theme missing_theme' in e for e in errors))

    def test_arxiv_review_pins_a_version(self):
        errors = self.errors_for(lambda d: d['works'][0]['sources'][0].update(url='https://arxiv.org/abs/2602.07351'))
        self.assertTrue(any('must pin a version' in e for e in errors))

    def test_malformed_nested_evidence_has_an_actionable_error(self):
        errors = self.errors_for(lambda d: d['relationships'][0]['evidence'].append(None))
        self.assertTrue(any('evidence reference must be an object' in e for e in errors))
        errors = self.errors_for(lambda d: d['works'][0]['sources'][0].update(url=None))
        self.assertTrue(any('source URL must be HTTPS' in e for e in errors))

    def test_partial_review_stays_visible(self):
        def mutate(d):
            next(w for w in d['works'] if w['review_status'] == 'partial').pop('coverage_note')
        self.assertTrue(any('partial review needs' in e for e in self.errors_for(mutate)))

    def test_unassigned_keywords_are_allowed_in_overcomplete_pool(self):
        pool = copy.deepcopy(self.pool)
        pool['keywords'].append({'id': 'future_topic', 'label': 'Future topic', 'aliases': []})
        self.assertEqual(map_module.validate(self.data, self.publications, pool), [])

    def test_every_paper_requires_permanent_major_theme_coverage(self):
        errors = self.errors_for(lambda data: next(theme for theme in data['taxonomy'] if theme['id'] == 'd_materials').update(map_role='detail'))
        self.assertTrue(any('major domain theme' in error for error in errors))

    def test_chronology_requires_verified_source_and_valid_precision(self):
        errors = self.errors_for(lambda data: data['works'][0]['chronology'].update(date='2026-13-05'))
        self.assertTrue(any('valid ISO date or month' in error for error in errors))
        errors = self.errors_for(lambda data: data['works'][0]['chronology'].update(source='https://openreview.net/example'))
        self.assertTrue(any('outside OpenReview' in error for error in errors))
        errors = self.errors_for(lambda data: data['works'][0]['chronology'].update(date='2026-12'))
        self.assertTrue(any('precision must match' in error for error in errors))

    def test_chronology_rejects_later_events_and_unverified_authorship(self):
        errors = self.errors_for(lambda data: data['works'][0]['chronology'].update(date='2026-12-06'))
        self.assertTrue(any('earliest eligible event' in error for error in errors))
        errors = self.errors_for(lambda data: next(w for w in data['works'] if w['id'] == 'woo2026pxrdbench')['chronology']['events'][0].pop('author'))
        self.assertTrue(any('verify authorship' in error for error in errors))
        errors = self.errors_for(lambda data: next(w for w in data['works'] if w['id'] == 'woo2026pxrdbench')['chronology']['events'][0].update(source='https://arxiv.org/abs/2602.07351'))
        self.assertTrue(any('source must match its version' in error for error in errors))

    def test_biorxiv_chronology_is_verified_and_versioned(self):
        work = next(w for w in self.data['works'] if w['id'] == 'bae2026kfold')
        self.assertEqual(work['chronology']['date'], '2026-10-28')
        self.assertEqual(work['review_status'], 'partial')
        for field, message in (('author', 'verify authorship'), ('version', 'must pin a version')):
            errors = self.errors_for(lambda d: next(w for w in d['works'] if w['id'] == 'bae2026kfold')['chronology']['events'][0].pop(field))
            self.assertTrue(any(message in error for error in errors))

    def rows(self, data=None, group=None):
        overview = ET.fromstring(map_module.render_overview(data or self.data, self.publications, group or self.group))
        return overview, [node for node in overview if node.get('class').startswith('rm-row')]

    def test_homepage_lists_every_work_once_newest_first(self):
        overview, rows = self.rows()
        self.assertEqual(sorted(row.get('data-work') for row in rows), sorted(work['id'] for work in self.data['works']))
        dates = [row.get('data-date') for row in rows]
        self.assertEqual(dates, sorted(dates, reverse=True))
        self.assertEqual([node.find('h3').text for node in overview if node.get('class') == 'rm-year'],
                         ['2026', '2025', '2024', '2023', '2022', '2015 to 2021'])
        for row in rows:
            work = next(work for work in self.data['works'] if work['id'] == row.get('data-work'))
            paper = map_module.editions(work, self.publications)[0]
            link = row.find('.//a')
            self.assertEqual(link.text, work['map_label'])
            self.assertEqual(link.get('title'), paper['title'])
            self.assertEqual(row.find(".//p[@class='rm-summary']").text, work['summary'])
            self.assertEqual(row.find(".//span[@class='rm-venue']").text, f'{paper["venue"]} {paper["year"]}')
            self.assertNotIn('openreview.net', link.get('href'))

    def test_tracks_use_central_domains_in_legend_order(self):
        _, rows = self.rows()
        keys = ET.fromstring('<div>' + map_module.render_legend(self.data) + '</div>').findall('button')
        labels = [key.get('aria-label') for key in keys]
        themes = {theme['id']: theme for theme in self.data['taxonomy']}
        self.assertEqual({theme for theme in themes if themes[theme]['kind'] == 'domain' and themes[theme]['map_role'] == 'major'}, set(map_module.LANES))
        for row in rows:
            work = next(work for work in self.data['works'] if work['id'] == row.get('data-work'))
            lanes = [int(lane) for lane in row.get('data-lanes').split()]
            self.assertEqual(lanes, sorted(lanes))
            central = {themes[m['theme']]['map_label'] for m in work['memberships'] if m['theme'] in map_module.LANES and m['role'] == 'central'}
            self.assertEqual({labels[lane] for lane in lanes}, central)
            self.assertEqual([node.text for node in row.iter('b')], [labels[lane] for lane in lanes])
            self.assertEqual('rm-multi' in row.get('class'), len(lanes) > 1)

    def test_emphasis_follows_authorship(self):
        led = map_module.is_group_led
        group = {'Student One'}
        self.assertTrue(led(['Sungsoo Ahn', 'Other'], group))
        self.assertTrue(led(['Other', 'Sungsoo Ahn†'], group))
        self.assertTrue(led(['Student One', 'Sungsoo Ahn', 'Other'], group))
        self.assertTrue(led(['Other*', 'Student One*', 'Sungsoo Ahn', 'Other'], group))
        self.assertFalse(led(['Other', 'Student One', 'Sungsoo Ahn', 'Other'], group))
        self.assertNotIn('Minsu Kim', self.group)
        _, rows = self.rows()
        names = {row.find('.//a').text: 'rm-led' in row.get('class') for row in rows}
        for name in ('VS / AVI', 'Adaptive Teachers', 'LS-GFN', 'BootGen', 'K-Fold'):
            self.assertFalse(names[name], name)
        for name in ('LED-GFN', 'SGDS', 'MADField', 'Blossom-BP'):
            self.assertTrue(names[name], name)

    def test_paper_links_prefer_bibliographic_then_reviewed_arxiv(self):
        work = {'publication_ids': ['a'], 'sources': [{'url': 'https://arxiv.org/pdf/2401.00001v2.pdf'}]}
        paper = {'id': 'a', 'year': 2024, 'html': 'https://openreview.net/forum?id=x'}
        self.assertEqual(map_module.paper_url(work, [{**paper, 'arxiv': '2402.00002'}]), 'https://arxiv.org/abs/2402.00002')
        self.assertEqual(map_module.paper_url(work, [paper]), 'https://arxiv.org/abs/2401.00001v2')
        work['sources'] = [{'url': 'https://openreview.net/pdf?id=x'}]
        self.assertEqual(map_module.paper_url(work, [paper]), '/publications/#a')
        self.assertEqual(map_module.paper_url(work, [{**paper, 'html': 'https://example.org/p'}]), 'https://example.org/p')

    def test_track_colors_are_distinct_and_visible_on_white(self):
        colors = [theme['display_color'] for theme in self.data['taxonomy'] if theme['id'] in map_module.LANES]
        self.assertEqual(len(set(colors)), len(map_module.LANES))
        for color in colors:
            channels = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
            linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in channels]
            luminance = sum(v * weight for v, weight in zip(linear, (0.2126, 0.7152, 0.0722)))
            self.assertGreaterEqual(1.05 / (luminance + 0.05), 3, color)

    def test_members_have_links_and_existing_photos(self):
        homepage = map_module.load_homepage()
        for member in homepage['members']:
            self.assertTrue(member['url'].startswith('https://'), member['name'])
            if 'photo' in member:
                self.assertTrue((ROOT / 'assets/img/members' / member['photo']).is_file(), member['photo'])

    def test_display_names_are_required_and_do_not_replace_scientific_names(self):
        errors = self.errors_for(lambda data: data['works'][0].pop('map_label'))
        self.assertTrue(any('missing map_label' in error for error in errors))
        errors = self.errors_for(lambda data: data['relationships'][0].pop('map_label'))
        self.assertTrue(any('missing map_label' in error for error in errors))
        self.assertEqual(len(self.pool['keywords']), 412)

    def test_contribution_annotations_require_one_known_category_and_rationale(self):
        errors = self.errors_for(lambda d: d['works'][0].pop('map_contribution'))
        self.assertTrue(any('recognized map_contribution' in error for error in errors))
        errors = self.errors_for(lambda d: d['works'][0].update(map_contribution=['generation', 'symmetry']))
        self.assertTrue(any('recognized map_contribution' in error for error in errors))
        errors = self.errors_for(lambda d: d['works'][0].pop('map_contribution_reason'))
        self.assertTrue(any('map_contribution_reason required' in error for error in errors))
        errors = self.errors_for(lambda d: d['contribution_categories'][0].update(shape='octagon'))
        self.assertTrue(any('unsupported contribution shape' in error for error in errors))

    def test_secondary_contributions_are_optional_known_unique_and_distinct(self):
        for secondary in [None, "generation", ["unknown"], [[]], ["search", "search"]]:
            with self.subTest(secondary=secondary):
                errors = self.errors_for(lambda d: d['works'][0].update(map_secondary_contributions=secondary))
                self.assertTrue(any('secondary' in error for error in errors))
        errors = self.errors_for(lambda d: d['works'][0].update(map_secondary_contributions=[d['works'][0]['map_contribution']]))
        self.assertTrue(any('exclude the main contribution' in error for error in errors))
        errors = self.errors_for(lambda d: d['works'][0].update(map_secondary_contributions=[]))
        self.assertEqual(errors, [])

    def test_display_hints_reject_invalid_geometry_and_unknown_fields(self):
        invalid = [None, {}, {'y': float('nan')}, {'y': float('inf')}, {'y': True},
                   {'y': 7}, {'y': 293}, {'y': 164, 'label_side': 'left'},
                   {'y': 164, 'label_side': []}, {'y': 164, 'label_gap': -1},
                   {'y': 164, 'label_gap': 25}, {'y': 164, 'label_gap': True},
                   {'y': 164, 'label_gap': float('nan')}, {'y': 164, 'x': 42}]
        for hint in invalid:
            with self.subTest(hint=hint):
                errors = self.errors_for(lambda data: data['works'][0].update(map_layout=hint))
                self.assertTrue(any('map_layout' in error for error in errors))
        errors = self.errors_for(lambda data: data['works'][0].update(map_layout={'y': 164}))
        self.assertEqual(errors, [])

    def test_legacy_geometry_and_overview_flags_are_optional(self):
        data = copy.deepcopy(self.data)
        for item in data['works'] + data['taxonomy']:
            for key in ('x', 'y', 'overview'):
                item.pop(key, None)
        self.assertEqual(map_module.validate(data, self.publications, self.pool), [])
        self.assertEqual(map_module.render_overview(data, self.publications, self.group),
                         map_module.render_overview(self.data, self.publications, self.group))


if __name__ == '__main__':
    unittest.main()
