"""Frozen-test boundary, conservative gate and contracted resume checks."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as ev


def fixture_case(group='edit'):
    record = {'id': 'f1', 'subject': 'Example', 'support_statement': 'SECRET', 'answers': ['Paris']}
    variant = {'id': 'v1', 'completion': {'prompt': 'Where is Example?', 'subject_span': [9, 16],
                                        'answers': ['Paris'], 'competitors': ['Rome'],
                                        'support_prompt': 'Reference fact: SECRET',
                                        'support_query_subject_span': [0, 7]}}
    return ev.bare_case(record, variant, group)


def rows(correct, prediction='Paris', group='edit'):
    return [{'case_id': 'id', 'group': group, 'correct': correct, 'prediction': prediction}]


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root/'runs').mkdir()
        self.root_patch = patch.object(ev, 'ROOT', self.root)
        self.root_patch.start()

    def tearDown(self):
        self.root_patch.stop()
        self.temp.cleanup()

    def test_bare_payload_contains_no_support_or_labels(self):
        case = fixture_case()
        payload = json.dumps([case['record'], case['variant']])
        self.assertNotIn('SECRET', payload)
        self.assertNotIn('Paris', payload)
        self.assertNotIn('support', payload)
        self.assertEqual(case['answers'], ['Paris'])
        self.assertEqual(case['variant']['completion']['answers'], [])

    def test_sealed_cases_cannot_be_read_before_marker(self):
        with patch.object(ev, 'jsonl', side_effect=AssertionError('A sealed file was read')) as reader:
            with self.assertRaisesRegex(RuntimeError, 'before the test-start freeze'):
                ev.build_cases('test', ['f1'])
            reader.assert_not_called()

    def test_validation_cannot_restart_after_test(self):
        (self.root/'runs'/'test_started.json').write_text('{}')
        with patch.object(ev, 'producer_contract', side_effect=AssertionError('Validation opened data')) as producer:
            with self.assertRaisesRegex(RuntimeError, 'after the final test'):
                ev.validate()
            producer.assert_not_called()

    def test_individual_locality_regression_rejects_even_with_net_gain(self):
        baseline = {group: {'correct': 1} for group in ev.GROUPS}
        metrics = {group: {'correct': 2, 'regressed': 0} for group in ev.GROUPS}
        preservation = {'perplexity_ratio': 1.04, 'maximum_ratio': 1.05, 'passes_preservation_gate': True}
        self.assertTrue(ev.validation_eligible(metrics, baseline, preservation))
        metrics['locality']['regressed'] = 1
        self.assertFalse(ev.validation_eligible(metrics, baseline, preservation))
        metrics['locality']['regressed'] = 0
        metrics['same_subject_control']['regressed'] = 1
        self.assertFalse(ev.validation_eligible(metrics, baseline, preservation))

    def test_validation_requires_measured_preservation_and_excludes_diagnostics(self):
        baseline = {group: {'correct': 1} for group in ev.GROUPS}
        metrics = {group: {'correct': 2, 'regressed': 0} for group in ev.GROUPS}
        self.assertTrue(ev.validation_behavior_eligible(metrics, baseline))
        self.assertFalse(ev.validation_eligible(metrics, baseline))
        passing = {'perplexity_ratio': 1.05, 'maximum_ratio': 1.05, 'passes_preservation_gate': True}
        self.assertTrue(ev.validation_eligible(metrics, baseline, passing))
        self.assertFalse(ev.validation_eligible(metrics, baseline, passing, diagnostic_only=True))
        failing = dict(passing, perplexity_ratio=1.06, passes_preservation_gate=False)
        self.assertFalse(ev.validation_eligible(metrics, baseline, failing))
        self.assertFalse(ev.validation_eligible(metrics, baseline, dict(failing, passes_preservation_gate=True)))
        self.assertFalse(ev.validation_eligible(metrics, baseline, dict(passing, perplexity_ratio=float('nan'))))
        self.assertTrue(ev.diagnostic_candidate({'dose': 0}))
        self.assertTrue(ev.diagnostic_candidate({'dose': 1, 'diagnostic_only': True}))
        self.assertFalse(ev.diagnostic_candidate({'dose': .5, 'diagnostic_only': False}))

    def test_native_match_requires_same_anchor_policy(self):
        common = {'mode': 'native', 'layer': 23, 'dose': 1., 'key_ridge': .01, 'locality_weight': 10}
        old = dict(common, id='a_old', anchor_policy='existing')
        augmented = dict(common, id='z_augmented', anchor_policy='augmented')
        diagnostic = dict(augmented, id='0_diagnostic', diagnostic_only=True)
        self.assertEqual(ev.matched_native(augmented, [old, diagnostic, augmented]), augmented)
        with self.assertRaisesRegex(RuntimeError, 'matched native control'):
            ev.matched_native(augmented, [old, diagnostic])

    def test_validation_preservation_caches_candidates_separately_and_base_once(self):
        (self.root/'data'/'sealed').mkdir(parents=True)
        (self.root/'data'/'generic_validation.jsonl').write_text('validation')
        (self.root/'data'/'sealed'/'generic_test.jsonl').write_text('test')
        ev.atomic_json(self.root/'preservation_protocol.json', {
            'max_tokens_per_paragraph': 256, 'maximum_relative_test_perplexity_increase_for_promotion': .05})
        contract = {'preservation_probe_required': True, 'maximum_validation_perplexity_ratio': 1.05}
        active = {'id': 'base'}; calls = []
        def activate(runtime, snapshots, base_hashes, spec):
            active['id'] = 'base' if spec is None else spec['id']
            return {'actual_weight_sha256': {'23': active['id']}}
        def measure(runtime, path, max_tokens):
            calls.append((active['id'], Path(path).name))
            return {'perplexity': {'base': 20., 'a': 20.5, 'b': 22.}[active['id']]}
        a, b = {'id': 'a', 'dose': .5}, {'id': 'b', 'dose': 1.3}
        with patch.object(ev, 'activate', side_effect=activate), patch.object(ev, 'restore'), \
                patch('generic_probe.measure', side_effect=measure):
            first = ev.preservation_probe(None, {}, {}, a, 'validation', contract)
            second = ev.preservation_probe(None, {}, {}, b, 'validation', contract)
            replay = ev.preservation_probe(None, {}, {}, a, 'validation', contract)
            self.assertEqual(first, replay)
            self.assertTrue(first['passes_preservation_gate'])
            self.assertFalse(second['passes_preservation_gate'])
            self.assertEqual(calls, [('base', 'generic_validation.jsonl'),
                                     ('a', 'generic_validation.jsonl'), ('b', 'generic_validation.jsonl')])
            self.assertEqual(len(list((self.root/'runs'/'validation').glob('generic_probe_selected_candidate_*.json'))), 2)
            self.assertTrue((self.root/'runs'/'validation'/'generic_probe_base.json').exists())
            ev.atomic_json(self.root/'runs'/'test_started.json', {})
            final = ev.preservation_probe(None, {}, {}, a, 'test', contract)
            self.assertTrue((self.root/'runs'/'test'/'generic_probe_selected.json').exists())
            self.assertFalse(final['used_for_candidate_selection'])
            self.assertTrue(final['gate_applied'])

    def test_validation_selects_lower_recall_passing_model_and_records_zero_dose(self):
        common = {'mode': 'native', 'layer': 23, 'key_ridge': .01, 'locality_weight': 10,
                  'anchor_policy': 'augmented'}
        high = dict(common, id='high', dose=1.3)
        safe = dict(common, id='safe', dose=.5)
        zero = dict(common, id='zero', dose=0., diagnostic_only=True)
        ev.atomic_json(self.root/'runs'/'training_selection.json', {'complete': True, 'edit_ids': ['f1']})
        ev.atomic_json(self.root/'runs'/'candidates.json', {'complete': True, 'candidates': [high, safe, zero]})
        contract = {'model': {'path': '/model'}, 'preservation_probe_required': True,
                    'maximum_validation_perplexity_ratio': 1.05}
        factual_calls = []; probe_calls = []
        def evaluate_arm(runtime, cases, stage, name, contract, activation, candidate=None):
            factual_calls.append(name)
            return [{'case_id': 'e1', 'group': 'edit', 'correct': name in ('high', 'safe'), 'prediction': name},
                    {'case_id': 'e2', 'group': 'edit', 'correct': name == 'high', 'prediction': name},
                    {'case_id': 'l1', 'group': 'locality', 'correct': True, 'prediction': 'same'},
                    {'case_id': 'c1', 'group': 'same_subject_control', 'correct': True, 'prediction': 'same'}]
        def activate(runtime, snapshots, hashes, spec):
            name = 'base' if spec is None else spec['id']
            return {'actual_weight_sha256': {'23': name}, 'actual_patch': None}
        def preservation(runtime, snapshots, hashes, spec, stage, contract):
            probe_calls.append(spec['id'])
            ratio = {'high': 1.1, 'safe': 1.02, 'zero': 1.07}[spec['id']]
            return {'perplexity_ratio': ratio, 'maximum_ratio': 1.05, 'passes_preservation_gate': ratio <= 1.05}
        runtime = SimpleNamespace(snapshot_weights=lambda layers: {23: {}}, weight_hashes=lambda layer: 'base',
                                  restore_weights=lambda snapshots: {'23': 'base'}, close=lambda: None)
        with patch.object(ev, 'producer_contract', return_value=contract), \
                patch.object(ev, 'build_cases', return_value=[{}, {}, {}, {}]), \
                patch.object(ev, 'Runtime', return_value=runtime), \
                patch.object(ev, 'evaluate_arm', side_effect=evaluate_arm), \
                patch.object(ev, 'activate', side_effect=activate), \
                patch.object(ev, 'preservation_probe', side_effect=preservation), \
                patch.object(ev, 'verify_contract'), patch.object(ev, 'announce'), \
                patch.object(ev, 'shuffled_control', return_value=dict(safe, id='shuffled')):
            frozen = ev.validate()
        self.assertEqual(frozen['selected_candidate_id'], 'safe')
        self.assertEqual(factual_calls, ['base', 'high', 'safe'])
        self.assertEqual(probe_calls, ['high', 'safe', 'zero'])
        report = ev.read_json(self.root/'runs'/'validation_results.json')
        self.assertEqual([r['selection_eligible'] for r in report['candidates']], [False, True])
        self.assertEqual(report['diagnostic_candidates'][0]['candidate']['id'], 'zero')
        self.assertFalse(report['diagnostic_candidates'][0]['selection_eligible'])
        self.assertTrue(report['diagnostic_candidates'][0]['factual_evaluation_skipped'])
        self.assertFalse((self.root/'runs'/'test_started.json').exists())

    def test_cache_reuses_only_identical_contract_and_runtime_gets_no_answers(self):
        calls = []
        def generate(record, variant, **kwargs):
            calls.append((record, variant, kwargs))
            self.assertEqual(variant['completion']['answers'], [])
            self.assertEqual(kwargs, {'supported': False, 'capture': False,
                                      'intervention': None, 'max_new_tokens': 32})
            return {'prediction': 'The answer is Paris.', 'correct': False, 'supported': False,
                    'prompt_sha256': hashlib.sha256(variant['completion']['prompt'].encode()).hexdigest()}
        runtime = SimpleNamespace(generate=generate)
        activation = {'actual_weight_sha256': {'1': {'gate': 'abc'}}}
        contract = {'source': 'version-one'}
        first = ev.evaluate_arm(runtime, [fixture_case()], 'validation', 'base', contract, activation)
        second = ev.evaluate_arm(runtime, [fixture_case()], 'validation', 'base', contract, activation)
        self.assertTrue(first[0]['correct'])
        self.assertEqual(first, second)
        self.assertEqual(len(calls), 1)
        with self.assertRaisesRegex(RuntimeError, 'different frozen artifact'):
            ev.evaluate_arm(runtime, [fixture_case()], 'validation', 'base', {'source': 'changed'}, activation)
        self.assertEqual(len(calls), 1)

    def test_preparation_publishes_freeze_before_sealed_verification(self):
        frozen = {'complete': True, 'selection_eligible': True, 'selected_candidate_id': 'winner',
                  'contract': {'sealed_expected_sha256': {'data/sealed/edit_test.jsonl': 'commitment'}},
                  'arms': {'selected': {'candidate': {'id': 'winner'}}},
                  'validation_results_sha256': 'validation-hash'}
        ev.atomic_json(self.root/'runs'/'selection.json', frozen)
        selection_hash = ev.digest(self.root/'runs'/'selection.json')
        ev.atomic_json(self.root/'runs'/'selection_hash.json', {'selection_sha256': selection_hash})
        events = []
        original_digest = ev.digest
        def digest(path):
            return 'validation-hash' if Path(path).name == 'validation_results.json' else original_digest(path)
        def verify(contract, include_sealed=False):
            if include_sealed:
                self.assertTrue((self.root/'runs'/'test_started.json').exists())
                events.append('sealed_verified_after_freeze')
            else:
                self.assertFalse((self.root/'runs'/'test_started.json').exists())
                events.append('sources_verified')
        with patch.object(ev, 'digest', side_effect=digest), patch.object(ev, 'verify_contract', side_effect=verify), \
                patch.object(ev, '_artifact', return_value={}):
            result = ev.prepare_test()
        self.assertEqual(result, frozen)
        self.assertEqual(events, ['sources_verified', 'sealed_verified_after_freeze'])

    def test_failed_validation_never_opens_sealed_data(self):
        frozen = {'complete': True, 'selection_eligible': False}
        ev.atomic_json(self.root/'runs'/'selection.json', frozen)
        ev.atomic_json(self.root/'runs'/'selection_hash.json',
                       {'selection_sha256': ev.digest(self.root/'runs'/'selection.json')})
        with patch.object(ev, 'verify_contract', side_effect=AssertionError('Seal inspection')) as verify:
            with self.assertRaisesRegex(RuntimeError, 'final test remains sealed'):
                ev.prepare_test()
            verify.assert_not_called()
        self.assertFalse((self.root/'runs'/'test_started.json').exists())

    def test_preservation_failure_blocks_preliminary_promotion(self):
        base = {group: {'correct': 2, 'regressed': 0} for group in ev.GROUPS}
        selected = {group: {'correct': 2, 'regressed': 0} for group in ev.GROUPS}
        selected['edit']['correct'] = 4
        metrics = {'base': base, 'selected': selected, 'shuffled': base}
        checks, promote = ev.test_promotion(metrics, {'passes_preservation_gate': False})
        self.assertFalse(promote)
        self.assertFalse(checks['generic_perplexity_within_registered_limit'])
        self.assertTrue(checks['edit_strictly_above_base'])

    def test_source_alias_scores_outside_inference_and_is_hash_bound(self):
        (self.root/'data').mkdir()
        alias_path = self.root/'data'/'evaluation_aliases.json'
        ev.atomic_json(alias_path, {'schema_version': 1, 'established_before_validation': True,
                                   'aliases': {'f1': ['New York']}})
        case = fixture_case()
        case['answers'] = ['New York City']
        self.assertFalse(ev.score_answer('New York', case['answers'])['correct'])
        before_payload = json.dumps([case['record'], case['variant']], sort_keys=True)
        ev.apply_evaluation_aliases([case])
        self.assertEqual(before_payload, json.dumps([case['record'], case['variant']], sort_keys=True))
        self.assertEqual(case['evaluation_aliases_added'], ['New York'])
        def generate(record, variant, **kwargs):
            self.assertNotIn('New York', json.dumps([record, variant]))
            return {'prediction': 'New York', 'correct': False, 'supported': False,
                    'prompt_sha256': case['prompt_sha256']}
        result = ev.evaluate_arm(SimpleNamespace(generate=generate), [case], 'validation', 'alias',
                                 {'registry_sha256': ev.digest(alias_path)}, {'actual_weight_sha256': {}})
        self.assertTrue(result[0]['correct'])
        real_digest, real_read_json = ev.digest, ev.read_json
        def fake_digest(path):
            return real_digest(path) if Path(path) == alias_path else 'other-unchanged-hash'
        def fake_read_json(path):
            if Path(path).name == 'MANIFEST.json': return {'files': {}}
            if Path(path).name == 'experiment.json': return {'student_path': '/model', 'student_revision': 'pinned'}
            if Path(path).name == 'refinement_protocol.json':
                return {'registered_before_v3_generation': True, 'diagnostics_eligible_for_selection': False,
                        'maximum_validation_perplexity_ratio': 1.05}
            if Path(path).name == 'generic_fit_manifest.json':
                return {'complete': True, 'file': 'data/generic_fit.jsonl',
                        'sha256': 'other-unchanged-hash', 'protocol_sha256': 'other-unchanged-hash'}
            return real_read_json(path)
        with patch.object(ev, 'digest', side_effect=fake_digest), patch.object(ev, 'read_json', side_effect=fake_read_json):
            contract = ev.producer_contract()
        self.assertTrue(contract['evaluation_aliases_registered'])
        self.assertEqual(contract['source_sha256']['data/evaluation_aliases.json'], real_digest(alias_path))
        for name in ('refinement_protocol.json', 'fit_refinement.py', 'capture_generic_anchors.py',
                     'runs/generic_fit_anchors.json', 'runs/generic_fit_anchors.npz',
                     'data/generic_fit.jsonl', 'data/generic_fit_manifest.json', 'runs/refinement_origin.json'):
            self.assertIn(name, contract['source_sha256'])
        self.assertTrue(contract['validation_preservation_gate_required'])
        # Even adding a registry after a registry-free freeze must be rejected.
        with self.assertRaisesRegex(RuntimeError, 'registry presence changed'):
            ev.verify_contract({'source_sha256': {}, 'data_sha256': {}, 'evaluation_aliases_registered': False})

    def test_registered_competitor_rejects_new_delhi_and_flags_negated_overlap(self):
        (self.root/'data').mkdir()
        ev.atomic_json(self.root/'data'/'evaluation_aliases.json', {
            'schema_version': 1, 'established_before_validation': True,
            'aliases': {'f1': ['Siri']}, 'competitors': {'f1': ['New Delhi']}})
        case = fixture_case()
        case['answers'] = ['Delhi']
        payload = json.dumps([case['record'], case['variant']], sort_keys=True)
        ev.apply_evaluation_aliases([case])
        self.assertEqual(case['evaluation_competitors_added'], ['New Delhi'])
        self.assertEqual(payload, json.dumps([case['record'], case['variant']], sort_keys=True))
        for prediction, expected in [('New Delhi', False), ('Delhi', True), ('Siri', True)]:
            with self.subTest(prediction=prediction):
                detail = ev.score_answer(prediction, case['answers'], case['competitors'])
                self.assertEqual(detail['correct'], expected)
        # Keep the frozen scorer's conservative result and make the need for
        # manual review explicit; do not silently override it after observation.
        detail = ev.score_answer('Delhi, not New Delhi', case['answers'], case['competitors'])
        self.assertFalse(detail['correct'])
        self.assertTrue(detail['needs_review'])
        self.assertIn('gold_alias_negated', detail['flags'])


if __name__ == '__main__':
    unittest.main()
