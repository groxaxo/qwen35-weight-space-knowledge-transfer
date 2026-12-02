#!/usr/bin/env python3
"""Generate RESULTS.md only from completed, hash-consistent experiment receipts.

This program never opens sealed datasets, imports a model, or changes a score.
It requires completed final test, checkpoint replay, and independent audit.
Optional full-model and postflight receipts are reported only when present.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import tempfile
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parent
GROUPS = ('edit', 'locality', 'same_subject_control')
GROUP_NAMES = {'edit': 'Written facts, withheld phrasings',
               'locality': 'Unrelated held-out questions',
               'same_subject_control': 'Reused same-subject development controls'}
ARM_NAMES = {'base': 'Original 0.8B', 'selected': 'Selected edited 0.8B',
             'native_matched': 'Matched native control', 'shuffled': 'Shuffled-value control'}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as stream:
        stream.write(text)
        stream.flush(); os.fsync(stream.fileno())
        temporary = stream.name
    os.replace(temporary, path)


def cell(value):
    if value is None:
        return '—'
    return html.escape(str(value), quote=False).replace('\\', '\\\\').replace('|', '\\|').replace('\r', '').replace('\n', ' / ')


def table(headers, rows):
    lines = ['| ' + ' | '.join(cell(x) for x in headers) + ' |',
             '| ' + ' | '.join('---' for _ in headers) + ' |']
    lines.extend('| ' + ' | '.join(cell(x) for x in row) + ' |' for row in rows)
    return '\n'.join(lines)


def number(value, digits=6):
    if value is None:
        return 'not measured'
    require(math.isfinite(float(value)), 'Cannot report a nonfinite measurement')
    return f'{float(value):.{digits}f}'


def fraction(metric):
    count, total = int(metric['correct']), int(metric['total'])
    return f'{count}/{total} ({100 * count / total:.1f}%)' if total else '0/0'


def status(value):
    return 'passed' if value is True else 'failed' if value is False else 'not recorded'


def ordered_arms(mapping):
    preferred = [name for name in ('base', 'selected', 'native_matched', 'shuffled') if name in mapping]
    return preferred + sorted(set(mapping) - set(preferred))


def load_inputs(root):
    # These are the first files read. No partial-run report is permitted.
    required = ('runs/test_results.json', 'runs/export_replay.json', 'runs/independent_audit.json')
    values = {name: read_json(root / name) for name in required}
    for name, value in values.items():
        require(value.get('complete') is True, f'Report waits for completion: {name}')
    test, replay, audit = (values[name] for name in required)
    require(audit.get('checks_passed') is True, 'Independent bookkeeping audit did not pass')
    require(audit['audit_source_sha256'] == digest(root / 'audit_results.py'), 'Independent audit program changed after its receipt')
    for name, expected in audit['input_sha256'].items():
        # The audit receipt's input list contains reports, code, and unsealed aliases.
        require('/sealed/' not in '/' + name, 'Report must not open sealed datasets')
        require(digest(root / name) == expected, f'An audited input changed: {name}')
    extra = ('runs/selection.json', 'runs/validation_results.json', 'runs/export.json',
             'runs/promotion.json', 'runs/oracle_results.json', 'experiment.json',
             'refinement_protocol.json', 'preservation_protocol.json')
    values.update({name: read_json(root / name) for name in extra})
    selection = values['runs/selection.json']; exported = values['runs/export.json']
    validation = values['runs/validation_results.json']
    selection_sha = digest(root / 'runs/selection.json')
    for name in ('runs/selection.json', 'runs/validation_results.json', 'runs/export.json', 'runs/promotion.json'):
        require(values[name].get('complete') is True, f'Incomplete report dependency: {name}')
    require(test['selection_sha256'] == replay['selection_sha256'] == exported['selection_sha256'] == selection_sha,
            'Final test, replay and export refer to different selections')
    require(replay['test_results_sha256'] == digest(root / 'runs/test_results.json'), 'Replay report identity changed')
    require(replay['export_sha256'] == digest(root / 'runs/export.json'), 'Replay export identity changed')
    require(selection['validation_results_sha256'] == digest(root / 'runs/validation_results.json'),
            'Frozen validation report identity changed')
    require(audit['metrics'] == test['metrics'], 'Audited final counts differ from final report')
    require(audit['selected_candidate_id'] == selection['selected_candidate_id'], 'Audited candidate differs')
    require(audit['replay']['matches'] == replay['matches'] and audit['replay']['total'] == replay['case_count'],
            'Replay counts differ from independent audit')
    require(audit['promotion_checks'] == test['promotion_checks'], 'Promotion checks differ')
    require(audit['registered_scope_gate_passed'] == values['runs/promotion.json']['promote_for_this_registered_factual_scope'],
            'Scope verdict differs from promotion receipt')
    require(len(audit['fact_results']) == audit['selected_fact_count'], 'Fact table count differs')
    require(sum(row['total'] for row in audit['fact_results']) == audit['case_counts']['edit'],
            'Fact table does not account for edit questions')
    optional = ('runs/full_export.json', 'runs/full_export_replay.json', 'runs/postflight.json',
                'runs/refinement_baseline_equivalence.json', 'runs/generic_fit_anchors.json',
                'runs/refinement_origin.json', 'runs/manual_review.json')
    for name in optional:
        if (root / name).exists():
            values[name] = read_json(root / name)
    manual = values.get('runs/manual_review.json')
    if manual and manual.get('complete'):
        require(manual['test_results_sha256'] == digest(root / 'runs/test_results.json'), 'Semantic review refers to another final result')
        require(manual.get('primary_scores_changed') is False, 'Semantic review changed the registered scores')
    for name in ('runs/full_export.json', 'runs/full_export_replay.json'):
        if name in values and values[name].get('complete'):
            require(values[name]['selection_sha256'] == selection_sha, 'Optional full export belongs to another selection')
    if values.get('runs/full_export_replay.json', {}).get('complete'):
        full_replay = values['runs/full_export_replay.json']
        require(full_replay['test_results_sha256'] == digest(root / 'runs/test_results.json'), 'Full replay tested another result')
        require(full_replay['full_export_sha256'] == digest(root / 'runs/full_export.json'), 'Full replay export identity changed')
    prior_path = Path(values['refinement_protocol.json']['previous_experiment']) / 'runs/validation_results.json'
    if prior_path.exists():
        prior = read_json(prior_path)
        require(prior.get('complete') is True, 'Prior validation record is incomplete')
        values['prior_validation'] = prior
        values['prior_validation_path'] = str(prior_path)
    return values


def build_markdown(root, values):
    test = values['runs/test_results.json']; replay = values['runs/export_replay.json']
    audit = values['runs/independent_audit.json']; validation = values['runs/validation_results.json']
    selection = values['runs/selection.json']; exported = values['runs/export.json']
    config = values['experiment.json']; protocol = values['refinement_protocol.json']
    oracle = values['runs/oracle_results.json']; selected = selection['selected']
    metrics = audit['metrics']; source = audit['source_evidence']
    facts = audit['selected_fact_count']; edits = audit['case_counts']['edit']
    all_cases = audit['case_count']; fact_totals = {row['total'] for row in audit['fact_results']}
    phrasings = next(iter(fact_totals)) if len(fact_totals) == 1 else None
    now = datetime.now(timezone.utc)
    parts = ['# Qwen3.5 4B → 0.8B: revised weight-writing experiment',
             f"Generated {now.astimezone(ZoneInfo('Pacific/Auckland')).strftime('%Y-%m-%d %H:%M:%S %Z')} from completed experiment receipts."]
    passed = audit['registered_scope_gate_passed']
    parts += ['## Verdict',
              ('**The selected checkpoint passed the registered factual-scope gate and exact serialization replay.**'
               if passed else '**The selected checkpoint did not pass the complete registered factual-scope gate.**'),
              f"The original 0.8B student answered **{fraction(metrics['base']['edit'])}** of the withheld edit questions correctly; "
              f"the selected edited student answered **{fraction(metrics['selected']['edit'])}**. "
              f"The selected model recovered {metrics['selected']['edit']['recovered']} previously incorrect question answers "
              f"and lost {metrics['selected']['edit']['regressed']} previously correct ones."]
    if phrasings is not None:
        parts.append(f"**{facts} facts × {phrasings} withheld phrasings = {edits} edit questions.** "
                     f"Those are {facts} factual associations, not {edits} independent facts. "
                     "The facts were selected for a demonstrated recall gap; this is not a random sample of general knowledge.")
    else:
        parts.append(f"There are {edits} withheld edit questions about {facts} selected facts. Phrasings of one fact are correlated.")
    parts.append('This result measures recall of the written associations under new phrasings. It does not establish compression of the teacher’s whole knowledge, preservation of every capability, or a percentage of all knowledge transferred.')
    parts += ['## Model roles and inference conditions',
              table(('Role', 'Official checkpoint', 'Use in this experiment'), [
                  ('Teacher', 'Qwen/Qwen3.5-4B', 'Screen candidates: both training eligibility answers must be correct under the registered scorer.'),
                  ('Student', 'Qwen/Qwen3.5-0.8B', 'Original baseline and the model whose existing MLP weights are edited.'),
                  ('Reference truth', 'Source-audited factual labels and registered aliases', 'Resolve teacher errors and historical/geographic ambiguity before validation.')]),
              f"Teacher revision: `{config['teacher_revision']}`. Student revision: `{config['student_revision']}`.",
              table(('Final-test condition', 'Recorded value'), [
                  ('Teacher loaded during student testing', test.get('teacher_loaded')),
                  ('Reference-fact context supplied during testing', test.get('reference_context_used')),
                  ('Runtime intervention hooks used during testing', test.get('runtime_hooks_used')),
                  ('Sampling enabled', test['contract']['generation']['do_sample']),
                  ('Thinking enabled', test['contract']['generation']['enable_thinking']),
                  ('Selected candidate', selected['id']),
                  ('Write layer, zero based', selected['layer']),
                  ('Target dose before solving', selected['dose']),
                  ('Anchor policy', selected.get('anchor_policy', 'original guards')),
                  ('Units written', selected.get('diagnostics', {}).get('units_written', 'see selected candidate receipt'))])]
    if selected.get('anchor_policy') == 'existing':
        parts.append('The selected candidate uses the existing preservation anchors. The additional raw-text anchor branch was evaluated but was not selected. Any observed final gain belongs to this existing-anchor candidate; this outcome does not establish that augmented anchors improved the chosen model.')
    elif selected.get('anchor_policy') == 'augmented':
        parts.append('The selected candidate includes the additional raw-text anchor bank. The validation grid contains existing-anchor comparisons at the registered doses; the final result belongs to this complete selected configuration, including its dose and rewritten units.')

    parts += ['## Method provenance and causal checks',
              f"The tested pipeline combined a Plato-style affine representation alignment with a Weight-Space Programming writer. "
              f"The recorded count of eligible Plato fact/layer pairs was **{source['plato_eligible_fact_pair_count']}**; "
              f"Plato contribution to selected oracle configurations was **{source['plato_contributes_to_selected_configs']}**. "
              f"The final selected mode is **{source['selected_mode']}**.",
              source['teacher_role'], source['native_value_source'], source['interpretation'],
              "The writer fits fact-specific keys in actual student MLP inputs, chooses low-impact existing units, and solves new value columns while compensating for those units’ original output. The dose scales the desired factual residual before the solve. Gate/up values are rounded to BF16 before the value fit, and final generated answers use the actual BF16 network.",
              f"The activation-only training baseline was {oracle['baseline_training_correct']}/{oracle['total']}. "
              "The table below contains training intervention diagnostics; these are not standalone-checkpoint or held-out accuracy results.",
              table(('Layer, zero based', 'Dose', 'Correct training prompts'),
                    [(row['layer'], row['dose'], f"{row['correct']}/{row['total']}")
                     for row in oracle['native_oracle_summary']])]
    if source['plato_eligible_fact_pair_count'] == 0 and not source['plato_contributes_to_selected_configs']:
        parts.append('Accordingly, this run provides no successful direct teacher-hidden-state transfer result from the Plato branch. Any final gain must be attributed to the selected native student-space factual-writing procedure, with the teacher serving as an eligibility screen.')

    parts += ['## Development history: v2 failure and pretest v3 refinement',
              'The first revised development round was preserved as v2. Its final test was left unopened when the generic-language preservation problem was identified.',
              protocol['reason']]
    prior = values.get('prior_validation')
    if prior is not None and prior.get('preservation'):
        preservation = prior['preservation']
        parts += [f"The v2 validation perplexity ratio was **{number(preservation['perplexity_ratio'])}** "
                  f"({(preservation['perplexity_ratio'] - 1) * 100:+.4f}%). "
                  f"Perplexity changed from {number(preservation['base']['perplexity'])} to "
                  f"{number(preservation['selected']['perplexity'])}. "
                  f"This exceeds the v3 preservation limit of {number(protocol['maximum_validation_perplexity_ratio'], 2)}."]
    else:
        match = re.search(r'perplexity rose by ([0-9.]+) percent', protocol['reason'])
        if match:
            ratio = 1 + float(match.group(1)) / 100
            parts.append(f"The recorded pre-refinement reason implies a v2 validation perplexity ratio of **{number(ratio)}**. "
                         "The full prior validation file is not present at the configured prior-experiment path in this report environment.")
    parts += [f"Before opening the final test, the separate v3 protocol fixed layer {protocol['write_layer']}, "
              f"key ridge {protocol['key_ridge']}, gate scale {protocol['gate_alpha']}, and {protocol['units_per_fact']} unit per fact. "
              f"It compares {', '.join(protocol['anchor_policies'])} anchors at doses "
              f"{', '.join(str(x) for x in protocol['doses'])}.",
              f"The additional fitting bank contains {protocol['generic_fit_paragraphs']} raw-text training paragraphs from separate articles, "
              f"with at most {protocol['generic_fit_max_tokens']} tokens each and {protocol['generic_fit_max_rows']} retained MLP input rows. "
              "Both held-out article-name lists were excluded using the precommitted metadata, without inspecting sealed paragraph content. "
              "The factual cohort, labels, captured targets, and original sealed test were retained.",
              protocol['anchor_normalization'],
              'This is an adaptive second development round. Validation scores guided it and are not independent final evidence. The final test is used only after the v3 selection and its code/data/weight commitments are frozen.']
    equivalence = values.get('runs/refinement_baseline_equivalence.json')
    if equivalence and equivalence.get('complete'):
        if equivalence.get('existing_anchor_dose1_3_identical_to_v2') is True:
            parts.append(f"The ablation baseline was verified: `{equivalence['current_candidate']}` and "
                         f"`{equivalence['previous_candidate']}` have identical unit indices and gate/up/down edit values. "
                         f"Their shared memory SHA-256 is `{equivalence['memory_sha256']}`. "
                         "This is an edit-value identity check, not merely equal scores.")
        else:
            parts.append('The baseline-equivalence receipt did not establish identity with the v2 edit; consult the receipt before interpreting the anchor ablation.')
    else:
        parts.append('No completed baseline-equivalence receipt is available in this report environment.')

    parts += ['## Validation grid and zero-dose diagnostics',
              f"Original-student validation recall: {fraction(validation['baseline']['metrics']['edit'])}. "
              f"The grid evaluated {len(validation['candidates'])} selectable candidates and "
              f"{len(validation.get('diagnostic_candidates', []))} diagnostics. "
              "A candidate must improve factual recall, cause zero individual locality/control regressions, and satisfy the generic validation perplexity limit."]
    validation_rows = []
    for report in validation['candidates']:
        spec = report['candidate']; measured = report.get('preservation'); score = report['metrics']
        validation_rows.append((spec['id'], spec.get('anchor_policy'), spec['dose'], fraction(score['edit']),
                                score['locality']['regressed'], score['same_subject_control']['regressed'],
                                number(measured['perplexity_ratio']) if measured else 'not measured: factual/locality gate failed',
                                report['selection_eligible'], spec['id'] == selection['selected_candidate_id']))
    parts.append(table(('Candidate', 'Anchors', 'Dose', 'Edit correct', 'Locality losses', 'Control losses',
                        'Validation PPL ratio', 'Eligible', 'Selected'), validation_rows))
    diagnostics = validation.get('diagnostic_candidates', [])
    if diagnostics:
        parts += ['Zero dose still replaces units and approximately restores their previous computation. It is therefore a replacement-damage diagnostic, not necessarily the unchanged original model. These candidates cannot win and receive no factual validation ranking.',
                  table(('Diagnostic', 'Anchors', 'Dose', 'Base PPL', 'Diagnostic PPL', 'PPL ratio', 'Eligible'),
                        [(row['candidate']['id'], row['candidate'].get('anchor_policy'), row['candidate']['dose'],
                          number(row['preservation']['base']['perplexity']), number(row['preservation']['selected']['perplexity']),
                          number(row['preservation']['perplexity_ratio']), row['selection_eligible']) for row in diagnostics])]
    parts.append('Perplexity was not measured for a selectable candidate that already failed the factual/locality eligibility gate. This is an explicit early rejection, not a missing preservation success.')

    parts += ['## Frozen final test: every arm and preservation group',
              f"Each distinct-weight arm was evaluated on {all_cases} questions: {edits} edit phrasings, "
              f"{audit['case_counts']['locality']} unrelated questions, and "
              f"{audit['case_counts']['same_subject_control']} reused same-subject controls. "
              "Recovered/lost counts compare the same question with the original student. A changed answer can remain correct or remain incorrect."]
    final_rows = []
    for arm in ordered_arms(metrics):
        for group in GROUPS:
            entry = metrics[arm][group]
            final_rows.append((ARM_NAMES.get(arm, arm), GROUP_NAMES[group], fraction(entry),
                               entry['recovered'], entry['regressed'], entry['output_changed']))
    parts.append(table(('Arm', 'Question group', 'Correct', 'Recovered', 'Lost', 'Output changed'), final_rows))
    control_kinds = Counter(row.get('control_kind') or 'unspecified'
                            for row in test['arms']['selected']['predictions']
                            if row['group'] == 'same_subject_control')
    parts += [table(('Reused control type', 'Count'), sorted(control_kinds.items())),
              'Spelling-only checks do not measure preservation of another factual association. These controls were also used during development and are not an independent final preservation set.']
    for arm, record in test['arms'].items():
        if record.get('identical_weights_to'):
            parts.append(f"`{arm}` has identical actual weights to `{record['identical_weights_to']}`; its outputs were reused. "
                         "It is not an independent model evaluation or evidence of an additional mechanism.")
    parts += ['The shuffled-value control retains the same keys/unit positions while changing which fact-associated values they retrieve. It checks that the learned association matters; it does not by itself establish a benefit from teacher hidden states.',
              table(('Registered final check', 'Outcome'),
                    [(name.replace('_', ' '), status(value)) for name, value in audit['promotion_checks'].items()])]

    parts += ['## Per-fact held-out recall',
              'Each cell is the number of correct withheld phrasings for one factual association. The same subject can have other knowledge that this table does not test.']
    arms = ordered_arms(metrics)
    parts.append(table(('Fact ID', 'Subject', *[ARM_NAMES.get(arm, arm) for arm in arms], 'Selected gain'),
                       [(row['fact_id'], row['subject'],
                         *[f"{row['correct_by_arm'][arm]}/{row['total']}" for arm in arms], f"{row['gain']:+d}")
                        for row in audit['fact_results']]))
    robust = audit['exploratory_statistics']['all_three_correct_fact_level_mcnemar']
    parts.append(f"Facts with every withheld phrasing correct: {robust['base_all_three_correct']}/{facts} originally and "
                 f"{robust['selected_all_three_correct']}/{facts} after editing. "
                 f"{len(audit['improved_fact_ids'])} facts improved in correct-phrasing count, "
                 f"{len(audit['worsened_fact_ids'])} worsened, and {len(audit['unchanged_fact_ids'])} were unchanged. "
                 f"{len(audit['full_recoveries_from_zero_to_three'])} facts changed from zero correct phrasings to all three.")
    parts.append(audit['exploratory_statistics']['interpretation'])

    parts += ['## Individual regressions',
              'The unrelated final gate uses no net loss and can therefore pass despite individual mistakes. Every individual loss is shown here, including losses in control arms. These answers retain the frozen scorer’s classifications.']
    baseline = {row['case_id']: row for row in test['arms']['base']['predictions']}
    for arm in ordered_arms(test['arms']):
        if arm == 'base':
            continue
        record = test['arms'][arm]
        losses = [row for row in record['predictions'] if baseline[row['case_id']]['correct'] and not row['correct']]
        parts.append(f"### {ARM_NAMES.get(arm, arm)}: {len(losses)} individual losses")
        if record.get('identical_weights_to'):
            parts.append(f"The loss list is identical to `{record['identical_weights_to']}` because the actual weights and outputs are identical.")
        elif losses:
            parts.append(table(('Case', 'Group', 'Subject', 'Original answer', 'Edited/control answer', 'Registered acceptable answers'),
                               [(row['case_id'], row['group'], row['subject'], baseline[row['case_id']]['prediction'],
                                 row['prediction'], '; '.join(row['answers'])) for row in losses]))
        else:
            parts.append('No previously correct final-test answer became incorrect in this arm.')

    preservation = test['preservation']
    parts += ['## Generic-language preservation',
              'The registered probe uses raw text without a chat template. Mean negative log-likelihood is weighted by the actual number of predicted tokens. These paragraphs are a small preservation probe, not the full WikiText benchmark.',
              table(('Arm', 'Paragraphs', 'Predicted tokens', 'Mean NLL, nats/token', 'Perplexity'),
                    [(ARM_NAMES[arm], preservation[arm]['paragraphs'], preservation[arm]['tokens'],
                      number(preservation[arm]['mean_nll'], 9), number(preservation[arm]['perplexity'], 9))
                     for arm in ('base', 'selected')]),
              f"Selected/base perplexity ratio: **{number(preservation['perplexity_ratio'], 9)}** "
              f"({(preservation['perplexity_ratio'] - 1) * 100:+.4f}%). "
              f"Registered maximum: {number(preservation['maximum_ratio'], 2)}. "
              f"Preservation check: **{status(preservation['passes_preservation_gate'])}**.",
              'This finite text probe cannot establish preservation of reasoning, coding, multilingual behavior, long-context behavior, or image/video capabilities.']

    parts += ['## Serialization and ordinary inference',
              f"The text checkpoint is saved at `{exported['path']}`. "
              f"The export verified {exported['serialized_tensors']} serialized tensors; "
              f"all-tensor exactness was recorded as `{exported['all_tensors_exact']}`.",
              f"A fresh process loaded the complete checkpoint and reproduced **{replay['matches']}/{replay['case_count']}** "
              f"frozen selected-model outputs and scores exactly. All-identical result: `{replay['all_predictions_identical']}`. "
              "This checks persistence and reproducibility on the same test; it is not a second independent accuracy test."]
    full = values.get('runs/full_export.json'); full_replay = values.get('runs/full_export_replay.json')
    if full and full.get('complete'):
        parts.append(f"The optional official-format checkpoint is saved at `{full['path']}` using "
                     f"`{full['architecture']}`. It verified {full['tensor_count']} serialized tensors, "
                     f"with {full['edited_tensor_count']} edited matrices and {full['vision_tensor_count']} preserved vision tensors. "
                     f"All untouched tensor bytes exact: `{full['all_untouched_tensors_exact']}`; original configuration/tokenizer/index preserved: "
                     f"`{full['original_config_tokenizer_and_index_preserved']}`.")
        if full_replay and full_replay.get('complete'):
            parts.append(f"Fresh full-class text replay reproduced **{full_replay['matches']}/{full_replay['case_count']}** "
                         f"frozen outputs and scores; all identical: `{full_replay['all_predictions_identical']}`.")
        else:
            parts.append('The optional full-class replay has not completed; full-class text equivalence is not established.')
        parts.append('Preserved vision weights are a byte-preservation result. Image/video task accuracy has not been tested, and the changed language decoder can affect multimodal behavior.')
    else:
        parts.append('No completed optional official-format full-model export is included in this report.')

    parts += ['## Audit status and limits',
              audit['audit_kind'],
              f"Independent bookkeeping audit passed: `{audit['checks_passed']}`. "
              f"The semantic review queue contains {len(audit['manual_review_queue'])} newly correct or flagged answers. "
              f"At its completion, the automated audit recorded: {audit['manual_review_status']}",
              'The bookkeeping audit independently recomputes counts, paired changes, case identity, hashes, and registered scores. It preserves the scoring labels; it does not substitute for semantic/source review of answers.',
              '\n'.join('- ' + item for item in audit['limitations'])]
    if 'runs/manual_review.json' in values:
        manual = values['runs/manual_review.json']
        parts.append(f"The subsequent semantic review is complete: **{manual['reviewed_case_count']} cases / {manual['reviewed_response_count']} responses**. "
                     f"Review type: {manual['review_type']}. Primary scores changed: `{manual['primary_scores_changed']}`. "
                     "Its exact prompts, per-case judgments and source URLs are retained in `runs/manual_review.json`.")
        for finding in manual.get('review_findings', []):
            parts.append(finding['finding'] + (' ' + finding['qualification'] if finding.get('qualification') else ''))

    parts += ['## Machine, original models, and service restoration']
    postflight = values.get('runs/postflight.json')
    if postflight and postflight.get('complete'):
        parts += [f"Measured postflight time: {postflight.get('verified_at_nzdt', postflight.get('verified_at_utc'))}.",
                  table(('Postflight check', 'Recorded result'), [
                      ('Original model files unchanged', postflight.get('base_models_unchanged')),
                      ('All original services restored', postflight.get('all_original_services_restored')),
                      ('No experiment GPU processes remain', postflight.get('no_experiment_gpu_processes')),
                      ('Production service deployed', postflight.get('production_service_deployed'))]),
                  table(('Service', 'Active state', 'Substate', 'HTTP status', 'Healthy'),
                        [(unit, row.get('active_state'), row.get('sub_state'), row.get('http_status'), row.get('healthy'))
                         for unit, row in postflight.get('service_restoration', {}).items()])]
        gpu = postflight.get('gpu', {})
        parts.append(f"GPU: {gpu.get('name', 'not recorded')}; measured used/free memory "
                     f"{gpu.get('memory_used_mib', 'not recorded')}/{gpu.get('memory_free_mib', 'not recorded')} MiB. "
                     "Per-file expected/actual model hashes and service health URLs are retained in `runs/postflight.json`.")
    else:
        parts.append('No completed postflight receipt is available. This report therefore makes no completed-restoration or original-file-integrity claim beyond the individual experiment/export receipts.')

    parts += ['## Exact artifact paths',
              table(('Artifact', 'Absolute path'), [
                  ('Experiment directory', str(root)),
                  ('Selected text checkpoint', exported['path']),
                  ('Selected sparse memory', str(root / selected['artifact'])),
                  ('Frozen selection', str(root / 'runs/selection.json')),
                  ('Final predictions and metrics', str(root / 'runs/test_results.json')),
                  ('Independent audit and semantic-review queue', str(root / 'runs/independent_audit.json')),
                  ('Text export replay', str(root / 'runs/export_replay.json')),
                  ('Method description', str(root / 'METHOD_REVISED.md')),
                  ('This report', str(root / 'RESULTS.md'))]
                  + ([('Official-format full checkpoint', full['path'])] if full and full.get('complete') else [])),
              'Original teacher and student model directories remain the sources named in `experiment.json`. An exported checkpoint is an experimental artifact; service deployment is reported separately in the postflight receipt.']

    parts += ['## Primary sources',
              '\n'.join([
                  '- [Plato’s Key — Stanford Hazy Research](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key): affine model-state alignment and intervention method.',
                  '- [Weight-Space Programming Writes In-Context Learning and Matches Fine-Tuning in Language Models](https://arxiv.org/html/2611.26841v2): contextual residual targets and weight-writing method.',
                  '- [Official WSP study implementation](https://github.com/y3nk0/weight-space-programming-study).',
                  '- [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/): earlier methodological motivation.',
                  '- [Official Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B).',
                  '- [Official Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B).',
                  '- [ROME / CounterFact](https://rome.baulab.info/): original factual records; this experiment uses source-audited true targets.',
                  '- [Official Salesforce WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext): separately sampled fitting, development and final preservation paragraphs.'
              ]),
              'The experiment adapts these methods to selected factual writes in this Qwen pair. It is not a reproduction of the papers’ full benchmarks, compute budgets, or claimed general results. Experimental claims in this report come from the recorded local receipts, not from the papers.']
    return '\n\n'.join(parts).rstrip() + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    values = load_inputs(root)
    report = build_markdown(root, values)
    output = root / 'RESULTS.md'
    atomic_text(output, report)
    inputs = {name: digest(root / name) for name in values if name.endswith('.json') and (root / name).is_file()}
    if 'prior_validation_path' in values:
        inputs[values['prior_validation_path']] = digest(Path(values['prior_validation_path']))
    receipt = {'complete': True, 'report_path': str(output), 'report_sha256': digest(output),
               'generator_sha256': digest(Path(__file__)), 'input_sha256': inputs,
               'generated_at_utc': datetime.now(timezone.utc).isoformat(),
               'no_model_execution': True, 'sealed_datasets_opened': False,
               'scores_changed': False,
               'registered_scope_gate_passed': values['runs/independent_audit.json']['registered_scope_gate_passed']}
    atomic_text(root / 'runs/results_report.json', json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({'report': str(output), 'complete': True,
                      'registered_scope_gate_passed': receipt['registered_scope_gate_passed']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
