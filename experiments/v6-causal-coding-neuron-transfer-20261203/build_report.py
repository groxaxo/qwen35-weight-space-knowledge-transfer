from pathlib import Path
import json,hashlib,collections,math
R=Path(__file__).resolve().parent;RUN=R/'runs'
def read(p):return json.loads((RUN/p).read_text())
def fmt(x):return f'{x:.4f}'
def main():
 f=read('FINAL_REPORT.json');d=read('dev_summary.json');sel=f['selection'];p=json.loads((R/'protocol.json').read_text());audit=read('integrity_audit.json')
 assert f['complete'] and f['original_hashes_verified'] and audit['data_and_source_model_hashes_verified']
 causal=f['teacher_causal'];a=causal['comparisons']
 lines=['# V6 — Causal Coding Neuron Transfer: measured one-3090 pilot','',
 '**Decision:** '+('Candidate eligible under registered pilot gates; still not production deployment.' if f['promote'] else 'Reject globally enabled coding patch; preserve V5.'),
 '**Teacher-specific neuron advantage demonstrated:** '+str(f['teacher_neuron_advantage_demonstrated'])+'.',
 '', '## Execution and data',
 '- 12700, one physical RTX 3090 GPU 0 per sequential job; existing ai-toolkit environment. Teacher job e30813279ded; student job 0ccaaed141ac.',
 '- Teacher and student BF16, frozen source files; pre-existing V5 patch protected. No new environments or model downloads.',
 f"- Training candidates {p['n_train_candidates']}; teacher verified {read('training_selection.json')['teacher_verified']}; V5-failed teacher-success cohort {read('training_selection.json')['teacher_verified_v5_failed']}; training examples {read('training_selection.json')['training_examples']}.",
 f"- Disjoint source group/function name/lexical filter; {p['n_causal_dev']} causal development tasks, {p['n_selection_dev']} model-selection tasks, {p['n_test']} sealed code tasks. Additional 66 fresh-wording preservation prompts.",
 '- Code is graded with all 10 source tests in network-isolated, resource-limited Python containers. This is a function-level Python benchmark, not SWE-bench Pro.',
 '', '## Teacher localization (all 256 donor units together)',
 '| Arm | Code pass@1 | Sampled solution CE | Copy CE |','|---|---:|---:|---:|']
 for name,v in a.items():lines.append(f"| {name} | {v['pass']}/16 | {fmt(v['code']['ce'])} | {fmt(v['copy']['ce'])} |")
 lines.extend([f"Rescue outputs exact: {causal['rescue']['exact']}/{causal['rescue']['n']}. All registered causal gates: {causal['causal_gate_passed']}. One task regression is weak evidence, not a statistically established coding module. The 128-unit subset was not independently ablated.",
 '','## Alignment and stable sparse writing','| Teacher→student blocks | Input cosine | Output cosine | Selected-neuron activation cosine (256 budget) | Contrast target relative error | Max abs down weight |','|---|---:|---:|---:|---:|---:|'])
 for x in read('alignment_report.json')['records']:
  if x['arm']!='direct256':continue
  lines.append(f"| {x['layer_teacher']}→{x['layer_student']} | {fmt(x['input_map']['holdout_mean_cosine'])} | {fmt(x['output_map']['holdout_mean_cosine'])} | {fmt(x['mean_neuron_activation_cosine_heldout'])} | {fmt(x['heldout_target_relative_error'])} | {fmt(x['value_solver']['max_abs'])} |")
 lines.extend(['Maps were fit on 3984 paired rows, with 1008 held-out calibration rows. Input/output geometry is imperfect; teacher-specific contrast replication error >1 is evidence of poor fidelity, not successful direct state transfer. Stable constrained down weights avoid the previous 1000-fact numerical blowup.',
 '','## Development (prior to sealed access)','| Arm | Coding | Reused V5 preservation | Generic PPL | Sampled teacher-solution CE |','|---|---:|---:|---:|---:|'])
 for n,v in d.items():
  lines.append(f"| {n} | {v['code']['passed']}/{v['code']['total']} | {v['preservation']['correct']}/{v['preservation']['total']} | {fmt(v['preservation']['ppl'])} | {fmt(v['nll']['ce']) if v.get('nll') else '—'} |")
 lines.extend([f"Direct initialization selection: {sel['direct_initialization']} ({sel['budget']} units). Diagnostic candidate frozen before sealed access: {sel['candidate']}. Development-qualified candidates: {sel['dev_eligible']}. The projection gate permits lower teacher-forced CE even without greater executable pass rate; this is not proof of coding improvement.",
 '','## Sealed results — no model tuning after access','| Arm | Code pass@1 | Known V5 facts | Other V5 controls | PPL | Fresh V5 wordings | Fresh locality |','|---|---:|---:|---:|---:|---:|---:|'])
 for n,v in f['counts'].items():
  c=v['code'];s=v['preservation'];z=f['fresh_preservation'][n]
  lines.append(f"| {n} | {c['passed']}/{c['total']} ({c['passed']/c['total']:.1%}) | {s['facts']}/54 | {s['controls']}/30 | {fmt(s['ppl'])} | {z['facts']}/18 | {z['controls']}/48 |")
 lines.extend(['','### Paired comparisons relative to V5','| Arm | Recovered | Regressed | Delta pp | 95% bootstrap CI pp | Exact paired p | Teacher-success/V5-failure recovered |','|---|---:|---:|---:|---|---:|---:|'])
 for n,x in f['paired_vs_v5'].items():
  ci=x['paired_bootstrap_95_ci_pp']
  lines.append(f"| {n} | {x['recoveries']} | {x['regressions']} | {x['delta_pp']:.1f} | [{ci[0]:.1f}, {ci[1]:.1f}] | {x['mcnemar_exact_p']:.4f} | {f['teacher_gap']['recoveries'][n]}/{f['teacher_gap']['n']} |")
 lines.extend(['',f"Projected+refined vs native sparse SFT: {f['projected_vs_native']['delta_pp']:.1f} pp, CI {f['projected_vs_native']['paired_bootstrap_95_ci_pp']}. Projected+refined vs shuffled: {f['projected_vs_shuffle']['delta_pp']:.1f} pp, CI {f['projected_vs_shuffle']['paired_bootstrap_95_ci_pp']}. Neither a likelihood reduction nor an unreplicated score difference alone establishes neuron transfer.",
 '','## Patch integrity','| Patch | Units | Changed entries relative to V5 | Max absolute down weight |','|---|---:|---:|---:|'])
 for n in audit['patch_records']:
  lines.append(f"| {n['name']} | {n['units']} | {n['changed_entries']} | {max(x['down_max_abs'] for x in n['layers']):.6f} |")
 lines.extend(['',f"Protected V5 units: {audit['protected_v5_units']}; original teacher and student files, V5 patch, all frozen data and selected patch hashes verified. No model was overwritten. All scored patches are actual BF16 weight assignments with no active teacher, training hook or retrieval oracle.",
 '', '## Limitations and next revision',
 '- Function-level Python tasks are a narrow capability probe, not real repository repair. A 40-task sealed sample has wide uncertainty. Group/signature/lexical filtering does not establish semantic or pretrained-model decontamination.',
 '- Code-only pass@1 with fixed 256-token cap, fixed 8-example batch policy and AST restrictions; may penalize valid solutions outside the allowlist. No official SWE-bench Pro score.',
 '- Ranking by code-vs-copy activation contrast, not proof that individual neurons implement a transferable algorithm. Causal probe assesses the whole donor group. Input/output maps were fitted on ordinary MLP outputs, not proven to align each neuron contribution.',
 '- Selected 128-unit budget is lower than the planned 1024-unit long-run experiment; direct 256 was evaluated only on development. No larger run is justified if the smaller candidates fail.',
 '- Model outputs and task scores indicate actual execution success, but tests cannot cover all possible behavior. Teacher-forced CE uses known verified dev solutions for diagnostic scoring, not a deployment oracle.',
 '- Preserve V5. Further work should localize successful repair trajectories and more specific functional subspaces, validate causal correspondence before editing, and increase the number of independent executable tasks. Compare matched native and shuffled controls before scaling. The existing V5 factual method remains valid only for its measured selected task.',
 '', '## Evidence',
 'Frozen datasets and protocol, runs/teacher_profile.json, runs/causal_report.json, runs/alignment_report.json, runs/training_selection.json, runs/dev_summary.json, runs/frozen_selection.json, runs/FINAL_REPORT.json, per-arm raw code and test receipts, runs/integrity_audit.json. All prior experiments remain unchanged.',
 f"Teacher runtime: {read('teacher_stage.json')['seconds']:.2f}s. Student runtime: {f['runtime_seconds_student_stage']:.2f}s. Peak allocated student-stage VRAM (includes teacher final): {f['peak_vram_mib']:.1f} MiB."])
 # Summarize parser vs execution failures; retain exact receipts.
 lines.extend(['','## Grader failures (sealed test)','| Arm | Parse/policy rejection | Test failure/runner error | Sandbox timeout |','|---|---:|---:|---:|'])
 for name in f['counts']:
  path='teacher_test.json' if name=='teacher' else name+'_test_code.json'
  a=read(path)['predictions'];fail=[x for x in a if not x['passed']]
  parse=sum('receipt' not in x for x in fail)
  timeout=sum(x.get('receipt',{}).get('error')=='Execution timeout' for x in fail)
  lines.append(f"| {name} | {parse} | {len(fail)-parse-timeout} | {timeout} |")
 replay=read('fresh_replay.json')
 lines.extend(['','## Fresh-process replay',f"Reconstructed compact patches: {replay['results']}. All exact: {replay['all_exact']}. V5 restored in memory: {replay['restored']}. No rejected full checkpoint exported."])
 (R/'RESULTS.md').write_text('\n'.join(lines)+'\n')
 print('\n'.join(lines))
if __name__=='__main__':main()
