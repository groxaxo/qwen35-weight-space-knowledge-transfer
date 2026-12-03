from pathlib import Path
import json,hashlib,random,re
R=Path(__file__).resolve().parent
V=R/'source_v3';V4=R/'source_v4';F=R/'source_followup'
def j(p):return json.loads(Path(p).read_text())
def jl(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def out(p,x):
 p=R/p;p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
 return hashlib.sha256(p.read_bytes()).hexdigest()
ids=sorted(j(V/'runs/training_selection.json')['edit_ids'])
source={r['id']:r for r in jl(V/'data/edit_train.jsonl') if r['id'] in ids}
aliases=j(V/'data/evaluation_aliases.json')['aliases']
es={'Moscow':'Moscú','Warsaw':'Varsovia','Venice':'Venecia','Rome':'Roma','Philadelphia':'Filadelfia','Babylon':'Babilonia','Baghdad':'Bagdad','Berlin':'Berlín','Paris':'París','Amsterdam':'Ámsterdam','Aden':'Adén','Boston':'Boston','Beirut':'Beirut','Delhi':'Delhi','Rutherford':'Rutherford','Auckland':'Auckland','Oslo':'Oslo'}
def a_for(id,language):
 a=source[id]['answers'][0]
 return es.get(a,a) if language=='es' else a
def labels(id,language):
 a=aliases[id]
 return list(dict.fromkeys(a+([es.get(t,t) for t in a] if language=='es' else [])))
train=[];train_seen=set()
def add_train(id,prompt,language='en'):
 if prompt in train_seen:return
 train_seen.add(prompt)
 train.append({'fact_id':id,'prompt':prompt,'answer':a_for(id,language),'answers':labels(id,language),'language':language})
for file in ['data/edit_train.jsonl','data/edit_validation.jsonl','data/sealed/edit_test.jsonl']:
 for r in jl(V/file):
  if r['id'] not in ids:continue
  for v in r['variants']:add_train(r['id'],v['completion']['prompt'])
for path in [F/'suite.json',V4/'validation.json',V4/'sealed_test.json']:
 for c in j(path)['cases']:
  if c.get('fact_id') not in ids:continue
  lang='es' if ('spanish' in c['group'] or c['group']=='es') else 'en'
  add_train(c['fact_id'],c['prompt'],lang)
# Additional training views, independent of the new validation/test templates.
for id in ids:
 n=source[id]['subject'];r=source[id]['relation_name']
 if r=='deathplace':
  pairs=[('en',f'City of death: {n}. One place name only.'),('en',f'Give only the location of death for {n}.'),('es',f'Lugar de muerte de {n}: escribe el nombre del lugar.'),('es',f'Dime dónde murió {n}. Sin explicación.')]
 elif r=='birthplace':
  pairs=[('en',f'City of birth: {n}. One place name only.'),('en',f'Give only the location of birth for {n}.'),('es',f'Lugar de nacimiento de {n}: escribe el nombre del lugar.'),('es',f'Dime dónde nació {n}. Sin explicación.')]
 elif r=='capital':
  pairs=[('en',f'Capital city: {n}. One place name only.'),('en',f'Give only the capital for {n}.'),('es',f'Capital de {n}: escribe el nombre de la ciudad.'),('es',f'Dime cuál era o es la capital de {n}. Sin explicación.')]
 else:raise ValueError(r)
 for lang,p in pairs:add_train(id,p,lang)
val=[];test=[]
def add_case(dst,id,group,prompt,answers,fact=None):
 dst.append({'id':id,'group':group,'prompt':prompt,'answers':answers,'fact_id':fact})
for id in ids:
 n=source[id]['subject'];r=source[id]['relation_name']
 if r=='deathplace':
  forms=[
  f'For a historical reference, identify the city in which {n} died. Just the location.',
  f'¿Dónde terminó la vida de {n}? Contesta con la ciudad del fallecimiento.',
  f'What city was the recorded place of death of {n}? Provide only a place name.',
  f'Return one city, no other fields: person {n}; attribute place_of_death.',
  f'Según los datos biográficos, indica la ciudad donde murió {n}. Solo el lugar.']
 elif r=='birthplace':
  forms=[
  f'For a historical reference, identify the city in which {n} was born. Just the location.',
  f'¿Dónde comenzó la vida de {n}? Contesta con la ciudad del nacimiento.',
  f'What city was the recorded place of birth of {n}? Provide only a place name.',
  f'Return one city, no other fields: person {n}; attribute place_of_birth.',
  f'Según los datos biográficos, indica la ciudad donde nació {n}. Solo el lugar.']
 elif r=='capital':
  forms=[
  f'For a historical reference, identify the capital city of {n}. Just the location.',
  f'¿Qué ciudad era o es la sede política principal de {n}? Contesta con la capital.',
  f'What city is historically listed as the capital of {n}? Provide only a place name.',
  f'Return one city, no other fields: territory {n}; attribute capital.',
  f'Según los datos geográficos, indica la ciudad capital de {n}. Solo el lugar.']
 for i,p in enumerate(forms):
  lang='es' if i in (1,4) else 'en'
  add_case(val if i<2 else test,f'{id}/{i}',lang,p,labels(id,lang),id)
# Development-only controls and distinct held-out controls. Fixed expected short answers.
val_controls=[
('What chemical symbol represents iron?',['Fe']),('What is the chemical formula of carbon dioxide?',['CO2','CO₂']),
('Which planet is closest to the Sun?',['Mercury']),('Name the largest ocean on Earth.',['Pacific Ocean','Pacific']),
('What is the SI unit of electric current?',['ampere','amps','amp','A']),('What part of the body is responsible for filtering blood and producing urine?',['kidneys','kidney']),
('Which language is the standard language of SQL relational queries?',['SQL']),('Which file-system command in Unix creates a directory?',['mkdir']),
('What does RAM stand for?',['random access memory']),('What is the chemical symbol for copper?',['Cu']),
('What is the name of the longest side of a right triangle?',['hypotenuse']),('What is the main gas in the atmosphere of Mars?',['carbon dioxide','CO2','CO₂']),
('What is 8 times 13?',['104']),('What is 72 divided by 8?',['9']),
('Find 20 percent of 150.',['30']),('What is the next term of 2, 6, 18, 54?',['162']),
('Python 3: what is the value of len([1,2,3,4])?',['4']),('Python 3: what is the value of 3**3?',['27']),
('Python 3: what is the value of 18//5?',['3']),('Python 3: what is the value of sum([1,2,3])?',['6']),
('Which organ produces insulin?',['pancreas']),('What is the chemical symbol for helium?',['He']),
('Which animal is the largest living mammal?',['blue whale']),('What protocol is commonly used for sending email?',['SMTP','Simple Mail Transfer Protocol'])]
test_controls=[
('What is the chemical symbol of silver?',['Ag']),('Name the largest planet in our solar system.',['Jupiter']),
('What is the SI unit of frequency?',['hertz','Hz']),('What molecule carries hereditary information in most living organisms?',['DNA','deoxyribonucleic acid']),
('Which vitamin is synthesized in human skin under UVB light?',['vitamin D','D','vitamin D3']),
('What is the name of the process by which liquids become gas at their surfaces?',['evaporation']),
('Which gas is necessary for ordinary aerobic respiration?',['oxygen','O2','O₂']),
('What is the chemical formula of ammonia?',['NH3','NH₃']),('Which tissue connects muscle to bone?',['tendon','tendons']),
('What is the default port for HTTP?',['80']),('Which Unix command lists directory contents?',['ls']),
('What does URL stand for?',['uniform resource locator']),('What is the number base of decimal?',['10','ten']),
('Which data structure removes the most recently inserted item first?',['stack']),('Which unit measures electrical potential difference?',['volt','V']),
('Which ocean borders the western coast of South America?',['Pacific Ocean','Pacific']),
('What organ is responsible for gas exchange in humans?',['lungs','lung']),('What is the chemical symbol for zinc?',['Zn']),
('Compute 19 × 6.',['114']),('Compute 128 divided by 16.',['8']),('Compute 25 percent of 84.',['21']),
('Solve 3x - 4 = 11 for x.',['5']),('Give the next term in 4, 12, 36, 108.',['324']),
('Compute the remainder of 89 divided by 7.',['5']),
('Python 3: what is the value of len(set([2,2,3,4]))?',['3']),
('Python 3: what is the value of 10**2?',['100']),
('Python 3: what is the value of list(range(3))[-1]?',['2']),
('Python 3: what is the value of sum(range(1,5))?',['10']),
('Python 3: what is the value of 19 % 6?',['1']),
('Python 3: what is the value of len("kiwi")?',['4'])]
for dst,arr,kind in [(val,val_controls,'val'),(test,test_controls,'test')]:
 for i,(p,a) in enumerate(arr):
  group='python' if p.startswith('Python') else ('math' if p.startswith(('Compute','Solve','Find','Give the next','What is 8','What is 72','What is the next')) else 'facts')
  add_case(dst,kind+'_ctrl_'+str(i),group,p+' Reply with only the answer.',a)
# Anchors: preserve the base model on prior ordinary QA continuations + raw language.
anchors=[]
follow=j(F/'suite.json')['cases']
fp={x['id']:x['output'] for x in j(F/'results.json')['arms']['base_08b']['predictions']}
for x in follow:
 if x.get('fact_id') is None: anchors.append({'prompt':x['prompt'],'continuation':fp[x['id']][:200]})
for split,rf in [('validation.json','validation_results.json'),('sealed_test.json','final_results.json')]:
 b=j(V4/rf)['arms']['base'];pred={x['id']:x['output'] for x in b['predictions']}
 for x in j(V4/split)['cases']:
  if x.get('fact_id') is None: anchors.append({'prompt':x['prompt'],'continuation':pred[x['id']][:200]})
# Previous locality anchors; preserve existing states (no answer needed).
for x in jl(V/'data/locality_anchors.jsonl'):
 for v in x['variants'][:1]:anchors.append({'prompt':v['completion']['prompt'],'continuation':''})
seen=set()
anchors=[x for x in anchors if not (x['prompt'] in seen or seen.add(x['prompt']))]
raw=[{'id':x.get('id',str(i)),'text':x['text']} for i,x in enumerate(jl(V/'data/generic_fit.jsonl'))]
prior={x['prompt'] for x in train}|{x['prompt'] for x in anchors}
assert len(ids)==18 and len(val)==60 and len(test)==84
assert len({x['prompt'] for x in val})==len(val)
assert len({x['prompt'] for x in test})==len(test)
assert not prior&{x['prompt'] for x in val+test}
assert not {x['prompt'] for x in val}&{x['prompt'] for x in test}
hashes={}
for name,x in [('training.json',{'facts':train,'qa_anchors':anchors,'raw_anchors':raw}),('validation.json',{'cases':val}),('sealed_test.json',{'cases':test})]:hashes[name]=out(name,x)
protocol={'method':'V5 WSP-inspired answer-token loss on cached last-layer states; sparse fixed-width MLP units, gradient-based refinement','training_prompts':len(train),'fact_count':len(ids),'qa_anchor_prompts':len(anchors),'raw_anchor_paragraphs':len(raw),'validation_cases':len(val),'sealed_test_cases':len(test),'input_sha256':hashes,'old_trials':'All previously seen wordings are development data; no exact new validation/test prompt overlap. Not independent new facts.','candidate_steps':[100,200,350],'units_per_fact':3,'write_layer':23,'preservation_gate':'strictly more validation edited-fact answers than v3, at least v3 control accuracy and at most 2 individual v3 control losses, perplexity <=1.05 times original base','selection':'highest eligible recall, then preservation, then lower perplexity; if none qualifies only best diagnostic, never promote. Final gate applies same conditions relative to v3 on newly sealed test.','decode':'greedy; thinking off; max 32 tokens; same native chat template per model','scoring':'strict normalized short-answer match for all; no alias-substring credit for hallucinated biography; preserve raw answers'}
out('protocol.json',protocol)
print(json.dumps(protocol,ensure_ascii=False))
