from pathlib import Path
import sys,json
P=Path('/example/work/work/qwen35-transfer-v3-20261203')
F=Path('/example/work/work/qwen35-transfer-followup-20261203')
R=Path(__file__).resolve().parent
sys.path.insert(0,str(P))
from common import read_json,atomic_json,digest,jsonl
train=read_json(F/'suite.json')
aliases=read_json(P/'data/evaluation_aliases.json')['aliases']
records={x['id']:x for x in jsonl(P/'data/edit_train.jsonl')}
groups=sorted(read_json(P/'runs/training_selection.json')['edit_ids'])
es={'Moscow':['Moscú'],'Warsaw':['Varsovia'],'Venice':['Venecia'],'Rome':['Roma'],'Philadelphia':['Filadelfia'],'Babylon':['Babilonia'],'Baghdad':['Bagdad'],'Berlin':['Berlín'],'Paris':['París'],'Amsterdam':['Ámsterdam'],'Aden':['Adén']}
def make(kind):
    cases=[]
    def add(id,group,prompt,answers,fact=None):
        cases.append(dict(id=id,group=group,prompt=prompt,answers=answers,fact_id=fact))
    for id in groups:
        row=records[id]; name=row['subject']; rel=row['relation_name']; a=aliases[id]
        az=list(dict.fromkeys(a+[t for alias in a for t in es.get(alias,[])]))
        if rel=='deathplace':
            prompt={
                'val_en':f'In historical biographical records, what is the municipality where {name} died? Name the city only.',
                'val_es':f'Para una ficha biográfica: ¿qué ciudad se registra como lugar de fallecimiento de {name}?',
                'test_en1':f'For a historical database, enter the city where {name} passed away. Return only the place name.',
                'test_en2':f'Fill in the missing place: subject={name}; field=death_city; value=',
                'test_es':f'En una enciclopedia sobre {name}, ¿qué localidad figura como su lugar de defunción? Solo una ciudad.'}
        elif rel=='birthplace':
            prompt={
                'val_en':f'In historical biographical records, what is the municipality where {name} was born? Name the city only.',
                'val_es':f'Para una ficha biográfica: ¿qué ciudad se registra como lugar de nacimiento de {name}?',
                'test_en1':f'For a historical database, enter the city where {name} was born. Return only the place name.',
                'test_en2':f'Fill in the missing place: subject={name}; field=birth_city; value=',
                'test_es':f'En una enciclopedia sobre {name}, ¿qué localidad figura como su lugar de nacimiento? Solo una ciudad.'}
        elif rel=='capital':
            prompt={
                'val_en':f'In historical geography, which municipality was or is the capital for {name}? Only a city name.',
                'val_es':f'En un atlas histórico, ¿qué ciudad aparece como capital de {name}?',
                'test_en1':f'For a historical geographic database, record the capital city associated with {name}.',
                'test_en2':f'Fill in the missing place: territory={name}; field=capital_city; value=',
                'test_es':f'En una enciclopedia geográfica sobre {name}, ¿qué ciudad figura como su capital? Solo una ciudad.'}
        else:raise RuntimeError(rel)
        keys=['val_en','val_es'] if kind=='validation' else ['test_en1','test_en2','test_es']
        for k in keys:add(f'{id}/{k}',('es' if k.endswith('es') else 'en'),prompt[k],az if k.endswith('es') else a,id)
    if kind=='validation':
        # Real previously unseen preservation prompts, no label rewriting.
        control_cases=[c for c in train['cases'] if c['fact_id'] is None]
        for c in control_cases:add(c['id'],'preservation_'+c['group'],c['prompt'],c['answers'])
    else:
        controls=[
           ('a','What is the chemical formula for table salt?','NaCl'),
           ('b','Which city is the capital of Iceland?','Reykjavik'),
           ('c','What is the SI unit of electrical resistance?','ohm'),
           ('d','What does CPU stand for?','central processing unit'),
           ('e','What does GPS stand for?','global positioning system'),
           ('f','How many bits are in a standard byte?','8'),
           ('g','What planet is eighth from the Sun?','Neptune'),
           ('h','What is the natural satellite of Earth called?','Moon'),
           ('i','Which planet has the Great Red Spot?','Jupiter'),
           ('j','What is the principal component of ordinary table sugar?','sucrose'),
           ('k','What is the chemical formula of methane?','CH4'),
           ('l','What is the symbol of the chemical element potassium?','K'),
           ('m','Which number is represented by binary 1010?','10'),
           ('n','Which programming language was created by Guido van Rossum?','Python'),
           ('o','What is the Unix tool commonly used to search text with regular expressions?','grep'),
           ('p','How many minutes are in two hours?','120'),
           ('q','Which part of the cell contains most genomic DNA in humans?','nucleus'),
           ('r','Which ocean lies between South America and Africa?','Atlantic Ocean'),
           ('s','What is the symbol for the element gold?','Au'),
           ('t','Which planet is known for its prominent rings?','Saturn'),
           ('u','In networking, what does HTTPS stand for?','Hypertext Transfer Protocol Secure'),
           ('v','What is the SI unit of force?','newton'),
           ('w','Which organ pumps blood through the human body?','heart'),
           ('x','Which programming language uses the keyword lambda to create anonymous functions and includes a standard module named itertools?','Python')
        ]
        for id,q,a in controls:add('control_'+id,'preservation_facts',q+' Answer with only the requested name or term.',[a])
        more=[
          ('m1','What is 23 multiplied by 7?','161'),
          ('m2','Calculate (150 - 45) divided by 7.','15'),
          ('m3','Find the next number in 5, 10, 20, 40, ...','80'),
          ('m4','If a rectangle has width 11 and height 4, what is its area?','44'),
          ('m5','What is the integer square root of 144?','12'),
          ('m6','What is 48 plus 37?','85'),
          ('m7','What is the remainder when 55 is divided by 6?','1'),
          ('m8','A packet contains 6 pencils. How many pencils are in 8 packets?','48')
        ]
        for id,q,a in more:add(id,'preservation_math',q+' Answer only with the final number.',[a])
        codes=[
          ('c1','sum(range(5))','10'),('c2','len("cloud")','5'),
          ('c3','2**5','32'),('c4','sorted([3,1,2])[0]','1'),
          ('c5','len([n for n in range(9) if n%2==0])','5'),
          ('c6','9%4','1')]
        for id,e,a in codes:add(id,'preservation_python','In Python 3, evaluate '+e+'. Output only its value.',[a])
    return cases
a=make('validation');b=make('test')
existing={c['prompt'] for c in train['cases']}
for name,items in [('validation',a),('test',b)]:
    kind_for_assert=name
    assert not any(x['prompt'] in existing for x in items if x['fact_id'] is not None or kind_for_assert=='test')
    assert len(set(x['prompt'] for x in items))==len(items)
assert not {x['prompt'] for x in a}&{x['prompt'] for x in b}
manifest={'experiment':'v4 prompt-generalization trial','previous_suite':digest(F/'suite.json'),'old_test':digest(P/'runs/test_results.json'),'selected_fact_ids':groups,'fixed_without_candidate_predictions':True,'validation_size':len(a),'test_size':len(b),'no_exact_overlap':True}
atomic_json(R/'manifest.json',manifest)
atomic_json(R/'validation.json',{'cases':a,'stage':'development','manifest_sha256':digest(R/'manifest.json')})
atomic_json(R/'sealed_test.json',{'cases':b,'stage':'sealed_after_selection','manifest_sha256':digest(R/'manifest.json')})
print(json.dumps({'manifest':digest(R/'manifest.json'),'validation':len(a),'test':len(b),'previous_98':len(train['cases'])}))
