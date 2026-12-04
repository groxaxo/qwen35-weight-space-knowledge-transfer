"""Fixed, hand-authored task families; no model-generated reference answers.
Each case has a literal input and expected typed result. Reference and deliberately
buggy programs are separate from the generation-facing contract."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,o):
 assert not p.exists(),p
 p.write_text(json.dumps(o,indent=2,ensure_ascii=False)+'\n')
rows=[]
def task(name,args,spec,ref,bad,public,hidden):
 def cases(items):
  return [{'args':repr(a),'expected':repr(b)} for a,b in items]
 sig=f'def {name}({args})'
 rows.append({'id':'fr-pilot-'+name,'family':name,'source':'independently authored development fixture, 2026-12-04','signature':sig,'spec':spec,'public':cases(public),'withheld':cases(hidden),'reference':sig+':\n'+ref.strip('\n')+'\n','faulty':sig+':\n'+bad.strip('\n')+'\n'})
task('allocate_shares','total, weights',
'Allocate a nonnegative integer total across a nonempty list of positive integer weights. Use floor of each proportional share; distribute leftover units by descending fractional remainder, ties by smaller original index. Return the list of integer allocations in input order.',
'''    s=sum(weights)
    out=[total*w//s for w in weights]
    order=sorted(range(len(weights)),key=lambda i:(-(total*weights[i]%s),i))
    for i in order[:total-sum(out)]:out[i]+=1
    return out''',
'''    s=sum(weights)
    return [total*w//s for w in weights]''',
[((7,[1,1,1]),[3,2,2]),((5,[1,3]),[1,4]),((0,[1,2]),[0,0])],
[((11,[2,3,5]),[2,3,6]),((2,[5,5,5]),[1,1,0]),((9,[1]),[9]),((13,[1,2,2]),[3,5,5])])
task('coalesce_sensor_runs','values, gap',
'Given sorted unique integer timestamps and nonnegative integer gap, group consecutive timestamps whose difference is <= gap. Return inclusive (first,last) tuples in chronological order; empty input returns [].',
'''    out=[]
    for x in values:
        if out and x-out[-1][1]<=gap:out[-1]=(out[-1][0],x)
        else:out.append((x,x))
    return out''',
'''    out=[]
    for x in values:
        if out and x-out[-1][0]<=gap:out[-1]=(out[-1][0],x)
        else:out.append((x,x))
    return out''',
[(([],2),[]),(([1,3,5,10],2),[(1,5),(10,10)]),(([0,1,2],0),[(0,0),(1,1),(2,2)])],
[(([-5,-3,-1,3],2),[(-5,-1),(3,3)]),(([4],0),[(4,4)]),(([1,4,7,10],3),[(1,10)]),(([0,4,5],2),[(0,0),(4,5)])])
task('decode_delta_samples','base, changes, limit',
'Decode a sequence of signed integer deltas. Starting from base, add each delta then clamp to [-limit,limit] before applying the next delta. Return the list of decoded values excluding base. limit is a nonnegative integer; base is within bounds.',
'''    out=[]
    for d in changes:
        base=max(-limit,min(limit,base+d))
        out.append(base)
    return out''',
'''    out=[]
    for d in changes:
        base+=d
        out.append(max(-limit,min(limit,base)))
    return out''',
[((4,[4,-1,-10,1],5),[5,4,-5,-4]),((0,[],2),[]),((0,[1,-1],0),[0,0])],
[((-3,[-4,2,8,-1],4),[-4,-2,4,3]),((0,[9,-9,9],3),[3,-3,3]),((1,[0,0],2),[1,1]),((0,[-2,3],10),[-2,1])])
task('net_invoice_cents','lines, discount_bp',
'Each line is (quantity, unit_price_cents), both nonnegative ints. Sum gross cents, then subtract one discount rounded half up to the nearest cent. discount_bp is 0..10000 basis points. Return integer net cents; empty list returns zero.',
'''    gross=sum(q*p for q,p in lines)
    return gross-(gross*discount_bp+5000)//10000''',
'''    gross=sum(q*p for q,p in lines)
    return gross-gross*discount_bp//10000''',
[(([(1,5)],1000),4),(([(2,100),(1,75)],2000),220),(([],500),0)],
[(([(1,1)],5000),0),(([(3,7)],5000),10),(([(2,999)],0),1998),(([(1,17)],10000),0)])
task('stable_label_union','left, right',
'Each input is a list of (label, value) pairs with unique labels within that list. Return tuples in the order labels first occur in left then right. If a label occurs in right, its right-hand value overrides the left value, without changing its original position.',
'''    d=dict(left)
    d.update(right)
    return list(d.items())''',
'''    d=dict(left+right)
    return sorted(d.items())''',
[(( [('b',1),('a',2)],[('b',9),('c',3)]),[('b',9),('a',2),('c',3)]),(([],[('z',3),('a',4)]),[('z',3),('a',4)]),(([],[]),[])],
[(( [('q',0),('k',1)],[('k',8),('q',4)]),[('q',4),('k',8)]),(( [('m',False)],[]),[('m',False)]),(( [('z',1)],[('x',2),('a',3)]),[('z',1),('x',2),('a',3)]),(( [('x',1)],[('x',None)]),[('x',None)])])
task('unbilled_intervals','intervals',
'Return the total length of the union of a list of integer half-open intervals [start,end). Input may be unsorted or contain overlapping, adjacent, empty or nested intervals, with start<=end. Return an integer.',
'''    total=0
    end=None
    for a,b in sorted(intervals):
        if end is None or a>=end:total+=b-a;end=b
        elif b>end:total+=b-end;end=b
    return total''',
'''    return sum(b-a for a,b in intervals)''',
[(([(1,5),(3,8)],),7),(([],),0),(([(5,5),(1,3),(3,4)],),3)],
[(([(0,10),(2,3),(4,8)],),10),(([(-4,0),(-2,3)],),7),(([(10,12),(1,2)],),3),(([(2,2),(3,3)],),0)])
task('rolling_peak_indices','xs, width',
'For each complete contiguous window of positive width in list xs, return the absolute index of its maximum; ties choose the earliest index within the window. Return [] if width exceeds list length. xs contains integers.',
'''    return [max(range(i,i+width),key=lambda j:(xs[j],-j)) for i in range(len(xs)-width+1)]''',
'''    return [max(range(i,i+width),key=lambda j:(xs[j],j)) for i in range(len(xs)-width+1)]''',
[(( [2,2,1,3],2),[0,1,3]),(([],1),[]),(([9,1],3),[])],
[(([-1,-1,-2],2),[0,1]),(([8,5,8,8],3),[0,2]),(([3,2,4],1),[0,1,2]),(([0,7,6],3),[1])])
task('quote_aware_fields','text',
'Split text at commas outside double quotes. A pair of consecutive double quotes inside a quoted field represents one literal double quote. Quote delimiters are removed. Input is a valid CSV-like single record, no newlines; whitespace is preserved, empty fields retained.',
'''    out=[];buf='';quoted=False;i=0
    while i<len(text):
        c=text[i]
        if c=='"':
            if quoted and i+1<len(text) and text[i+1]=='"':buf+='"';i+=1
            else:quoted=not quoted
        elif c==',' and not quoted:out.append(buf);buf=''
        else:buf+=c
        i+=1
    return out+[buf]''',
'''    return [p.strip('"') for p in text.split(',')]''',
[(( 'a,"b,c",d',),['a','b,c','d']),(( 'a,,',),['a','','']),(( '"x""y",z',),['x"y','z'])],
[(( '',),['']),(( '""',),['']),(( '"a,b",,x',),['a,b','','x']),(( ' a , b ',),[' a ',' b '])])
task('reorder_priority_batches','items, batch',
'Items are (priority,label) tuples. Sort by increasing integer priority, preserving original order among equal priorities. Then partition into consecutive lists of at most batch items (positive integer). Return a list of lists of original tuples.',
'''    a=sorted(items,key=lambda x:x[0])
    return [a[i:i+batch] for i in range(0,len(a),batch)]''',
'''    a=sorted(items)
    return [a[i:i+batch] for i in range(0,len(a),batch)]''',
[(([(2,'z'),(1,'x'),(2,'a')],2),[[(1,'x'),(2,'z')],[(2,'a')]]),(([],2),[]),(([(1,'k')],4),[[(1,'k')]])],
[(([(0,'b'),(0,'a')],1),[[(0,'b')],[(0,'a')]]),(([(3,'c'),(-1,'d'),(1,'e')],3),[[(-1,'d'),(1,'e'),(3,'c')]]),(([(2,'a'),(1,'b')],1),[[(1,'b')],[(2,'a')]]),(([(0,'b'),(0,'b')],2),[[(0,'b'),(0,'b')]])])
task('parse_run_lengths','runs',
'Each run is (character, positive integer count). Combine adjacent runs with the same character, retaining order; return a list of (character,total_count) tuples. Nonadjacent equal characters remain separate. Empty input returns [].',
'''    out=[]
    for c,n in runs:
        if out and out[-1][0]==c:out[-1]=(c,out[-1][1]+n)
        else:out.append((c,n))
    return out''',
'''    d={}
    for c,n in runs:d[c]=d.get(c,0)+n
    return list(d.items())''',
[(( [('a',1),('a',2),('b',3),('a',1)],),[('a',3),('b',3),('a',1)]),(([],),[]),(([('x',5)],),[('x',5)])],
[(( [('a',1),('b',2),('b',4),('a',3)],),[('a',1),('b',6),('a',3)]),(([('a',1),('a',1),('a',3)],),[('a',5)]),(([('z',1),('y',1)],),[('z',1),('y',1)]),(([('q',9),('r',2),('q',4)],),[('q',9),('r',2),('q',4)])])
task('schedule_retry_slots','start, delays, blocked',
'Given an integer starting timestamp, a list of nonnegative integer delays and a list of blocked integer timestamps, schedule each attempt by adding its delay to the previously scheduled time (initially start), then advance one unit at a time until unblocked. Return scheduled timestamps; blocked slots never appear.',
'''    b=set(blocked);out=[]
    for d in delays:
        start+=d
        while start in b:start+=1
        out.append(start)
    return out''',
'''    b=set(blocked);out=[]
    for d in delays:
        start+=d
        if start in b:start+=1
        out.append(start)
    return out''',
[((0,[2,1],[2,3]),[4,5]),((10,[],[10]),[]),((1,[0,0],[1]),[2,2])],
[((-2,[1,1],[-1,0,1]),[2,3]),((0,[0],[0,1,2]),[3]),((3,[2,2],[4]),[5,7]),((5,[0,1],[6,7]),[5,8])])
task('normalize_measurements','rows',
'Rows are (sensor, reading) pairs, where reading is an integer or None. Ignore None. Return a dictionary mapping every sensor with at least one reading to (minimum,maximum,count) tuple.',
'''    out={}
    for s,v in rows:
        if v is None:continue
        if s in out:
            a,b,n=out[s];out[s]=(min(a,v),max(b,v),n+1)
        else:out[s]=(v,v,1)
    return out''',
'''    out={}
    for s,v in rows:
        if not v:continue
        if s in out:
            a,b,n=out[s];out[s]=(min(a,v),max(b,v),n+1)
        else:out[s]=(v,v,1)
    return out''',
[(( [('a',None),('a',0),('b',2),('a',5)],),{'a':(0,5,2),'b':(2,2,1)}),(([],),{}),(([('x',None)],),{})],
[(( [('m',-3),('m',0),('m',-4)],),{'m':(-4,0,3)}),(([('a',0),('b',0)],),{'a':(0,0,1),'b':(0,0,1)}),(([('z',9),('z',9)],),{'z':(9,9,2)}),(([('b',None),('b',1)],),{'b':(1,1,1)})])
task('sparse_dot_pairs','a, b',
'Each list contains (index, integer_value) pairs, in arbitrary order; repeated indices represent additive contributions. Compute the dot product after summing repeated indices on each side. Return an integer.',
'''    x={};y={}
    for i,v in a:x[i]=x.get(i,0)+v
    for i,v in b:y[i]=y.get(i,0)+v
    return sum(v*y.get(i,0) for i,v in x.items())''',
'''    x=dict(a);y=dict(b)
    return sum(v*y.get(i,0) for i,v in x.items())''',
[(([(1,2),(1,3)],[(1,4)]),20),(([],[(1,1)]),0),(([(1,3)],[(2,4)]),0)],
[(([(2,-2),(3,5)],[(2,3),(2,1),(3,1)]),-3),(([(1,1),(1,-1)],[(1,9)]),0),(([(0,4)],[(0,0),(0,2)]),8),(([(5,-3)],[(5,-2)]),6)])
task('rotate_ring_window','xs, offset, count',
'Return count elements of list xs starting at offset modulo len(xs), moving forward and wrapping around as needed. count is nonnegative, offset may be negative. If xs is empty return [] for all count.',
'''    return [xs[(offset+i)%len(xs)] for i in range(count)] if xs else []''',
'''    if not xs:return []
    offset%=len(xs)
    return (xs[offset:]+xs[:offset])[:count]''',
[(( [1,2,3],-1,5),[3,1,2,3,1]),(([],4,7),[]),(([7],1,0),[])],
[(( ['a','b'],3,4),['b','a','b','a']),(([1],-7,3),[1,1,1]),(([0,9,8],0,1),[0]),(([1,2],-4,2),[1,2])])
task('join_time_slots','slots, duration',
'Given sorted distinct integer time slots and nonnegative integer duration, return the earliest slot s such that all integer slots s through s+duration-1 are present. If duration is zero return first slot if any; if no qualifying slot return None.',
'''    if not slots:return None
    if duration==0:return slots[0]
    count=1
    for i,s in enumerate(slots):
        if i:count=count+1 if s==slots[i-1]+1 else 1
        if count>=duration:return s-duration+1
    return None''',
'''    for s in slots:
        if s+duration-1 in slots:return s
    return None''',
[(( [1,3,4,5],3),3),(([],0),None),(([9,12],0),9)],
[(([-2,-1,0,3],3),-2),(([1,4],4),None),(([5,6,7],1),5),(([1,2,4,5,6],3),4)])
task('compress_sparse_pages','pages, size',
'Map sorted distinct nonnegative integer page IDs into groups by integer block index page//size (positive size). Return tuples (block_index, sorted list of offsets page%size) in increasing block order.',
'''    d={}
    for p in pages:d.setdefault(p//size,[]).append(p%size)
    return list(d.items())''',
'''    d={}
    for p in pages:d.setdefault(p//size,[]).append(p)
    return list(d.items())''',
[(( [0,3,4,7,9],4),[(0,[0,3]),(1,[0,3]),(2,[1])]),(([],3),[]),(([0],1),[(0,[0])])],
[(( [4,5,10],3),[(1,[1,2]),(3,[1])]),(([10,20],1),[(10,[0]),(20,[0])]),(([0,1,2],10),[(0,[0,1,2])]),(([6,7],2),[(3,[0,1])])])
task('settle_ledger','entries, opening',
'Given an opening nonnegative integer balance and a list of signed transaction amounts, apply each in order only if the resulting balance is nonnegative. Return (final_balance, list_of_zero_based_rejected_indices). A rejected transaction does not change the balance.',
'''    bad=[]
    for i,d in enumerate(entries):
        if opening+d<0:bad.append(i)
        else:opening+=d
    return opening,bad''',
'''    bad=[]
    for i,d in enumerate(entries):
        opening+=d
        if opening<0:bad.append(i);opening=0
    return opening,bad''',
[(([-8,-4,7,-10],5),(8,[0,3])),(([],3),(3,[])),(([-3],3),(0,[]))],
[(([-1,1,-1],0),(0,[0])),(([-6,-5],5),(0,[0])),(([4,-8,-1],2),(5,[1])),(([-3,2],3),(2,[]))])
task('pairwise_overlap_flags','a,b',
'Given two equal-length lists of integer half-open intervals (start,end), return one boolean per index indicating whether the two intervals at that index have a nonempty intersection. Empty intervals never overlap.',
'''    return [max(x[0],y[0])<min(x[1],y[1]) for x,y in zip(a,b)]''',
'''    return [max(x[0],y[0])<=min(x[1],y[1]) for x,y in zip(a,b)]''',
[(([(0,2),(1,1),(2,5)],[(2,4),(0,3),(3,4)]),[False,False,True]),(([],[]),[]),(([(0,2)],[(1,3)]),[True])],
[(( [(-2,0)],[(0,1)]),[False]),(([(3,3)],[(3,3)]),[False]),(([(1,10)],[(2,3)]),[True]),(([(1,3),(1,4)],[(4,5),(0,2)]),[False,True])])
task('circular_distance_sum','points, circumference',
'Given a list of integer positions on a circle with positive integer circumference (positions in 0..circumference-1), sum the shorter circular distances between consecutive listed positions. Do not close the path. Empty and singleton lists return zero.',
'''    s=0
    for a,b in zip(points,points[1:]):
        d=abs(a-b);s+=min(d,circumference-d)
    return s''',
'''    return sum(abs(a-b) for a,b in zip(points,points[1:]))''',
[(( [0,9,1],10),3),(([],7),0),(([4],8),0)],
[(( [1,5,1],8),8),(([0,4,2],5),3),(([1,1,1],3),0),(([8,0,8],9),2)])
task('stable_mode_windows','xs, width',
'For each complete window of positive width in xs, return its most frequent integer. Break frequency ties by the smallest integer. Return [] if no complete window.',
'''    from collections import Counter
    out=[]
    for i in range(len(xs)-width+1):
        d=Counter(xs[i:i+width]);out.append(min(d,key=lambda x:(-d[x],x)))
    return out''',
'''    from collections import Counter
    return [Counter(xs[i:i+width]).most_common(1)[0][0] for i in range(len(xs)-width+1)]''',
[(( [3,2,3,2,1],2),[2,2,2,1]),(([],2),[]),(([7,7],2),[7])],
[(( [4,1,4,1],4),[1]),(([-1,-3,5],2),[-3,-3]),(([2,1],3),[]),(([3,2,3],3),[3])])
if __name__=='__main__':
 assert len(rows)==20 and len({x['family'] for x in rows})==len(rows)
 dump(ROOT/'contracts.json',rows)
 print('frozen',len(rows),'development families')
