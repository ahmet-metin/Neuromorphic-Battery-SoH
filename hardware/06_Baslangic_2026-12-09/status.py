from series import *
import collections
for p in 'ABCD':
 f=P(p+'.jsonl')
 if f.exists():
  a=list(map(json.loads,f.open()));print(p,len(a),60+15*len({x['k'] for x in a if bad(x)}),collections.Counter(x['k'] for x in a if x['first']['raw_diff']),sum(x['second']['raw_diff']!=0 or x['bad'] or x['errors'] for x in a))
