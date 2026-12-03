import pandas as pd,json,sys
d=pd.DataFrame([json.loads(l) for l in open('log.jsonl')])
g=d.groupby('name').agg(n=('seed','size'),succ=('success','mean'),smin=('success','min'),smax=('success','max'),dots=('dots','mean'),ret=('ret','mean'),rev=('reversal','mean'),tr_succ=('train_success','mean'),tr_dots=('train_dots','mean'),timeout=('timeout','mean'),mins=('minutes','mean')).sort_values('succ',ascending=False)
print(g.round(3).to_string())
