"""Build tiered datasets from FINAL annotations (2026-12-17).
main: both meaning=3, both authenticity>=2. gold: all four scores=3."""
import pandas as pd, numpy as np
D='data/annotation_2000/final_1712/'
A=pd.read_csv(D+'GenZ_2000_Annotator_A_Revised_2.csv',encoding='utf-8-sig')
B=pd.read_csv(D+'GenZ_2000_Annotator_B.csv',encoding='utf-8-sig')
assert (A.sample_id==B.sample_id).all() and (A.genz_sentence==B.genz_sentence).all()
m=A[['sample_id','row_id','original_sentence','genz_sentence','original_sentiment']].copy()
for n,d in [('A',A),('B',B)]:
    m[f'auth_{n}']=d.authenticity_score; m[f'mean_{n}']=d.meaning_preservation_score; m[f'dec_{n}']=d.overall_decision
m['auth_level']=m[['auth_A','auth_B']].astype(str).agg(lambda r:'/'.join(sorted(r,reverse=True)),axis=1)
main=m[(m.mean_A==3)&(m.mean_B==3)&(m.auth_A>=2)&(m.auth_B>=2)].copy()
main['gold']=(main.auth_A==3)&(main.auth_B==3)
main.to_csv(D+'main_set.csv',index=False); main[main.gold].to_csv(D+'gold_set.csv',index=False)
print('main',len(main),'gold',main.gold.sum())
print(pd.crosstab(main.auth_level,main.original_sentiment,margins=True))
