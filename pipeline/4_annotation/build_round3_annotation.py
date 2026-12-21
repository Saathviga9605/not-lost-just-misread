"""Round 3 annotation batch: 750 DynaSent + 900 Amazon unannotated pairs (label-balanced, seed 0), excluding calibration sentences.
Adds 40 hidden repeats of round-3 items (new sample ids) to measure each annotator's self-consistency. Same columns as round 2."""
import pandas as pd, numpy as np
D='data/annotation_2000/'; O=D+'round3/'
import os; os.makedirs(O, exist_ok=True)
g=pd.read_csv('data/processed/final/genz_dataset_final.csv')
done=set(pd.read_csv(D+'final_1712/GenZ_2000_Annotator_B.csv').row_id)
cal=set(pd.read_csv(D+'final_1712/three_label_calibration.csv').original_sentence)
free=g[~g.row_id.isin(done) & ~g.original_sentence.isin(cal)]
parts=[]
for src,n in (('DynaSent',750),('Amazon Reviews 2023',900)):
    f=free[free.source_dataset==src]
    parts += [f[f.sentiment==l].sample(n//3,random_state=0) for l in ('positive','negative','neutral')]
b=pd.concat(parts).sample(frac=1,random_state=0).reset_index(drop=True)
rep=b.sample(40,random_state=1).copy(); rep['repeat_of']=None
b['repeat_of']=None
b['sample_id']=[f'R3_{i:04d}' for i in range(1,len(b)+1)]
rep['repeat_of']=b.set_index('row_id').loc[rep.row_id,'sample_id'].values
allb=pd.concat([b,rep]).sample(frac=1,random_state=2).reset_index(drop=True)
allb.loc[allb.repeat_of.notna(),'sample_id']=[f'R3_{i:04d}' for i in range(len(b)+1,len(b)+41)]
key=allb[['sample_id','row_id','source_dataset','repeat_of']]; key.to_csv(O+'KEY_do_not_send.csv',index=False)
cols=['sample_id','row_id','original_sentence','genz_sentence','original_sentiment','annotator_id','authenticity_score','authenticity_reason',
      'meaning_preservation_score','meaning_reason','overall_decision','confidence']
sheet=allb.rename(columns={'sentiment':'original_sentiment'})
for c in cols:
    if c not in sheet: sheet[c]=''
for a in 'AB':
    s=sheet[cols].copy(); s['annotator_id']=a; s.to_csv(O+f'GenZ_round3_Annotator_{a}.csv',index=False,encoding='utf-8-sig')
print(len(allb),'rows per sheet;',b.source_dataset.value_counts().to_dict(),'+40 hidden repeats')
print(pd.crosstab(b.source_dataset,b.sentiment))
