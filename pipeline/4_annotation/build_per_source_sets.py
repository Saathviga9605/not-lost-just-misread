"""Round-3 + round-2 main sets, split by source. Same tiered rule as build_final_sets.py. Writes data/annotation_2000/per_source_v1/."""
import pandas as pd, os
R="data/annotation_2000/round3/"; OUT="data/annotation_2000/per_source_v1/"; os.makedirs(OUT,exist_ok=True)
A=pd.read_csv(R+"GenZ_round3_Annotator_A_Completed.csv",encoding="utf-8-sig")
B=pd.read_csv(R+"GenZ_round3_Annotator_B (1).csv",encoding="utf-8-sig")
K=pd.read_csv(R+"KEY_do_not_send.csv")
c=["sample_id","row_id","original_sentence","genz_sentence","original_sentiment"]
M=A[c+["authenticity_score","meaning_preservation_score","overall_decision"]].merge(
  B[["sample_id","authenticity_score","meaning_preservation_score","overall_decision"]],on="sample_id",suffixes=("_A","_B")).merge(K[["sample_id","source_dataset","repeat_of"]],on="sample_id")
M=M[M.repeat_of.isna()]
for s in "AB": M=M.rename(columns={f"authenticity_score_{s}":f"auth_{s}",f"meaning_preservation_score_{s}":f"mean_{s}",f"overall_decision_{s}":f"dec_{s}"})
M=M[(M.mean_A==3)&(M.mean_B==3)&(M.auth_A>=2)&(M.auth_B>=2)].copy()
M["auth_level"]=M.apply(lambda r:"/".join(map(str,sorted([r.auth_A,r.auth_B],reverse=True))),axis=1)
M["gold"]=M.auth_level=="3/3"; M["source"]=M.source_dataset; M["round"]=3
old=pd.read_csv("data/annotation_2000/final_1712/three_label_pairs.csv"); old["round"]=2
cols=list(old.columns)
allp=pd.concat([old,M[cols]],ignore_index=True)
assert not allp.sample_id.duplicated().any()
assert not allp.original_sentence.duplicated().any(), allp[allp.original_sentence.duplicated(keep=False)]
cal=set(pd.read_csv("data/annotation_2000/final_1712/three_label_calibration.csv").original_sentence)
assert not set(allp.original_sentence)&cal
allp.to_csv(OUT+"all_pairs.csv",index=False)
for src,tag in [("DynaSent","dynasent"),("Amazon Reviews 2023","amazon")]:
    d=allp[allp.source==src]; d.to_csv(OUT+f"pairs_{tag}.csv",index=False)
    print(src,len(d),d.original_sentiment.value_counts().to_dict(),d.auth_level.value_counts().to_dict(),d["round"].value_counts().to_dict())
