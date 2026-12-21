"""Inputs for the three-label run: 1,204 main-set pairs (+source) and 300 held-out DynaSent calibration sentences."""
import pandas as pd
D = 'data/annotation_2000/final_1712/'
m = pd.read_csv(D + 'main_set.csv'); g = pd.read_csv('data/processed/final/genz_dataset_final.csv')
m = m.merge(g[['row_id', 'source_dataset']].rename(columns={'source_dataset': 'source'}), on='row_id', validate='one_to_one')
c = pd.read_csv('data/processed/final/combined_original_dataset.csv')
used = set(pd.read_csv(D + 'GenZ_2000_Annotator_B.csv').original_sentence)
cal = c[(c.source_dataset == 'DynaSent') & ~c.original_sentence.isin(used)]
cal = cal.groupby('sentiment_label').sample(100, random_state=0)[['sentence_id', 'sentiment_label', 'original_sentence']]
assert not set(cal.original_sentence) & set(m.original_sentence)
m.to_csv(D + 'three_label_pairs.csv', index=False); cal.to_csv(D + 'three_label_calibration.csv', index=False)
print(len(m), len(cal), cal.sentiment_label.value_counts().to_dict())
