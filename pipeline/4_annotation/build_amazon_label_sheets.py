"""200 Amazon originals (67/67/66 by current label, seed 0) for blind human sentiment labelling."""
import pandas as pd
from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.styles import Alignment, Font
d = pd.read_csv('data/annotation_2000/per_source_v1/pairs_amazon.csv')
n = {'positive': 67, 'negative': 67, 'neutral': 66}
s = pd.concat([g.sample(n[k], random_state=0) for k, g in d.groupby('original_sentiment')]).sample(frac=1, random_state=0).reset_index(drop=True)
s.insert(0, 'item', [f'AM{i+1:03d}' for i in range(len(s))])
out = 'data/annotation_amazon_labels/'
s[['item', 'sample_id', 'original_sentence', 'original_sentiment']].to_csv(out + 'KEY_do_not_send.csv', index=False)
INSTR = ["Amazon review sentence labelling (200 sentences). Work alone, don't discuss with the other annotator.", "",
 "For each sentence, choose the sentiment the writer expresses in THAT sentence, using the dropdown in column C of the 'label' sheet:",
 "  positive : the writer is pleased, praises, recommends, likes something",
 "  negative : the writer is unhappy, complains, criticises, warns others off",
 "  neutral  : factual or descriptive, no clear feeling either way, or truly balanced", "",
 "Judge the sentence on its own. Don't guess the overall star rating of the review.",
 "Sarcasm counts as what is really meant (\"Great, it broke on day two\" = negative).",
 "If it's really unclear, pick your best guess and write a note in column D.",
 "Takes about 20-30 minutes. Save and send back the file when it's done."]
for who in 'AB':
    wb = Workbook(); g = wb.active; g.title = 'instructions'
    for line in INSTR: g.append([line])
    g.column_dimensions['A'].width = 120
    ws = wb.create_sheet('label'); ws.append(['item', 'sentence', 'sentiment', 'comment (optional)'])
    for _, r in s.iterrows(): ws.append([r['item'], r['original_sentence'], None, None])
    dv = DataValidation(type='list', formula1='"positive,negative,neutral"', allow_blank=True); ws.add_data_validation(dv); dv.add(f'C2:C{len(s)+1}')
    for c, w in zip('ABCD', [8, 90, 14, 30]): ws.column_dimensions[c].width = w
    for row in ws.iter_rows(min_row=2): row[1].alignment = Alignment(wrap_text=True, vertical='top')
    for c in ws[1]: c.font = Font(bold=True)
    wb.save(out + f'Amazon_labels_Annotator_{who}.xlsx')
print(s.original_sentiment.value_counts().to_dict(), len(s))
