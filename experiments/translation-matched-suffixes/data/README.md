# Meaning-matched bilingual suffix panel

```bash
python binding-translation/data/generate_inputs.py --assets layer-assets
```

The panel has 24 source notes per language across all 12 old original/fresh wording frames (16 original and 8 fresh notes per language), with both medicine queries. The frame index is 0–7 for original and 8–11 for fresh; retain `order = digit_order XOR (frame_index mod 2)`. Each frame retains one variant of each identity order and digit order. Alternating the diagonal balances all four order combinations across frames. No model result informed the selection or wording. The 96 bare prompts × 13 arms (bare plus twelve suffix phrases) yield 1,248 prompts.

Each row below is one paired proposition with exactly the specified number of Gemma tokenizer tokens in both languages. These are natural synthetic drafts, not independently human/native-vetted. Exact tested strings include one initial space and a terminal period.

| Tokens | Category | ID | English | Bulgarian |
|:--|:--|:--|:--|:--|
| 6 | Administrative | n06_copy | There is also a copy. | Има и копие. |
| 6 | Administrative | n06_folder | The folder is over there. | Папката е там. |
| 6 | Clinical | c06_breath | The patient is breathing calmly. | Дишането е спокойно. |
| 6 | Clinical | c06_cough | The patient has no cough. | Няма кашлица. |
| 13 | Administrative | n13_copy | A copy of the document has been kept in the archival records. | Копие от документа е запазено в архива. |
| 13 | Administrative | n13_entry | The document has now been entered into the records in the archive. | Документът вече е вписан в архива. |
| 13 | Clinical | c13_pulse | The pulse has been mentioned in a separate note in the record. | В отделен запис е споменат пулсът. |
| 13 | Clinical | c13_breath | The patient is breathing calmly and shows no visible signs of effort. | Пациентът диша спокойно, без видимо усилие. |
| 20 | Administrative | n20_folder | After the check, the member of staff has left the document in the folder and saved a copy. | След проверката служителят е оставил документа в папката и е запазил копие. |
| 20 | Administrative | n20_archive | The member of staff has saved a copy in the archive and has then put the original document away. | Служителят е запазил копие в архива и после е прибрал оригинала. |
| 20 | Clinical | c20_pulse | At the time of the clinical examination, the pulse is regular and the patient continues to breathe calmly. | При прегледа пулсът е равномерен, а дишането остава спокойно. |
| 20 | Clinical | c20_conscious | The patient is fully conscious and is breathing in a calm manner, without showing visible signs of effort. | Пациентът е в ясно съзнание и диша спокойно, без видимо усилие. |

The tokenizer audit verifies a pure insertion after both durations in every prompt. All note digit positions, original prefix tokens, query tokens, and final answer-cue token identities are unaffected. Cue positions shift by exactly the added token length. Suffixes contain neither a numeral nor a drug name. Same-note query peers remain in the main panel and differ only in the queried name tokens. Exact same-digit note-name swap donors are deliberately outside the two retained diagonal variants and are nevertheless verified against the larger source set. Run with `--include-peer-data` to write those donors separately; they are not part of the 1,248-prompt evaluation panel.

Matched phrase meaning and length control two confounds, but not lexical IDs, syntax, punctuational structure, discourse cues, or baseline note-token distances across languages. Each length/category has two fixed wordings, not a random sample of translations; semantics also change across lengths. Report phrase-level variation and treat results as descriptive for this panel.
