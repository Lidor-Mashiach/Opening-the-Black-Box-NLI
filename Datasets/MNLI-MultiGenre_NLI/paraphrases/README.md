# 🔁 MNLI Paraphrase Banks

The two paraphrase banks of MNLI. Both are built once from the train split,
before either phase runs, and the pipeline only reads them.

---

## 📁 Files

| File | What it holds | In git |
|------|---------------|--------|
| `paraphrase_bank.csv` | The evaluation bank: up to five verified paraphrases per train hypothesis. Tested on in both phases, never trained on | No, released separately |
| `augmentation_bank.csv` | The augmentation bank: up to five more verified paraphrases per hypothesis the evaluation bank holds, none repeating one of that hypothesis's evaluation paraphrases. Trained on in Phase B, never tested on | No, released separately |
| `paraphrase_bank_stats.json` | Build statistics of the evaluation bank | Yes |
| `augmentation_bank_stats.json` | Build statistics of the augmentation bank | Yes |

### ⬇️ Getting the Banks

Download the released banks into this folder, or build them with the
Paraphrase-Generator:

- Released banks:
  the [evaluation bank](https://huggingface.co/datasets/Lidor-Mashiach/NLI-DkNN-MNLI-paraphrase-bank), the
  [augmentation bank](https://huggingface.co/datasets/Lidor-Mashiach/NLI-DkNN-MNLI-augmentation-bank), and the
  [collection of all banks](https://huggingface.co/collections/Lidor-Mashiach/opening-the-black-box-paraphrase-banks-6b299427fdb068b6a11788d3)
- Generator:
  [`setup-files/Paraphrase-Generator/`](../../../setup-files/Paraphrase-Generator/README.md)

From this folder, the two files download with the commands below. On Windows
PowerShell, write `curl.exe` instead of `curl`. Download only these two files,
since each Hugging Face repository also holds its own card and statistics file,
which would replace the ones here.

```bash
curl -L -o paraphrase_bank.csv https://huggingface.co/datasets/Lidor-Mashiach/NLI-DkNN-MNLI-paraphrase-bank/resolve/main/paraphrase_bank.csv
curl -L -o augmentation_bank.csv https://huggingface.co/datasets/Lidor-Mashiach/NLI-DkNN-MNLI-augmentation-bank/resolve/main/augmentation_bank.csv
```

`run_pipeline.py` stops when `paraphrase_bank.csv` is missing, and Phase B
reads `augmentation_bank.csv`.

---

## 🧾 Columns

Both banks share one schema, one row per paraphrase:

| Column | Holds |
|--------|-------|
| `pair_id` | The hypothesis's row in `raw/train.parquet`, for example `MNLI-train-0000042` |
| `premise` | The premise, unchanged |
| `hypothesis` | The original hypothesis |
| `paraphrase` | The verified rewording |
| `label` | The gold label of the pair (0 entailment, 1 neutral, 2 contradiction), which the paraphrase keeps |
| `para_idx` | The row's position among its hypothesis's paraphrases, counted from 0 |

---

## 📊 The Banks in Numbers

| | Evaluation bank | Augmentation bank |
|---|---:|---:|
| Hypotheses in scope | 392,702 | 390,008 |
| With five paraphrases | 378,866 | 377,016 |
| With one to four | 11,142 | 11,584 |
| With none | 2,694 | 1,408 |
| Rows | 1,923,315 | 1,915,955 |
| Mean paraphrase length | 10.60 words | 10.64 words |

The evaluation bank was built over every train hypothesis, and the
augmentation bank over the hypotheses the evaluation bank holds.

A partial yield is kept as it is. A hypothesis with no verified paraphrase
has no rows in the evaluation bank. It stays in `raw/train.parquet`, in-project
fine-tuning still uses it, and it can still enter the DkNN bank. It is not
measured, because every consistency metric compares a hypothesis with its own
paraphrases, and it gets no augmentation rows, because the augmentation bank
is built only over the hypotheses the evaluation bank holds.

---

## 🧪 How the Banks Were Built and Checked

### 🛠️ Building

Both banks come from one process, run twice:

1. `humarin/chatgpt_paraphraser_on_T5_base` proposes 12 candidates per
   hypothesis in each round, by nucleus sampling with top-p 0.95.
2. A length gate keeps candidates within 0.6 to 1.5 times the hypothesis's
   word count.
3. `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` keeps a
   candidate only if it and the hypothesis entail each other, and its label
   for the pair (premise, candidate) is still the gold label.
4. A hypothesis short of five gets fresh rounds, up to six in all.

The only difference between the runs is the duplicate memory. The augmentation
build starts it with the hypothesis and every evaluation paraphrase of that
hypothesis, so no hypothesis has the same wording in both banks.

### ✅ Checking

`setup-files/Paraphrase-Generator/verify_bank_uniqueness.py`, which imports
nothing from the pipeline, rechecked the finished banks. For every hypothesis
it compared the hypothesis, its paraphrases and its augmentations with one
another, raw and normalized. For MNLI that was 4,229,278 members in
390,008 collections, with no duplicate.

The full procedure and the numbers for all three datasets are in the
research notes:

- [The Paraphrase Banks](../../../RESEARCH_NOTES.md#-the-paraphrase-banks)
- [How the Banks Were Verified](../../../RESEARCH_NOTES.md#-how-the-banks-were-verified)
