# 🔬 Opening the Black Box: Research Notes

This document tells the whole study end to end: the problem and the idea, the
research questions, the data, the models, the metrics, the method, how it was
run, how each model was tuned, the results and what they answer, and the
study's limits, compute and intended use. It is
written to be read once, start to finish, by someone who was not in the room,
including, most concretely, whoever writes the paper.

Code-level detail (how to run a step, which flag does what) lives in the
component READMEs and is linked from here rather than repeated. Everything that
shapes what the paper can claim lives here.

**Findings at a glance.** Seven models, five encoders and two decoders, were
run on SNLI, MultiNLI and ANLI with five seeds each, 105 runs in all.

- **Inconsistency does not start in the representations.** In no combination
  do a hypothesis and its flipping paraphrase separate in the lower third of
  the network. They separate in the upper third in 13 of the 15 encoder
  combinations and in the middle third in all six decoder combinations.
- **Credibility predicts it.** In every run, the paraphrases of hypotheses with
  low Credibility flip 1.81 to 4.23 times as often as the rest.
- **Credibility guides the repair.** At an equal number of added rows,
  augmenting the hypotheses Credibility flags beats augmenting random ones in
  all 20 eligible combinations (sign test p = 1.9e-06) and all 99 seeds, by
  0.51 to 2.07 points of the relaxed fooling rate (4.6% to 13.0% relative to
  random), with test accuracy within -0.008 to +0.017 of the baseline.
- **On unseen hypotheses.** On one seed and the test splits, the fooling rate on
  SNLI and MNLI is within 2 points of the training one, and on ANLI it is 1.5
  to 2.1 times as high. Two unrelated hypotheses with different predicted labels
  separate at almost the same layers as a hypothesis and its flipping paraphrase,
  so the crossing layer mostly shows where a model separates its labels
  ([Phase A on the Test Splits](#-phase-a-on-the-test-splits)).
- **Next to the confidence of the model.** On the same seed, Credibility finds
  unstable hypotheses among ones the model never saw about as well as in training. The
  confidence of the model finds them better in 18 of the 21 combinations on training
  hypotheses and in 20 on test ones, and in the decoders the two together do better
  than either one alone
  ([Credibility Next to Confidence](#-credibility-next-to-confidence)).
- **Released resources.** The evaluation and augmentation paraphrase banks,
  5,268,551 and 5,232,386 verified paraphrases, and the fine-tuned models.

The full answers are in
[Answers to the Research Questions](#-answers-to-the-research-questions).

---

## 📑 Table of Contents

**🧭 Part I: The Research**

- [💡 The Problem and the Idea](#-the-problem-and-the-idea)
- [📖 Related Work](#-related-work)
- [❓ Research Questions](#-research-questions)
- [🧭 What Each Axis Answers](#-what-each-axis-answers)
- [🔀 The Two-Phase Design](#-the-two-phase-design)
- [🎁 Contributions](#-contributions)

**📚 Part II: Data**

- [📚 Datasets](#-datasets)
- [🧾 The Role of Each Data Split](#-the-role-of-each-data-split)
- [🔁 The Paraphrase Banks](#-the-paraphrase-banks)

**🧬 Part III: Models**

- [🎯 Why Seven Models](#-why-seven-models)
- [📋 The Model Roster](#-the-model-roster)
- [📝 Notes](#-notes)

**📐 Part IV: Metrics**

- [📐 Evaluation Metrics](#-evaluation-metrics)

**🔩 Part V: Method**

- [🔬 Phase A: Method](#-phase-a-method)
- [📏 K Is Fixed at 75](#-k-is-fixed-at-75)
- [🔨 Phase B: Method](#-phase-b-method)
- [📊 Statistical Tests](#-statistical-tests)
- [🔤 The Decoder Input Layer: Three Corrections and One Verification](#-the-decoder-input-layer-three-corrections-and-one-verification)
- [🧱 Encoding Batch Size: The Bank Is Width-Bound, Not Depth-Bound](#-encoding-batch-size-the-bank-is-width-bound-not-depth-bound)

**🚀 Part VI: Running the Study**

- [🌱 Seeds and Records](#-seeds-and-records)
- [💾 Disk Policy: What Is Deleted, and When](#-disk-policy-what-is-deleted-and-when)
- [🚦 Phase B Gating Is per Seed, Not per Combination](#-phase-b-gating-is-per-seed-not-per-combination)
- [🤖 Eligibility Is Derived, Never Typed](#-eligibility-is-derived-never-typed)
- [🏭 The Arm Jobs Gate Themselves](#-the-arm-jobs-gate-themselves)
- [🔒 What Is Held Fixed](#-what-is-held-fixed)
- [🧪 Verification Performed, and Its Limits](#-verification-performed-and-its-limits)
- [🪜 Order of Operations](#-order-of-operations)

**🪛 Part VII: Tuning as Run**

- [🧮 The Search Rule](#-the-search-rule)
- [📈 Selected Configurations and What Each Search Ran](#-selected-configurations-and-what-each-search-ran)
- [🚨 The Proxy Is a Ranking Device](#-the-proxy-is-a-ranking-device)

**📊 Part VIII: Results**

- [🧭 How to Read This Part](#-how-to-read-this-part)
- [🎨 The Study in One Figure](#-the-study-in-one-figure)
- [🔬 Phase A: The Diagnosis](#-phase-a-the-diagnosis)
- [🔄 What the Flips Look Like](#-what-the-flips-look-like)
- [🔭 Phase A on the Test Splits](#-phase-a-on-the-test-splits)
- [📡 Credibility Next to Confidence](#-credibility-next-to-confidence)
- [🔨 Phase B: The Intervention](#-phase-b-the-intervention)
- [❓ Answers to the Research Questions](#-answers-to-the-research-questions)
- [🧭 Answers by Axis](#-answers-by-axis)
- [📝 Notes on Reading the Numbers](#-notes-on-reading-the-numbers)

**🚧 Part IX: Limitations, Compute and Ethics**

- [🚨 Limitations](#-limitations)
- [💻 Compute and Software](#-compute-and-software)
- [🧭 Ethics and Intended Use](#-ethics-and-intended-use)

**📚 References**

---

# 🧭 Part I: The Research

## 💡 The Problem and the Idea

NLI models score high on standard benchmarks yet flip their predictions under
meaning-preserving rewordings of the same input, a phenomenon documented
across many models and datasets and referred to here as **semantic
inconsistency**. The anchor work for this study, Arakelyan, Liu and Augenstein
(EACL 2024), measured the phenomenon directly: paraphrase a hypothesis while
holding its logical relation to the premise fixed, and a model that scored 90+
percent accuracy on the original pairs answers differently on a
meaning-preserving reword of the same claim.

**Why it matters.** NLI models are used as components of other systems. They
check claims against evidence ([Nie, Chen and Bansal,
2019](https://doi.org/10.1609/aaai.v33i01.33016859)), detect summaries that are
inconsistent with their source ([Laban, Schnabel, Bennett and Hearst,
2022](https://aclanthology.org/2022.tacl-1.10/)), and classify text when few
labeled examples are available ([Laurer, van Atteveldt, Casas and Welbers,
2024](https://doi.org/10.1017/pan.2023.20)). If a prediction depends on the
wording of a sentence, the output of such a system can depend on it too.

Every study of semantic inconsistency in NLI reviewed for this project measures
the SIZE of the problem, at the model's output. Where a source is named, it is
named broadly, as biased training data or the model's opaque internal
procedures (Arakelyan, 2025).
**None of them looks inside the layers of a model fine-tuned for NLI to find
where the inconsistency arises.** Does the inconsistency already
exist inside the model's representations, or does the model represent the
paraphrase and the hypothesis alike and only the final decision differs? The
answer tells what kind of failure this is: if the two representations separate
early, the model already treats two sentences with the same meaning as
different, and if they separate late, they part only close to the decision. The
output alone does not show which of the two happens.

This study answers that question by adapting **Deep k-Nearest Neighbors**
(Papernot and McDaniel, 2018) to semantic inconsistency in Natural Language
Inference.
DkNN was built to make deep networks interpretable by comparing a query's
internal representation, layer by layer, against a labeled bank of training
examples. If the query's neighbors overwhelmingly share its predicted label,
the network's confidence is credible, and if not, the query sits somewhere the
training data does not support. No NLI-inconsistency work reviewed for this
project uses this lens.
The two internal-representation measurements built on it are the center of the
whole study:

<img src="Research-Pipeline/figures/pipeline.png" alt="Figure 1" width="560">

**Figure 1. Overview of the study.** Phase A runs a hypothesis and its paraphrase
through the same model and reads every layer. Layer Distance locates the depth at
which the two representations separate. Credibility measures how strongly
training neighbors support each prediction. Phase B adds paraphrases of
hypotheses chosen by the drop in Credibility (`targeted`), at random (`random`),
or by observed flips (`oracle`, a reference), and compares the arms on the same
evaluation paraphrases. The lines through the layers are schematic.

Phase A runs both lenses across seven models and three datasets to diagnose
where and how the inconsistency arises. Phase B takes the diagnosis
constructive: where Credibility says a paraphrase lands in undercovered
territory, it tests whether targeting augmentation there beats adding the same
amount of data at random. That is the difference between a signal that is merely
correlated with failure and one that is useful for fixing it.

---

## 📖 Related Work

**The fragility of NLI models.** A long line of work shows that high benchmark
accuracy hides brittle behavior. NLI models rely on syntactic heuristics that
fail on the HANS challenge set ([McCoy, Pavlick and Linzen,
2019](https://aclanthology.org/P19-1334/)), and break on sentences that need
simple lexical inferences ([Glockner, Shwartz and Goldberg,
2018](https://aclanthology.org/P18-2103/)), on stress tests ([Naik et al.,
2018](https://aclanthology.org/C18-1198/)) and on semantic fragments
([Richardson, Hu, Moss and Sabharwal,
2020](https://doi.org/10.1609/aaai.v34i05.6397)). All of them read the model at
its output. They establish the problem this study works on, and it takes no
method or metric from them. Two of them also repair what they find with data:
McCoy, Pavlick and Linzen retrain on MNLI plus HANS-style examples, and
Richardson et al. fine-tune briefly on the fragments, which they call
inoculation.

**Measuring semantic inconsistency.** [Arakelyan, Liu and Augenstein
(2024)](https://aclanthology.org/2024.eacl-long.27/) show that NLI models are
sensitive to minor, meaning-preserving surface variations: they generate
rewordings under the condition that the original and the reworded hypothesis
entail each other, and report average performance degradations of 12.92% and
23.71% in- and out-of-domain. Their Relaxed and Strict Fooling Rates are this
study's headline metrics. [Verma, Lal, Sinha, Van Durme and Poliak
(2023)](https://aclanthology.org/2023.acl-short.76/) find that models change their
predictions on 8% to 16% of manually verified paraphrased examples. [Jang, Kwon
and Lukasiewicz (2021)](https://arxiv.org/abs/2108.06665) show that training on
paraphrase identification as a second task makes predictions more consistent. [Srikanth, Carpuat and Rudinger
(2024)](https://aclanthology.org/2024.tacl-1.63/) ask how often errors in natural
language reasoning are due to paraphrastic variability and define
Paraphrastic Consistency. [SpaceNLI](https://aclanthology.org/2023.naloma-1.2/)
(Abzianidze, Zwarts and Winter, 2023) and [MERGE](https://aclanthology.org/2026.blackboxnlp-1.53/)
(Zgreabăn, Deoskar and Abzianidze, 2026) evaluate a model by whether it answers
a whole pattern of variants correctly, the source of Pattern Accuracy. [Wu and
Last (2025)](https://aclanthology.org/2025.emnlp-main.1152/) test transitive
self-consistency without gold labels, at the output. Credibility shares the
property of needing no gold label, but reads the model's layers. All of
these measure HOW OFTEN a model is inconsistent. None of them looks inside the
model to ask where the inconsistency comes from. [Han, Rizk and Santosh
(2026)](https://arxiv.org/abs/2604.01639) do look inside the model, but at large
language models that solve math word problems, and find that answers that flip
diverge at earlier layers than answers that do not. Where in a model fine-tuned
for NLI the inconsistency arises is the question this study adds.

**Deep k-Nearest Neighbors.** [Papernot and McDaniel
(2018)](https://arxiv.org/abs/1803.04765) introduced DkNN to make deep networks
interpretable and robust: a query's representation at every layer is compared
with a labeled bank of training examples, and a prediction is credible when
the neighbors agree with it. They set K = 75 by a grid search. [Wallace, Feng
and Boyd-Graber (2018)](https://aclanthology.org/W18-5416/) applied DkNN to text
classification, SNLI among six datasets, with K = 75 neighbors at each layer and
an uncalibrated score they call conformity, the percentage of nearest neighbors
belonging to the predicted class. Their use is interpretation: the drop in
conformity when a word is removed ranks that word's importance, and on SNLI
they read only the two fully connected layers. They do not measure whether NLI
predictions survive paraphrasing, do not locate across layers where a
paraphrase separates from its hypothesis, and do not change training. [Rajani,
Krause, Yin, Niu, Socher and Xiong (2020)](https://arxiv.org/abs/2010.09030) search
for the neighbors of NLI examples in the last layer alone. They use them to find
spurious associations and mislabeled training examples, and to replace
predictions that have low confidence. They do not measure consistency under
paraphrasing or compare layers either. [Sitawarin and
Wagner (2019)](https://doi.org/10.1109/SPW.2019.00014) and [AdvKnn](https://arxiv.org/abs/1911.06591)
(Li et al., 2019) reuse K = 75 in their own DkNN work, and [Xiong et al.
(2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d826f5aadb26db488b8686097ceea2d1-Abstract-Conference.html) report that performance first improves with the
neighbor count and then deteriorates once the neighborhood stops being local.
[Ulanovski, Blyachman and Bechler-Speicher
(2026)](https://neurips.cc/virtual/2026/poster/150649) show that adding the
geometry of the intermediate layers to an LLM's final representation improves
classification over the final layer alone, which supports reading every layer
rather than the last one. [Arakelyan
(2025)](https://arxiv.org/abs/2504.02577) identifies sources of reasoning
inconsistency in deep models, among them opaque internal procedures and biases
in the training data, and proposes ways to detect and mitigate it. Phase B is a
mitigation of that kind, through training data. The data-side repairs in the
reviewed work choose what to add by the phenomenon under study or by the data
itself. [Swayamdipta et al. (2020)](https://aclanthology.org/2020.emnlp-main.746/)
read a signal from the model during training, its confidence in the true class
and how much it varies, to tell which training examples contribute most to
generalization. Phase B chooses which hypotheses to augment by a signal read from
the layers of the trained model. No work reviewed here applies DkNN to NLI inconsistency. This study adapts it, with one stated change to the credibility
definition ([Evaluation Metrics](#-evaluation-metrics)).

**The NLI corpora.** [SNLI](https://aclanthology.org/D15-1075/) (Bowman,
Angeli, Potts and Manning, 2015), [MultiNLI](https://aclanthology.org/N18-1101/)
(Williams, Nangia and Bowman, 2018) and [Adversarial
NLI](https://aclanthology.org/2020.acl-main.441/) (Nie, Williams, Dinan, Bansal,
Weston and Kiela, 2020) are the three most frequent datasets across the
reviewed literature ([Datasets](#-datasets)).

**The models.** BERT ([Devlin, Chang, Lee and Toutanova,
2019](https://aclanthology.org/N19-1423/)), RoBERTa ([Liu et al.,
2019](https://arxiv.org/abs/1907.11692)), DeBERTa ([He, Liu, Gao and Chen,
2021](https://arxiv.org/abs/2006.03654)), ModernBERT ([Warner et al.,
2025](https://aclanthology.org/2025.acl-long.127/)), Qwen3 ([Yang et al.,
2025](https://arxiv.org/abs/2505.09388)) and Mistral 7B ([Jiang et al.,
2023](https://arxiv.org/abs/2310.06825)). Two cells start from published MNLI
checkpoints, `FacebookAI/roberta-large-mnli` and `microsoft/deberta-large-mnli`,
whose model cards cite the RoBERTa and DeBERTa papers. The Hugging Face page of
every checkpoint the study uses is listed in [References](#-references)
([The Model Roster](#-the-model-roster)).

**Paraphrase generation and verification.** The paraphrases are generated by a
T5-base model ([Raffel et al., 2020](https://jmlr.org/papers/v21/20-074.html))
fine-tuned for paraphrasing ([Vorobev and Kuznetsov,
2023a](https://huggingface.co/humarin/chatgpt_paraphraser_on_T5_base)) on
paraphrases that OpenAI's gpt-3.5-turbo wrote for Quora, SQuAD 2.0 and CNN news
texts ([Vorobev and Kuznetsov,
2023b](https://huggingface.co/datasets/humarin/chatgpt-paraphrases)). No GPT
model takes part in this study itself: gpt-3.5-turbo only produced the
generator's training data, before this study. The paraphrases are verified by
an NLI classifier ([Laurer, van Atteveldt, Casas and Welbers,
2024](https://doi.org/10.1017/pan.2023.20)), a DeBERTaV3-large ([He, Gao and
Chen, 2023](https://arxiv.org/abs/2111.09543)) fine-tuned on MultiNLI,
FEVER-NLI ([Nie, Chen and Bansal, 2019](https://doi.org/10.1609/aaai.v33i01.33016859)),
ANLI, LingNLI ([Parrish et al.,
2021](https://aclanthology.org/2021.findings-emnlp.421/)) and WANLI ([Liu,
Swayamdipta, Smith and Choi, 2022](https://aclanthology.org/2022.findings-emnlp.508/))
([The Paraphrase Banks](#-the-paraphrase-banks)).

**NLI and decoder LLMs.** [Madaan, Esiobu, Stenetorp, Plank and Hupkes
(2025)](https://aclanthology.org/2025.naacl-long.466/) show that NLI still discriminates
between large language models of different scale and quality, evaluating
base models of two independent families, Llama 3.1 and Mistral. [Yousefiramandi
and Cooney (2026)](https://arxiv.org/abs/2512.12677) show that a linear
classification head over a causal LLM's final-token embedding is a competitive
way to fine-tune it for classification, the mechanism this study uses for its
decoders ([The Model Roster](#-the-model-roster)).

**Significance testing.** [Dror, Baumer, Shlomov and Reichart
(2018)](https://aclanthology.org/P18-1128/) set out how to match a statistical
test to the measure and the data design, the basis of
[Statistical Tests](#-statistical-tests). The tests themselves are McNemar's
test for paired binary outcomes ([McNemar,
1947](https://doi.org/10.1007/BF02295996)), the bootstrap ([Efron,
1979](https://doi.org/10.1214/aos/1176344552)) in the paired form standard in
NLP evaluation ([Koehn, 2004](https://aclanthology.org/W04-3250/)), and the sign
test ([Dixon and Mood, 1946](https://doi.org/10.2307/2280577)).

**Training and tuning.** Every model is fine-tuned with PyTorch ([Paszke et al.,
2019](https://arxiv.org/abs/1912.01703)) and Hugging Face Transformers ([Wolf et
al., 2020](https://aclanthology.org/2020.emnlp-demos.6/)), with AdamW
([Loshchilov and Hutter, 2019](https://arxiv.org/abs/1711.05101)) or, for the
two decoders, Adafactor ([Shazeer and Stern,
2018](https://proceedings.mlr.press/v80/shazeer18a.html)). Hyperparameters are searched with
Optuna ([Akiba, Sano, Yanase, Ohta and Koyama,
2019](https://arxiv.org/abs/1907.10902)), with the TPE sampler ([Bergstra,
Bardenet, Bengio and Kégl,
2011](https://proceedings.nips.cc/paper_files/paper/2011/hash/86e8f7ab32cfd12577bc2619bc635690-Abstract.html))
and a median stopping rule ([Golovin, Solnik, Moitra, Kochanski, Karro and
Sculley, 2017](https://research.google/pubs/pub46180/))
([Part VII](#-part-vii-tuning-as-run)).

### 🧾 What Each Work Contributes

| Work | What this study takes from it |
|---|---|
| Arakelyan, Liu and Augenstein (2024), the anchor paper | The phenomenon, the protocol (reword the hypothesis, keep only pairs the model classifies correctly, require that a hypothesis and its rewording entail each other), and the Relaxed and Strict Fooling Rates |
| Srikanth, Carpuat and Rudinger (2024) | Paraphrastic Consistency |
| Abzianidze, Zwarts and Winter (2023), Zgreabăn, Deoskar and Abzianidze (2025, 2026) | Pattern Accuracy, and the 90 percent quality threshold of the MERGE preprint (2025) |
| Papernot and McDaniel (2018) | The DkNN mechanism, layer-wise nearest-neighbor voting against the training set, the Credibility this study adapts, and K = 75 |
| Sitawarin and Wagner (2019), Li, Chen, He and Xue (2019) | Precedent for keeping K = 75 in later DkNN work |
| Wallace, Feng and Boyd-Graber (2018) | Precedent for DkNN on text, SNLI included, with K = 75 and an uncalibrated score (their conformity). Their use is word-level interpretation, not inconsistency |
| Xiong et al. (2023) | The locality limit on the neighbor count, the counterweight to K = 75 |
| Ulanovski, Blyachman and Bechler-Speicher (2026) | Support for reading every layer rather than the last one only |
| Bowman et al. (2015), Williams et al. (2018), Nie et al. (2020) | The three corpora |
| Madaan, Esiobu, Stenetorp, Plank and Hupkes (2025) | NLI as a test of decoder LLMs, and the precedent for two decoder families evaluated as base models |
| Yousefiramandi and Cooney (2026) | Last-token pooling with a linear head, for classification with a causal LLM |
| Dror, Baumer, Shlomov and Reichart (2018) | Matching each statistical test to the measure and the data design |
| McCoy et al. (2019), Glockner et al. (2018), Naik et al. (2018), Richardson et al. (2020) | Context only. They establish that benchmark accuracy hides brittle behavior, and no method or metric is taken from them |
| Verma et al. (2023), Jang, Kwon and Lukasiewicz (2021) | Context only. The size of paraphrase inconsistency in NLI, and a repair by a second training task. Not used |
| Laban, Schnabel, Bennett and Hearst (2022) | Context only. An example of a system that uses NLI models, to find inconsistent summaries |
| Han, Rizk and Santosh (2026) | Context only. A look inside the layers at flips under rewording, in LLMs on math problems |
| Rajani et al. (2020) | Context only. Nearest neighbors for NLI models, in the last layer alone |
| Swayamdipta et al. (2020) | Context only. Judging training examples by a signal from the model, during training |
| Wu and Last (2025) | Context only. A consistency measure without gold labels, read at the output. Not used |
| Arakelyan (2025) | Context only. The framing of reasoning inconsistency and its mitigation, which Phase B pursues through training data |
| Gururangan et al. (2018), Poliak et al. (2018), Rudinger, May and Van Durme (2017) | Context only. Known biases of the corpora, cited in [Ethics and Intended Use](#-ethics-and-intended-use) |

Every work cited in this document is listed with its link in
[References](#-references).

---

## ❓ Research Questions

**Main question.** Does the semantic inconsistency of NLI models arise already
in their internal representations, not only in the final output?

| # | Secondary question | Answered by |
|---|--------------------|-------------|
| Q1 | Is low Credibility associated with semantic inconsistency? | Phase A, Deep k-NN Credibility |
| Q2 | In which layer region is the problem most pronounced, and what does that imply? | Phase A, Layer Distance |
| Q3 | Can Credibility serve as a signal for targeted model improvement? | Phase B |

The seven models are chosen so that four further questions each get a
controlled answer, the axes below. The answers to all of them are collected in
[Answers to the Research Questions](#-answers-to-the-research-questions) and
[Answers by Axis](#-answers-by-axis).

## 🧭 What Each Axis Answers

| Axis | Models involved | The question it answers |
|------|----------------|-------------------------|
| **Base roster** | BERT-base, RoBERTa-large, DeBERTa-large | The finding itself, over three encoders of different capacity and pretraining |
| **Depth** | DeBERTa-large to DeBERTa-xlarge | Does the finding hold when layer count doubles inside one family, with pretraining paradigm and hidden width held constant? |
| **Generation** | RoBERTa-large to ModernBERT-large | Is the finding a real property, or a residue of 2019-era pretraining? Same parameter class, five years apart. |
| **Architecture** | Qwen3-8B-Base, Mistral-7B-v0.3 | Does the finding survive the move from bidirectional encoder to unidirectional decoder? |
| **Family** | Qwen3-8B-Base vs Mistral-7B-v0.3 | Within decoders, is it a property of the architecture or of one pretraining corpus? |

Seven models across three corpora give **21 model-dataset combinations**.

---

## 🔀 The Two-Phase Design

**Phase A: diagnosis.** Every model-dataset combination is fine-tuned (or
loaded from a published checkpoint), then examined through the two internal
lenses: does a paraphrase's Credibility drop relative to its hypothesis's, and
at which layer does the distance between the two representations cross a
data-derived threshold? Credibility yields a verdict (`generalization`,
`representation` or `classifier`, or `no_problem` when no paraphrase flips)
that says what kind of problem is present
and whether it is the kind Phase B's instrument can address.

**Phase B: constructive test.** For every seed whose Phase A verdict is
`generalization`, Phase B asks whether augmenting training with paraphrases of
the hypotheses Credibility flagged as vulnerable beats augmenting with the same
amount of data chosen at random. If it does, the signal is not merely correlated
with failure, it is useful for fixing it.

Both phases share the same 21 model-dataset combinations, the same five seeds,
the same fine-tuned starting weights per seed, the same evaluation paraphrases
and the same metric code. Nothing about Phase B's measurement differs from Phase
A's except what training data each arm added. That is by design, so that any difference
in outcome is attributable to that one variable.

---

## 🎁 Contributions

**Scientific.**

- **A new lens on semantic inconsistency in NLI.** DkNN Credibility and Layer
  Distance, adapted to NLI, locate where inside a model a hypothesis and its
  paraphrase part ways and whether the paraphrase lands where the training data
  is thin, not only how often the answer flips.
- **A diagnosis over seven models, three corpora and five seeds.** No model
  encodes a hypothesis and its flipping paraphrase apart from the start. In 13
  of the 15 encoder combinations the split comes in the upper third of the
  network, at the decision layers, and in all six decoder combinations in the
  middle third. Credibility predicts which hypotheses' paraphrases flip in all
  105 runs
  ([Results](#-part-viii-results)).
- **A repair guided by that diagnosis.** Augmenting the hypotheses Credibility
  flags beats augmenting the same number of random hypotheses in all 20
  eligible combinations and all 99 seeds, with no systematic loss of accuracy.

**Released artifacts.** The models and the banks are on
[Hugging Face](https://huggingface.co/Lidor-Mashiach), in two collections, one
for the models and one for the banks. The two tables after this one link each
model and each bank.

| Artifact | What it holds | Link |
|---|---|---|
| Fine-tuned models | the fine-tuned weights of the 19 in-project model-dataset cells | [Models collection](https://huggingface.co/collections/Lidor-Mashiach/opening-the-black-box-nli-models-6b2994274c9941072a5c4273) |
| Evaluation paraphrase banks | 5,268,551 verified paraphrases over 1,104,934 training hypotheses of SNLI, MultiNLI and ANLI | [Banks collection](https://huggingface.co/collections/Lidor-Mashiach/opening-the-black-box-paraphrase-banks-6b299427fdb068b6a11788d3) |
| Augmentation banks | 5,232,386 verified paraphrases over the 1,085,056 hypotheses the evaluation banks hold, none repeating an evaluation paraphrase of the same hypothesis | [Banks collection](https://huggingface.co/collections/Lidor-Mashiach/opening-the-black-box-paraphrase-banks-6b299427fdb068b6a11788d3) |
| Code | the full pipeline, configurations, tuned hyperparameters and per-seed records. The role of each folder: [Repository Structure](README.md#-repository-structure) | [GitHub repository](https://github.com/Lidor-Mashiach/Opening-the-Black-Box-NLI) |

**Fine-tuned models, one per cell.** The two published checkpoints are not
released again, so their cells link to the original.

| Model | SNLI | MNLI | ANLI |
|---|---|---|---|
| BERT-base | [NLI-DkNN-BERT-base-SNLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-BERT-base-SNLI) | [NLI-DkNN-BERT-base-MNLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-BERT-base-MNLI) | [NLI-DkNN-BERT-base-ANLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-BERT-base-ANLI) |
| RoBERTa-large | [NLI-DkNN-RoBERTa-large-SNLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-RoBERTa-large-SNLI) | published, [`FacebookAI/roberta-large-mnli`](https://huggingface.co/FacebookAI/roberta-large-mnli) | [NLI-DkNN-RoBERTa-large-ANLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-RoBERTa-large-ANLI) |
| DeBERTa-large | [NLI-DkNN-DeBERTa-large-SNLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-DeBERTa-large-SNLI) | published, [`microsoft/deberta-large-mnli`](https://huggingface.co/microsoft/deberta-large-mnli) | [NLI-DkNN-DeBERTa-large-ANLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-DeBERTa-large-ANLI) |
| DeBERTa-xlarge | [NLI-DkNN-DeBERTa-xlarge-SNLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-DeBERTa-xlarge-SNLI) | [NLI-DkNN-DeBERTa-xlarge-MNLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-DeBERTa-xlarge-MNLI) | [NLI-DkNN-DeBERTa-xlarge-ANLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-DeBERTa-xlarge-ANLI) |
| ModernBERT-large | [NLI-DkNN-ModernBERT-large-SNLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-ModernBERT-large-SNLI) | [NLI-DkNN-ModernBERT-large-MNLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-ModernBERT-large-MNLI) | [NLI-DkNN-ModernBERT-large-ANLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-ModernBERT-large-ANLI) |
| Qwen3-8B-Base | [NLI-DkNN-Qwen3-8B-Base-SNLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-Qwen3-8B-Base-SNLI) | [NLI-DkNN-Qwen3-8B-Base-MNLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-Qwen3-8B-Base-MNLI) | [NLI-DkNN-Qwen3-8B-Base-ANLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-Qwen3-8B-Base-ANLI) |
| Mistral-7B-v0.3 | [NLI-DkNN-Mistral-7B-v0.3-SNLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-Mistral-7B-v0.3-SNLI) | [NLI-DkNN-Mistral-7B-v0.3-MNLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-Mistral-7B-v0.3-MNLI) | [NLI-DkNN-Mistral-7B-v0.3-ANLI](https://huggingface.co/Lidor-Mashiach/NLI-DkNN-Mistral-7B-v0.3-ANLI) |

**Paraphrase banks, one per corpus.** Each bank keeps up to five verified
paraphrases per hypothesis: 12 candidates from
`humarin/chatgpt_paraphraser_on_T5_base`, a length ratio of 0.6 to 1.5 against
the hypothesis, and two checks by
`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, mutual entailment
and the gold label kept with the premise. The evaluation bank is built over
every train hypothesis, and the augmentation bank over the hypotheses the
evaluation bank holds, so each mean is over its own set. A hypothesis with no
verified paraphrase counts as zero in its mean. How they were built and
verified: [The Paraphrase Banks](#-the-paraphrase-banks).

| Corpus | Evaluation bank | Augmentation bank | Train hypotheses | Held by the evaluation bank | Evaluation paraphrases | Augmentation paraphrases |
|---|---|---|---:|---:|---:|---:|
| SNLI | [NLI-DkNN-SNLI-paraphrase-bank](https://huggingface.co/datasets/Lidor-Mashiach/NLI-DkNN-SNLI-paraphrase-bank) | [NLI-DkNN-SNLI-augmentation-bank](https://huggingface.co/datasets/Lidor-Mashiach/NLI-DkNN-SNLI-augmentation-bank) | 549,367 | 533,653 | 2,552,844 (4.647 per train hypothesis) | 2,528,991 (4.739 per held hypothesis) |
| MNLI | [NLI-DkNN-MNLI-paraphrase-bank](https://huggingface.co/datasets/Lidor-Mashiach/NLI-DkNN-MNLI-paraphrase-bank) | [NLI-DkNN-MNLI-augmentation-bank](https://huggingface.co/datasets/Lidor-Mashiach/NLI-DkNN-MNLI-augmentation-bank) | 392,702 | 390,008 | 1,923,315 (4.898 per train hypothesis) | 1,915,955 (4.913 per held hypothesis) |
| ANLI | [NLI-DkNN-ANLI-paraphrase-bank](https://huggingface.co/datasets/Lidor-Mashiach/NLI-DkNN-ANLI-paraphrase-bank) | [NLI-DkNN-ANLI-augmentation-bank](https://huggingface.co/datasets/Lidor-Mashiach/NLI-DkNN-ANLI-augmentation-bank) | 162,865 | 161,395 | 792,392 (4.865 per train hypothesis) | 787,440 (4.879 per held hypothesis) |

**Why releasing the banks matters.** Studies of paraphrase robustness have each
generated their own paraphrases, with different generators, different filters
and different numbers of variants per item, so their absolute numbers cannot be
compared with one another ([Evaluation Metrics](#-evaluation-metrics)). The
banks released here are verified (mutual entailment, label preservation, no
duplicates) and are built over every training hypothesis of the three most
used NLI corpora. Later work can measure on the same paraphrases, so results become
comparable across papers rather than only within one.

**Release terms.** Every bank keeps the license of the corpus it is built from:
SNLI is CC BY-SA 4.0, MultiNLI is distributed under its own mix of permissive
licenses, and ANLI is CC BY-NC 4.0, so the ANLI banks are for non-commercial
use. Every model keeps the license of its base model, Apache 2.0 or MIT, and
its card names the corpus it was fine-tuned on. As a precaution, the models
fine-tuned on ANLI are also marked for non-commercial use, since ANLI's license
is non-commercial. Every bank and model card cites the corpus, the base model
and the generator and verifier it depends on.

---

# 📚 Part II: Data

## 📚 Datasets

Three corpora, kept strictly separate throughout: never merged, never mixed
into a single training pool. Chosen as the three most frequent datasets across
the reviewed literature, and together they span a genuine difficulty range:

| Dataset | Difficulty | What it is | Source paper |
|---------|-----------|-----------|---------------|
| SNLI | Easiest | Image-caption pairs, hypotheses crowd-written | Bowman, Angeli, Potts and Manning (2015), EMNLP |
| MNLI | Medium | Ten genres of written and spoken English | Williams, Nangia and Bowman (2018), NAACL-HLT |
| ANLI | Hardest | Built adversarially, human-and-model-in-the-loop, rounds R1-R3 concatenated | Nie, Williams, Dinan, Bansal, Weston and Kiela (2020), ACL |

| | SNLI | MNLI | ANLI |
|---|---:|---:|---:|
| Mean hypothesis length (train) | 7.42 words | 9.97 words | 9.60 words |

Hypothesis length lines up with almost every difference between the corpora in
the paraphrase banks below. A short sentence has fewer valid ways to be
reworded, which fits SNLI being the hardest corpus to paraphrase and MNLI the
easiest. The link is observed, not tested.

**Split sizes.** Every count is the number of labeled pairs the pipeline loads.
Pairs without a gold label (SNLI marks them -1) are removed from every split
before anything else runs, which is why SNLI's counts sit below its distributed
550,152 / 10,000 / 10,000.

| Split | SNLI | MNLI | ANLI | What it is |
|---|---:|---:|---:|---|
| Train | 549,367 | 392,702 | 162,865 | the official training split, used in full |
| Validation | 9,842 | 9,815 | 3,200 | SNLI's development set, MNLI's matched development set, ANLI's development rounds R1-R3 combined |
| Test | 9,824 | 9,832 | 3,200 | SNLI's test set, MNLI's mismatched development set, ANLI's test rounds R1-R3 combined |
| Optuna proxy, train | 50,000 | 50,000 | 50,000 | a seeded random sample of the train split, the rows each tuning trial trains on |
| Optuna proxy, validation | 5,000 | 5,000 | 3,200 | a seeded random sample of the validation split, the rows each trial is scored on. ANLI's validation split is smaller than 5,000, so all of it is used |

MNLI publishes no labeled test set, so this study follows common practice: the
matched development set serves as validation and the mismatched development
set, whose genres do not appear in training, as the held-out test. ANLI's rounds
hold 1,000, 1,000 and 1,200 pairs, in development and in test alike.

**Nothing from validation or test reaches training.**

- In-project fine-tuning reads the full train split, in Phase A and in every
  Phase B arm. A Phase B arm adds augmentation rows, which are paraphrases of
  train hypotheses. The Optuna proxy is a sample of the same train split.
- Validation is read for two things only: scoring tuning trials and reporting
  validation accuracy.
- Test is read after training, to report test accuracy. It chooses no
  hyperparameter, no threshold, no K and no verdict.
- Both paraphrase banks are built from train hypotheses only, so no validation
  or test sentence is ever paraphrased, measured or added to training.

**Why never merged.** A model trained on SNLI, MNLI, FEVER-NLI (Nie, Chen and
Bansal, 2019) and ANLI together (a common practice in the literature, and how
most published multi-corpus
accuracy figures are obtained) would make it impossible to attribute a result
to any one dataset's difficulty or genre, and would break the study's core
comparison: the same architecture, trained separately on each corpus and
diagnosed separately on each. Every accuracy figure in this document is
therefore a single-dataset number, and where a stronger multi-corpus figure
exists in the literature it is noted for calibration, never as the target to
beat.

## 🧾 The Role of Each Data Split

Every number of Phase A and Phase B, accuracy aside, comes from the TRAIN split.
Validation and test each have a narrow job, and neither feeds any decision the
measurements depend on.

| Split | Used for | Never used for |
|---|---|---|
| **Train** | fine-tuning, the filter (only correctly classified rows enter the bank), the DkNN bank, every paraphrase measurement (RFR, SFR, PC, PA, Credibility, layer distance), the diagnosis, the Phase B augmentation | - |
| **Validation** | the Optuna objective (accuracy on the tuning proxy, Part VII) and the reported validation accuracy | any consistency measurement, the bank, the diagnosis |
| **Test** | reported test accuracy, once in Phase A and again for every Phase B arm, and the repeat of the consistency and layer distance measurements on unseen hypotheses ([Phase A on the Test Splits](#-phase-a-on-the-test-splits)), and of Credibility on them ([Credibility Next to Confidence](#-credibility-next-to-confidence)) | training, filtering, K, the diagnosis, any decision |

The size and source of every split are in [Datasets](#-datasets).

The "validation" and "held-out test portion" that Step-3 and the diagnosis
print are NOT these splits. Both banks are built over the train split only
([The Paraphrase Banks](#-the-paraphrase-banks)), so every paraphrase row, and every portion of them the diagnosis
holds out, is derived from training hypotheses.

### ✅ Test accuracy is the guardrail

Consistency alone can be won by a useless model: one that always answers the
same label never flips, and scores a fooling rate of zero. A drop in
inconsistency counts as an improvement only if held-out accuracy holds. Test
accuracy is therefore reported beside every fooling rate, as the check that the
repair was not bought with accuracy, and it shows that each model is competent
on the standard benchmark, which a reviewer will look for.

### 📉 The train-test gap is not a defect to fix

Example, Qwen3-8B x ANLI, seed 1238762169: of the 161,395 training hypotheses
that have paraphrases, the filter step finds 160,897 classified correctly
(99.69%), against validation accuracy 0.7306 and test accuracy 0.7075.

- **The gap alone is not harmful overfitting.** Near-perfect train accuracy is
  the normal regime for a large fine-tuned model. Harmful overfitting means
  held-out accuracy below what the model could reach, and that is what the
  Optuna search, maximizing validation accuracy, controls.
- **Validation and test agree** (0.7306 against 0.7075): the model generalizes
  consistently to data it never saw.
- **The gap is largest on ANLI by construction**: its examples were collected
  adversarially against strong models.
- **The right check is against published results on the same benchmark.** Nie
  et al. (2020) report RoBERTa trained on ANLI alone at 71.3 / 43.3 / 43.0 on
  the three test rounds (Table 6), which pools to 51.9 over the 3,200 test
  pairs (1,000 / 1,000 / 1,200 per round), and at 53.7 on the combined test
  when SNLI, MNLI and FEVER-NLI are added to the training data (Table 3). The
  paper does not state the model size, and the authors' [ANLI
  leaderboard](https://github.com/facebookresearch/anli) lists the Table 3
  model as RoBERTa Large.
  This study's RoBERTa-large, trained on ANLI alone, reaches 0.551 and
  BERT-base 0.494 (five-seed means, [Part VIII](#-part-viii-results)).
- **No regularization is added beyond the tuned recipe, deliberately.** Weight
  decay and label smoothing are searched like the other hyperparameters
  ([Part VII](#-part-vii-tuning-as-run)), and nothing is added on top. The
  object of study is the model as it is normally trained, the same object the reviewed fragility
  studies measure. And DkNN's reference bank is the training set by design
  (Papernot and McDaniel, 2018). Here it holds the training rows the model
  classifies correctly.
- **Regularization as a TREATMENT** for decision-boundary inconsistency is a
  separate, future direction, not a correction this experiment needs.

### 📝 For the paper

One sentence: the training protocol, with hyperparameters searched by Optuna on
validation and held-out test accuracy reported for every combination
([Part VIII](#-part-viii-results)) and, on ANLI, set against the published reference above.

---

## 🔁 The Paraphrase Banks

Both phases depend on paraphrases whose meaning and logical relation to the
premise are verified, not merely fluent. Two static, model-independent banks
are built once per dataset, before either phase runs, and stored in
`Datasets/<dataset>/paraphrases/`. Full detail:
[`setup-files/Paraphrase-Generator/README.md`](setup-files/Paraphrase-Generator/README.md).

| Term | What it is | Role |
|------|-----------|------|
| **hypothesis** | the original sentence from the dataset | the anchor |
| **evaluation paraphrase** | `paraphrase_bank.csv`, up to five per hypothesis | TESTED on in both phases, never trained on |
| **augmentation paraphrase** | `augmentation_bank.csv`, up to five per hypothesis the evaluation bank holds | TRAINED on in Phase B, never tested on |

**Two banks, two jobs.** The evaluation bank is the study's measuring
instrument. Every consistency number in both phases is read on it (RFR, SFR,
PC and PA, and the Credibility and layer distance of every paraphrase), so it
stays fixed, and no model ever trains on it. The augmentation bank is the
repair material. It exists only for Phase B, which asks whether training on
more paraphrases of the hypotheses Credibility flags makes a model more
consistent. That question needs paraphrases to train on that are not the ones
being tested: training on the evaluation paraphrases themselves would let a
model learn the very sentences it is then measured on, and any improvement
would mean nothing. So the same process runs twice and its two outputs are kept
apart, one to measure and one to train.

**The pipeline, per hypothesis, over every hypothesis in the train split (no
sampling):**

| Stage | What happens |
|-------|--------------|
| 1. Generate | 12 candidate rewordings via `humarin/chatgpt_paraphraser_on_T5_base` (Vorobev and Kuznetsov, 2023a, a T5-base fine-tuned on paraphrases written by gpt-3.5-turbo), nucleus sampling, top-p 0.95 |
| 2. Length gate | Candidate/hypothesis word-count ratio must stay within 0.6-1.5, so difficulty and complexity remain at the hypothesis's own level |
| 3. Double verify | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (Laurer et al., 2024) checks TWO conditions, each by its top-scoring label: (a) hypothesis and candidate mutually entail each other (entailment in both directions), (b) (premise, candidate) still carries the original gold label |
| 4. Retry rounds | Hypotheses short of the target get fresh sampling rounds, up to 6 rounds in all, counting the first, with an early stop after 2 consecutive retry rounds that add nothing |
| 5. Quota | Up to 5 kept per hypothesis, KEPT PARTIAL: a hypothesis yielding 1 to 4 is kept as-is, and only zero-verified hypotheses are absent from the bank |

**No duplicate ever enters.** A per-hypothesis memory of everything already
tried is checked, on a normalized form (lowercase, collapsed whitespace, no
trailing punctuation), before any gate runs. For the evaluation bank it is
seeded with the hypothesis's own text. For the augmentation bank it is seeded
with the hypothesis AND every evaluation paraphrase that hypothesis holds, so
a sentence that is tested on can never be produced for training. Every kept
augmentation row is checked against the evaluation bank again per shard and
once more when the shards are merged, and a single collision stops the build.

### 🆚 The Two Banks Side by Side

| | Evaluation bank | Augmentation bank |
|---|---|---|
| File | `paraphrase_bank.csv` | `augmentation_bank.csv` |
| Used for | measurement, in both phases | training, in Phase B only |
| Never used for | training | measurement |
| Built over | every hypothesis of the train split | every hypothesis the evaluation bank holds |
| Generator, length gate, verifier, retry rounds, quota | the pipeline above | the same pipeline, unchanged |
| Duplicate memory seeded with | the hypothesis | the hypothesis and all of its evaluation paraphrases |
| Rows | 5,268,551 | 5,232,386 |
| Wordings shared with the other bank, for the same hypothesis | 0 | 0 |

The two are one process run twice. They differ in one setting, what the
duplicate memory starts with, and in one use: the first is measured on, the
second is trained on.

Every number below is measured from the finished CSV files.

### 🔁 Paraphrase Ratio

The EVALUATION bank: rewordings that are TESTED on and never trained on. The
target is five per hypothesis, and a partial yield is kept as it is: a
hypothesis that verified three is worth three.

A hypothesis that verified none simply contributes no rows to the bank. It is
not removed from the corpus and nothing about it is deleted. `raw/train.parquet`
is untouched.

#### SNLI Paraphrases

| Paraphrases | Hypotheses | Share |
|---:|---:|---:|
| 5 | 488,001 | 88.83% |
| 4 | 11,159 | 2.03% |
| 3 | 11,262 | 2.05% |
| 2 | 11,186 | 2.04% |
| 1 | 12,045 | 2.19% |
| 0 | 15,714 | 2.86% |
| **Total** | **549,367** | **100%** |
| Mean including the zeros | 4.647 | |
| Mean excluding the zeros | 4.784 | |
| Mean paraphrase length | 8.20 words | |

#### MNLI Paraphrases

| Paraphrases | Hypotheses | Share |
|---:|---:|---:|
| 5 | 378,866 | 96.48% |
| 4 | 3,154 | 0.80% |
| 3 | 2,910 | 0.74% |
| 2 | 2,561 | 0.65% |
| 1 | 2,517 | 0.64% |
| 0 | 2,694 | 0.69% |
| **Total** | **392,702** | **100%** |
| Mean including the zeros | 4.898 | |
| Mean excluding the zeros | 4.931 | |
| Mean paraphrase length | 10.60 words | |

#### ANLI Paraphrases

| Paraphrases | Hypotheses | Share |
|---:|---:|---:|
| 5 | 155,288 | 95.35% |
| 4 | 1,738 | 1.07% |
| 3 | 1,603 | 0.98% |
| 2 | 1,425 | 0.87% |
| 1 | 1,341 | 0.82% |
| 0 | 1,470 | 0.90% |
| **Total** | **162,865** | **100%** |
| Mean including the zeros | 4.865 | |
| Mean excluding the zeros | 4.910 | |
| Mean paraphrase length | 10.50 words | |

**Total: 5,268,551 paraphrases over 1,104,934 train hypotheses.**

---

### ➕ Augmentation Ratio

The AUGMENTATION bank: rewordings that are TRAINED on and never tested on.
Same generator, same gates, same verifier, same target of five. The only
difference is the duplicate memory, which here is seeded with the hypothesis
AND every paraphrase already in the evaluation bank, so a sentence that is
tested on can never be produced here.

These tables are over the hypotheses the evaluation bank holds, since those
are the ones the augmentation pass runs on.

#### SNLI Augmentations

| Augmentations | Hypotheses | Share |
|---:|---:|---:|
| 5 | 482,981 | 90.50% |
| 4 | 12,200 | 2.29% |
| 3 | 11,434 | 2.14% |
| 2 | 10,752 | 2.01% |
| 1 | 9,480 | 1.78% |
| 0 | 6,806 | 1.28% |
| **Total** | **533,653** | **100%** |
| Mean including the zeros | 4.739 | |
| Mean excluding the zeros | 4.800 | |
| Mean augmentation length | 8.23 words | |

#### MNLI Augmentations

| Augmentations | Hypotheses | Share |
|---:|---:|---:|
| 5 | 377,016 | 96.67% |
| 4 | 3,391 | 0.87% |
| 3 | 3,161 | 0.81% |
| 2 | 2,796 | 0.72% |
| 1 | 2,236 | 0.57% |
| 0 | 1,408 | 0.36% |
| **Total** | **390,008** | **100%** |
| Mean including the zeros | 4.913 | |
| Mean excluding the zeros | 4.930 | |
| Mean augmentation length | 10.64 words | |

#### ANLI Augmentations

| Augmentations | Hypotheses | Share |
|---:|---:|---:|
| 5 | 153,776 | 95.28% |
| 4 | 2,093 | 1.30% |
| 3 | 1,903 | 1.18% |
| 2 | 1,616 | 1.00% |
| 1 | 1,247 | 0.77% |
| 0 | 760 | 0.47% |
| **Total** | **161,395** | **100%** |
| Mean including the zeros | 4.879 | |
| Mean excluding the zeros | 4.902 | |
| Mean augmentation length | 10.56 words | |

**Total: 5,232,386 augmentations over the 1,085,056 hypotheses the evaluation banks hold.**

The share of hypotheses that reach the full five lands within two points
between the two builds on every corpus, which is the reassuring result: the second pass is not scraping the bottom of the
barrel after the first one took the easy rewordings.

Mean lengths agree to within a few hundredths of a word between the two banks,
and so does the mean ratio of a paraphrase's length to its hypothesis's (1.128
against 1.131 on SNLI, 1.083 against 1.086 on MNLI, 1.130 against 1.135 on
ANLI), as both passed the same length gate against the same hypothesis.
Neither bank is built to be easier or harder than the other.

---

### 🧪 How the Banks Were Verified

The generator and the merge step each run their own leak check. Those are
necessary but not sufficient: they run inside the code that produced the
banks, so a fault in that code would be invisible to them.

So the finished banks were checked a second time by
`setup-files/Paraphrase-Generator/verify_bank_uniqueness.py`, which **imports
nothing from the pipeline**. It takes a dataset name, derives the paths to
`raw/`, `paraphrase_bank.csv` and `augmentation_bank.csv` from it, reads the
CSV files, and re-derives the answer with its own comparison code.

#### 🎯 The collection, not the pieces

For every hypothesis X, ONE collection is assembled:

```
{ X }  +  { every paraphrase of X }  +  { every augmentation of X }
```

and **every member must differ from every other member**.

This is deliberately one collection rather than separate rules for each bank.
Checking the augmentations only against themselves, or only against the
paraphrases, leaves pairs untested. One collection covers every way a repeat
can occur:

| Collision | Why it would be a fault |
|---|---|
| X == a paraphrase | the bank holds the sentence it was meant to reword |
| X == an augmentation | training sees the original as if it were a variant |
| a paraphrase == an augmentation | **a leak**: a tested sentence inside a training set |
| an augmentation == another augmentation | the same wording weighted twice |
| a paraphrase == another paraphrase | the evaluation bank repeating itself |

Comparison is always WITHIN one hypothesis. Two different hypotheses may share
a wording, and forbidding that would reject valid rows.

#### 🔍 Two passes: raw and normalized

Every pair is compared twice.

**Raw** is exact string equality. It depends on no normalization choice at
all, so it cannot be wrong for a subtle reason.

**Normalized** lowercases, collapses runs of whitespace, and removes trailing
sentence punctuation. Without it these four would count as four different
sentences:

```
A man is playing a guitar
a man is playing a guitar
A man is playing a guitar.
A man  is playing   a guitar
```

They are one sentence. A leak could otherwise pass through on casing or a
final period alone.

Both passes are required. Raw alone is too permissive. Normalized alone would
trust a single normalization rule with no independent floor beneath it.

The hypothesis text is also checked against `raw/train.parquet`, so a bank
that drifted from the frozen corpus is caught rather than assumed correct.

#### ✅ Full, never sampled

Every hypothesis, every row of both banks.

| | SNLI | MNLI | ANLI |
|---|---:|---:|---:|
| Collections checked | 533,653 | 390,008 | 161,395 |
| Members compared | 5,615,488 | 4,229,278 | 1,741,227 |
| Collections containing a duplicate | **0** | **0** | **0** |
| Duplicate pairs | **0** | **0** | **0** |
| Hypothesis text differing between banks | 0 | 0 | 0 |
| Hypothesis text differing from `raw/` | 0 | 0 | 0 |

**11,585,993 members compared across 1,085,056 collections, and not one
duplicate.** The evaluation paraphrases and the augmentation paraphrases are disjoint by
construction and now by independent measurement.

This uniqueness check was itself tested against twelve deliberately poisoned bank
pairs: one per collision type above, in both raw and normalized form, plus a
drifted hypothesis and an unmatched pair_id. All twelve were caught, and the
inverse case (the same wording under a DIFFERENT hypothesis, which is
legitimate) was correctly passed.

#### 🧵 Similar wording is expected

Every paraphrase has to entail its hypothesis and be entailed by it, so it must
keep the same details and the same story. Up to ten such sentences for one
hypothesis naturally share words. The question is therefore not whether the two
banks share words, but whether the augmentation paraphrases are closer to the
evaluation paraphrases than these are to each other. They are not.

The similarity of two sentences is the number of distinct words in both of them,
divided by the number of distinct words in either. Each paraphrase is compared
with the evaluation paraphrases of its hypothesis, over both banks in full
([`bank_similarity.csv`](Research-Pipeline/Flip-Analysis/results/bank_similarity.csv)):

| | SNLI | MNLI | ANLI |
|---|---:|---:|---:|
| Mean similarity, augmentation to evaluation | 0.36 | 0.35 | 0.42 |
| Mean similarity, evaluation to evaluation | 0.37 | 0.35 | 0.43 |
| The closest is at 0.8 or more, augmentation to evaluation | 8.6% | 7.4% | 13.9% |
| The closest is at 0.8 or more, evaluation to evaluation | 8.2% | 6.9% | 13.5% |
| Same words in the same order, augmentation to evaluation | 0.17% | 0.16% | 0.30% |
| Same words in the same order, evaluation to evaluation | 0.16% | 0.16% | 0.29% |

In the last two rows the two sentences differ only in punctuation inside the
sentence, such as a comma, which the uniqueness check counts as a difference.
The rows on the closest paraphrase compare an augmentation paraphrase with up to
five sentences and an evaluation paraphrase with up to four, which is why the
first is slightly higher.

### 🦺 Why the Banks Are Sound and Do Not Bias the Study

Adding generated sentences to an experiment invites two fair questions: does
the procedure carry information it should not, and does it tilt the comparison
toward the expected answer? It does neither, for these reasons.

- **Train split only.** Both banks paraphrase train hypotheses and nothing
  else. No validation or test sentence is ever paraphrased, so the banks carry
  no information from the held-out splits, and training on them in Phase B is
  ordinary data augmentation of the training set. Phase B needs this as well: it
  selects hypotheses by their evaluation paraphrases and adds their augmentation
  paraphrases to the training data. The cost is that consistency is measured on
  examples that the model was trained on.
- **Independent of the models under study.** The generator and the verifier
  are fixed public models, and neither is one of the seven. The banks are built
  once, and their construction reads no study model, so no study model's
  behavior shaped which paraphrases exist.
- **The conditions follow the literature, and add to it.** Mutual entailment
  between the hypothesis and its paraphrase is the condition Arakelyan, Liu and
  Augenstein (2024) set for theirs. This study adds two more: the premise must
  still carry the gold label, and the paraphrase must stay within 0.6 to 1.5
  times the hypothesis's length.
- **Identical material for every model and every arm.** All seven models and
  all five seeds are measured on the same evaluation paraphrases, and the
  `targeted`, `random` and `oracle` arms all draw their added rows from the same
  augmentation bank. The study's claims are comparisons, between models and
  between arms, and both sides of every comparison see the same sentences.
- **Verifier errors cannot favor one arm.** An automatic verifier can keep a
  candidate whose meaning drifted, or reject a valid one. The first would raise
  fooling rates and the second could lower them, but either error sits in the
  shared material, so every arm of a model faces it alike. Every flip the study
  counts is on a paraphrase that a strong NLI model outside the study judged
  equivalent to its hypothesis and faithful to the gold label.
- **The verifier and the DeBERTa study models are different models.** The
  verifier is built on DeBERTaV3, and two study models, DeBERTa-large and
  DeBERTa-xlarge, are DeBERTa v1. DeBERTaV3 keeps the DeBERTa architecture and
  replaces how it is pretrained: replaced token detection instead of masked
  language modeling ([He, Gao and Chen, 2023](https://arxiv.org/abs/2111.09543)),
  a 128K-token vocabulary instead of 50K, and 160GB of pretraining text instead
  of 80GB. It shares no weights with either study model, and its NLI fine-tuning
  data (MultiNLI, FEVER-NLI, ANLI, LingNLI and WANLI) differs from every study
  cell's single corpus. Only a DeBERTaV3 study model would share the verifier's
  pretrained weights, which is why none is on the roster, and DeBERTa v2 is
  avoided too, since DeBERTaV3 was pretrained on the same 160GB of text as v2
  ([General Notes](#-general-notes)). The results match the models' strength:
  the two DeBERTa models are the two most accurate encoders on every corpus,
  and also the two least fooled.
- **What the verifier may still favor.** Its training data includes MNLI and
  ANLI, so on these corpora its check of the gold label may partly rest on pairs
  it has seen. The check of mutual entailment is on new pairs and is not
  affected. SNLI is not in its training data, and the findings on Credibility
  and on targeted augmentation hold there as well. The verifier may also favor
  paraphrases that are easy for models similar to it. The two DeBERTa models
  have the lowest RFR on SNLI and MNLI, but they are also the two most accurate
  encoders, so this study cannot tell which of the two is the reason.
- **What is measured is never trained on.** Evaluation paraphrases never enter
  training, and augmentation paraphrases never enter measurement. No wording
  appears in both banks for the same hypothesis, as verified above across
  11,585,993 members. Phase B's effect is read on evaluation paraphrases that
  no arm trained on, and on the untouched test split.
- **Neither bank is built to be easier or harder.** One process, the same
  length gate and the same verifier hold both banks to the hypotheses they
  reword, and their mean lengths and length ratios agree on every corpus, as
  shown above.

---

# 🧬 Part III: Models

## 🎯 Why Seven Models

Three encoder-only models form the base roster: BERT-base, RoBERTa-large and
DeBERTa-large, the most frequent architectures across the reviewed literature,
spanning small and large capacity and three pretraining recipes. All three were
pretrained between 2018 and 2021 and span 110M to 400M parameters. On their own they leave three
questions open that a reader is entitled to ask:

- Does the finding survive **greater depth**, or is it an artifact of 12-to-24
  layer networks?
- Is it a property of language models, or a **residue of 2019-era pretraining**?
- Does it hold for the **decoder-only architecture** that current systems
  actually use, or only for bidirectional encoders?
- And if it holds for decoders, is that a property of the architecture or of
  **one decoder family's pretraining**? That is why two decoders from
  independent families are used rather than one.

Four further models are chosen so that each question gets a controlled answer.
See [What Each Axis Answers](#-what-each-axis-answers).

---

## 📋 The Model Roster

| Model | Size | Layers | Hidden dim | Pooling | Precision | Publisher | License | Download source | Paper to cite |
|-------|------|--------|-----------|---------|-----------|-----------|---------|-----------------|---------------|
| **BERT-base** | 110M | 12 | 768 | `cls` | `bf16` | Google | Apache 2.0 | [`google-bert/bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased) | *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, Devlin, Chang, Lee and Toutanova (2019) |
| **RoBERTa-large** | 355M | 24 | 1024 | `cls` | `bf16` | Meta AI | MIT | [`FacebookAI/roberta-large`](https://huggingface.co/FacebookAI/roberta-large) | *RoBERTa: A Robustly Optimized BERT Pretraining Approach*, Liu et al. (2019) |
| **DeBERTa-large (v1)** | 400M | 24 | 1024 | `cls` | `fp32` | Microsoft | MIT | [`microsoft/deberta-large`](https://huggingface.co/microsoft/deberta-large) | *DeBERTa: Decoding-enhanced BERT with Disentangled Attention*, He, Liu, Gao and Chen (ICLR 2021) |
| **DeBERTa-xlarge (v1)** | 750M | 48 | 1024 | `cls` | `fp32` | Microsoft | MIT | [`microsoft/deberta-xlarge`](https://huggingface.co/microsoft/deberta-xlarge) | *DeBERTa: Decoding-enhanced BERT with Disentangled Attention*, He, Liu, Gao and Chen (ICLR 2021) |
| **ModernBERT-large** | 395M | 28 | 1024 | `cls` | `bf16` | Answer.AI, LightOn, Johns Hopkins, NVIDIA, HuggingFace | Apache 2.0 | [`answerdotai/ModernBERT-large`](https://huggingface.co/answerdotai/ModernBERT-large) | *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference*, Warner, Chaffin, Clavie, Weller, Hallstrom, Taghadouini, Gallagher, Biswas, Ladhak, Aarsen, Adams, Howard and Poli (ACL 2025) |
| **Qwen3-8B-Base** | 8B | 36 | 4096 | `eos` | `bf16` | Alibaba (Qwen Team) | Apache 2.0 | [`Qwen/Qwen3-8B-Base`](https://huggingface.co/Qwen/Qwen3-8B-Base) | *Qwen3 Technical Report*, Yang et al. (2025) |
| **Mistral-7B-v0.3** | 7B | 32 | 4096 | `eos` | `bf16` | Mistral AI | Apache 2.0 | [`mistralai/Mistral-7B-v0.3`](https://huggingface.co/mistralai/Mistral-7B-v0.3) | *Mistral 7B*, Jiang et al. (2023) |

Rows one to three are the base roster, rows four to seven the four models that
answer the axis questions.

### 📍 Pooling: How a Layer Becomes One Vector

A premise and its hypothesis are **not encoded separately**. The tokenizer
joins them into a single sequence, so one forward pass covers the pair:

```
[CLS] a man plays a guitar on stage. [SEP] someone is performing music. [SEP]
```

Every layer then emits **one vector per token** of that sequence, giving a
tensor of shape `[batch, layers, tokens, dim]`. What the study needs is one
vector per layer per pair, so that a hypothesis can be compared against its
paraphrase. Pooling is the rule that reduces the token axis to a single
position. It does not merge anything and it does not produce separate
premise and hypothesis vectors. It **selects one token position** whose vector
already reflects the whole pair.

Which position qualifies depends on how the model attends:

| Pooling | Position taken | Why that position | Models |
|---------|---------------|-------------------|--------|
| `cls` | first token | Under bidirectional attention every position sees the full sequence, and pretraining designates the first token as the sequence summary | BERT-base, RoBERTa-large, DeBERTa-large, DeBERTa-xlarge, ModernBERT-large |
| `eos`, last-token pooling (LTP) | last non-padding token | Under a causal mask a token attends only to what precedes it, so the final token is the **only** position that has seen both premise and hypothesis | Qwen3-8B-Base, Mistral-7B-v0.3 |

Here the encoders and the decoders are read differently. An encoder is read
at its first token, a decoder at its last, which is last-token pooling
(LTP). For the decoders `eos` is not a stylistic preference but the only
choice that preserves the logic of the measurement. Taking the first token from a causal
model would yield a vector that has never seen the hypothesis at all, and the
resulting layer distances would be meaningless. This is also the mechanism
Yousefiramandi and Cooney document for causal LLM classification, and it is the
same `eos` path already implemented in the codebase.

**One example of each**, for the pair *A man plays a guitar on stage* /
*Someone is performing music*. In the decoder line, `\n` stands for the
newline the config sets as `pair_separator`.

```
ENCODER: read at the first token
[CLS] a man plays a guitar on stage. [SEP] someone is performing music. [SEP]
^^^^^
[CLS] attends in both directions, so it has seen every token of the pair.

DECODER: read at the last token (LTP)
A man plays a guitar on stage.\nSomeone is performing music.
                                                           ^
The last token attends only backward, and it is the one token that has
seen the premise, the separator and the whole hypothesis. The first token,
"A", has seen only itself.
```

The comparison itself is always between two pooled vectors of the same kind at
the same layer: one for `(premise, hypothesis)` and one for
`(premise, paraphrase)`.

### 🔢 Precision (AMP): Why One Family Differs

Automatic Mixed Precision decides whether the forward and backward passes run
in 32-bit or 16-bit arithmetic. Half precision halves memory and is
substantially faster on tensor cores, so it is the default everywhere it is
safe.

| Precision | Models | Reason |
|-----------|--------|--------|
| `bf16` | BERT-base, RoBERTa-large, ModernBERT-large, Qwen3-8B-Base, Mistral-7B-v0.3 | Full fp32 dynamic range at half the memory. Qwen3-8B-Base and Mistral-7B-v0.3 declare `bfloat16` as their native dtype |
| `fp32` | DeBERTa-large, DeBERTa-xlarge | **Correctness, not speed.** DeBERTa v1's attention masking is numerically unstable in half precision, so the whole v1 family is pinned to fp32 |

The DeBERTa constraint is inherited rather than chosen. Because it applies to
the architecture and not to a particular size, `deberta-xlarge` carries it too,
and at 48 layers that makes it the most expensive encoder cell to train on the
roster.

**Precision governs the training and forward pass only.** The representation
bank is written as fp16 for every model without exception, DeBERTa included.
There is no conflict between the two: fp32 is required so that the attention
computation *produces* a correct hidden state, while the bank merely *stores*
that already-correct vector for a cosine-distance nearest-neighbor search, and
the vectors are L2-normalized before comparison. Storage precision does not
feed back into the computation.

### 🧮 Optimizer: Why the Two Decoders Differ

| Optimizer | Models | Reason |
|-----------|--------|--------|
| `adamw_torch` | BERT-base, RoBERTa-large, DeBERTa-large, DeBERTa-xlarge, ModernBERT-large | The default, AdamW (Loshchilov and Hutter, 2019) |
| `adafactor` | Qwen3-8B-Base, Mistral-7B-v0.3 | **A hardware limit, not a preference.** AdamW keeps two tables per parameter, each the size of the weights. Qwen3-8B-Base's classification model has about 7.6B parameters held in bf16, so weights, gradients and the two tables come to about 56GB before activations, against a 48GB card, and batch size cannot close it, since batch size only moves activations, 2-4GB of the total. Adafactor (Shazeer and Stern, 2018) factors the second-moment table and keeps no momentum, bringing the total to about 31GB |

**Every parameter is still fully trained.** This changes how the step size is
computed, not what is updated, unlike LoRA (Hu et al., 2022) or freezing layers, either of
which would leave part of the network fixed and make the layer-distance
measurement meaningless.

The cost is the missing momentum, which makes a run more sensitive to learning
rate and warmup. Those are exactly the two hyperparameters Optuna searches, so
the tuning stage absorbs it before Phase A begins. T5 (Raffel et al., 2020) was trained this way at
11B parameters, and this study's paraphrase generator is a T5-base model.

This is the same kind of constraint as the precision split above, and is
recorded the same way. It is set by `training.optimizer` in the model config
and read by all three training paths: Optuna, Phase A and Phase B.

### 🔧 Published Checkpoints and In-Project Training

Every cell of the study is either a **published checkpoint**, used as-is, or a
cell this project **fine-tunes itself**. The distinction matters operationally,
because `training.py` refuses to fine-tune a combination that has no
Optuna-tuned overlay under `configs/tuned/`: it logs an `[ERROR]` and exits
rather than training on untuned defaults. Every self-trained cell therefore
needs an Optuna study before Phase A can run on it.

A published checkpoint is used only when it meets all three of these criteria:

1. **Trained to a level close to the state of the art** for that corpus, so the
   quality of training cannot be questioned and the conclusions drawn from the
   model rest on a well-trained one
2. **Fine-tuned on that single corpus alone**, with no other NLI data mixed in,
   so the cell keeps the single-dataset attribution the study depends on
3. **No public reports questioning its reliability**

Where no published checkpoint meets all three, the cell is trained in-project.
Two cells use published checkpoints, both single-corpus MNLI and both released
by the organization that pretrained the backbone:

| Model | Published MNLI checkpoint | Released by |
|-------|---------------------------|-------------|
| RoBERTa-large | [`FacebookAI/roberta-large-mnli`](https://huggingface.co/FacebookAI/roberta-large-mnli) | Meta AI |
| DeBERTa-large | [`microsoft/deberta-large-mnli`](https://huggingface.co/microsoft/deberta-large-mnli) | Microsoft |

The other 19 cells are trained in-project:

| Model | SNLI | MNLI | ANLI | Cells tuned with Optuna |
|-------|------|------|------|------------------------:|
| BERT-base | in-project | in-project | in-project | 3 |
| RoBERTa-large | in-project | **published** (Meta AI) | in-project | 2 |
| DeBERTa-large | in-project | **published** (Microsoft) | in-project | 2 |
| DeBERTa-xlarge | in-project | in-project | in-project | 3 |
| ModernBERT-large | in-project | in-project | in-project | 3 |
| Qwen3-8B-Base | in-project | in-project | in-project | 3 |
| Mistral-7B-v0.3 | in-project | in-project | in-project | 3 |
| | | | **Total** | **19** |

How each cell was tuned is in [Part VII](#-part-vii-tuning-as-run). DeBERTa-xlarge, ModernBERT-large,
Qwen3-8B-Base and Mistral-7B-v0.3 are trained in-project on all three corpora,
so each is internally consistent across SNLI, MNLI and ANLI, with no dependence
on anyone else's training recipe.

---

## 📝 Notes

### 📌 General Notes

- **Every model is downloaded from HuggingFace, from the publisher's own
  repository.** No third-party re-uploads, no community mirrors. This matches
  the existing convention: backbones are fetched once into
  `Models/raw/<MODEL>/` and loaded locally on every later run, so the pipeline
  never depends on the HuggingFace home cache.

- **No backbone license restricts use or redistribution.** Licenses are Apache 2.0 or
  MIT throughout, and both permit redistribution of derived checkpoints, which
  matters because the study releases its fine-tuned weights. Downloading
  `Mistral-7B-v0.3` from its repository asks for a one-time acceptance to share
  contact information with Mistral AI. That is a condition on downloading only.
  The weights are Apache 2.0, and derived weights may be redistributed under it.

- **The DeBERTa-v3 exclusion is a hard constraint, not a preference.** The
  paraphrase banks are verified by
  `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, which is a
  fine-tune of `microsoft/deberta-v3-large`. Any DeBERTa-v3 study model would
  therefore share pretrained weights with the verifier's backbone. That is the
  only relationship in this space that constitutes mechanical leakage, and no
  model on the roster has it.

- **Three supporting works justify the overall approach**, independent of any
  single model:
  - *Lost in Inference: Rediscovering the Role of Natural Language Inference
    for Large Language Models*, by Madaan, Esiobu, Stenetorp, Plank and Hupkes
    (Meta, University College London, National Institute of Informatics and LMU
    Munich, NAACL 2025). Evaluates five NLI benchmarks across six base models
    of the Llama 3.1 and Mistral families, finds NLI still discriminates between
    models of different scale and quality, and reports that of the LLM release
    papers only GPT-3's (Brown et al., 2020) reported an NLI score. **This is the gap this study fills, and it
    is also the precedent for using two decoder families rather than one.**
  - *Fine-Tuning Causal LLMs for Text Classification: Embedding-Based vs.
    Instruction-Based Approaches*, by Yousefiramandi and Cooney (2026).
    Establishes that attaching a linear classification head to a causal LLM and
    pooling the final-token embedding is a competitive, resource-efficient
    approach. They train with LoRA on a quantized model, while this study fully
    fine-tunes every parameter. The head and the pooling are the same. **This is exactly the mechanism the pipeline's `eos` pooling
    implements, so the decoder cells rest on a documented method rather than an
    improvised one.**
  - *Adversarial NLI: A New Benchmark for Natural Language Understanding*, by
    Nie, Williams, Dinan, Bansal, Weston and Kiela (2020), is reinforced by the
    Meta result that ANLI accuracy stays below 70% even for the largest model
    evaluated, Llama 3.1 405B. **The hardest corpus on the roster stays
    hard at LLM scale, so the ANLI cells remain informative rather than
    saturated.**

- **The decoder cells require three input-layer corrections.** These were
  confirmed empirically by running the pipeline's exact tokenizer call against
  each model, not inferred from documentation. All five encoders pass
  unchanged. Only Qwen and Mistral need work, and none of it touches research
  logic: Credibility, Layer Distance, RFR, SFR, PC and PA are computed from
  prediction CSVs and from a `[n, L, dim]` array, and are indifferent to which
  architecture produced them.

  - **Correction 1: the premise/hypothesis pair needs an explicit separator.**
    Decoder tokenizers have no pair template, so the pipeline's
    `tokenizer(premise, hypothesis)` call silently concatenates the two with no
    boundary marker at all.
    - Encoders produce a clear boundary, for example BERT yields
      `[CLS] a man plays a guitar on stage. [SEP] someone is performing music. [SEP]`
      and RoBERTa yields
      `<s>A man plays a guitar on stage.</s></s>Someone is performing music.</s>`
    - Qwen3-8B-Base yields
      `A man plays a guitar on stage.Someone is performing music.`, so the model
      cannot tell where the premise ends. An explicit textual format is
      required for the decoder cells.

  - **Correction 2: a padding token must be set.** `Mistral-7B-v0.3` ships
    with `pad_token = None`, so the pipeline's `padding=True` raises
    `ValueError: Asking to pad but the tokenizer does not have a padding
    token`. Qwen3-8B-Base already defines `<|endoftext|>` and is unaffected.

  - **Correction 3: padding must be forced to the right.** This is the
    dangerous one, because it fails silently rather than raising.
    - `eos` pooling selects the last real token with
      `attention_mask.sum(dim=1) - 1`, which is the correct index only under
      **right** padding.
    - `Mistral-7B-v0.3` defaults to `padding_side = "left"`. Under left
      padding that expression points at the wrong token, and the run completes
      normally while producing representations that are quietly wrong.
      Qwen3-8B-Base defaults to right and is unaffected.

- **Representation banks grow with depth and width.** The bank is
  `[n, L, dim]` in fp16, one row per training pair the model classifies
  correctly, so cost scales as layers times hidden size. On SNLI's 549,367
  training pairs it is at most about 25GB for RoBERTa-large, 50GB for
  DeBERTa-xlarge and 151GB for Qwen3-8B-Base, and the fine-tuned models keep
  nearly every row. The bank is transient (built, consumed by the DkNN pass, and then
  removable), so the binding number is the peak for a single combination, not
  the sum across the roster.

---

### 🧩 Per-Model Notes

- **BERT-base, RoBERTa-large, DeBERTa-large**
  - The base roster. RoBERTa-large and DeBERTa-large use the published MNLI
    checkpoints, every other cell of the three is trained in-project.
  - DeBERTa-large runs in `fp32` because DeBERTa v1's attention masking is not
    numerically stable in half precision. This is a correctness constraint, not
    a memory one, and it is inherited by DeBERTa-xlarge.

- **DeBERTa-xlarge (v1)**
  - **Chosen as the depth control.** It doubles layer count from 24 to 48 while
    holding hidden width at 1024 and keeping the same pretraining paradigm and
    the same publisher as DeBERTa-large. A crossing-layer result that survives
    this comparison is a statement about relative depth rather than about a
    particular network size.
  - **Version v1 specifically.** v1 is the same architecture generation as
    DeBERTa-large, so the leakage argument in the General Notes applies
    unchanged and no new exposure is introduced. v2 and v3 share the
    `deberta-v2` model type with the verifier, and v3 additionally shares its
    pretrained backbone.
  - **The raw backbone,
    [`microsoft/deberta-xlarge`](https://huggingface.co/microsoft/deberta-xlarge),
    is what the study needs.** Every cell must be fine-tuned from an
    un-finetuned starting point on its own corpus alone, exactly as every
    in-project cell is. Starting SNLI or ANLI from an
    MNLI checkpoint would contaminate those cells with MNLI supervision and
    break the single-dataset attribution the project depends on.
  - **All three cells are trained in-project**, MNLI included, under the
    published-checkpoint criteria of
    [Published Checkpoints and In-Project Training](#-published-checkpoints-and-in-project-training).
  - Inherits the `fp32` requirement, which at 48 layers makes it the most
    expensive encoder cell to train, and needs **3** Optuna studies.

- **ModernBERT-large**
  - **Chosen as the generation control.** At 395M parameters it sits in the
    same class as RoBERTa-large's 355M, so scale is effectively held constant
    and the only large difference is the pretraining era: two trillion tokens,
    RoPE, GeGLU and an 8192-token native context, against RoBERTa's 2019
    recipe.
  - **Provenance is strong.** It is a joint release by Answer.AI, LightOn,
    Johns Hopkins, NVIDIA and HuggingFace, with Jeremy Howard among the
    authors, and the paper appeared at **ACL 2025**.
  - **No relationship to the verifier.** It is not a DeBERTa derivative in any
    respect, so it is entirely outside the leakage discussion.
  - ModernBERT alternates attention types: every third layer attends globally,
    and the others attend through a local window of 128 tokens, 64 to each side.
    The study tokenizes to `max_seq_len: 128`, so a pair of up to 65 tokens lies
    inside every local window and the distinction has no effect on it. A longer
    pair is seen whole only at the global layers. That is how ModernBERT reads
    any input of that length, and the measurement rule is unchanged: every layer
    is read at its first token.
  - Verified to work with the existing pipeline unchanged: `pad_token` is
    defined, padding is right-sided, and the pair encoding produces a proper
    `[CLS] premise [SEP] hypothesis [SEP]` boundary.

- **Qwen3-8B-Base**
  - **Chosen as the primary architecture control**, and as the model that
    answers the industry-relevance question directly: an 8B decoder is the
    class of model currently deployed in practice, and no work reviewed here
    applies a DkNN lens to decoder hidden states for NLI.
  - **The Base variant, not the default `Qwen3-8B`.** The default release is
    post-trained with instruction and reasoning tuning, which would reshape its
    internal representations through SFT and RLHF rather than pretraining
    alone. Since every other model on the roster is a purely pretrained
    backbone, an instruction-tuned model would introduce a confound precisely
    in the quantity the study measures: where representations separate.
    - This matches the Meta study, which states explicitly that it limits its
      analysis to pretrained base models and leaves post-trained and
      instruction-tuned models to future work.
  - **Version 3, not 3.5 or 3.6.** The newer releases are architecturally
    hybrid: their `layer_types` alternate `linear_attention` with
    `full_attention`, and the line includes mixture-of-experts models. The core
    measurement in this project is *where along the depth axis representations
    separate*, and that reading requires layers to be comparable to one
    another. A stack in which layers apply fundamentally different operators
    would make a crossing layer ambiguous, attributable either to depth or to
    layer type. `Qwen3-8B-Base` was verified to be a plain dense transformer
    (`MoE=False`, no hybrid attention schedule), which is the property the
    method needs.
  - Apache 2.0, open to download.
  - Needs Correction 1 (pair separator). Its padding token and padding side are
    already correct.

- **Mistral-7B-v0.3**
  - **Chosen as the second decoder family**, so that any decoder result can be
    attributed to the architecture rather than to one pretraining corpus. Qwen
    is pretrained by Alibaba and Mistral by Mistral AI, with independent data,
    tokenizers, and training recipes.
    - This pairing is not arbitrary: the Meta study built its entire analysis
      on exactly two independent families, and Mistral was one of them. Using the same pairing logic makes the decoder result
      directly comparable to published practice.
  - **Version v0.3, not a newer Mistral release.** The study does not claim
    state of the art. It claims a structural property of representations, so
    the value of a model here is that reviewers accept it as a legitimate
    representative without argument. `Mistral-7B-v0.3` is the base model in the
    lineage evaluated on NLI by the Meta study, which gives a direct citation
    chain from the roster to published NLI results. Newer releases in the
    family (Ministral, Mistral-Small, Mistral-Nemo) would trade that
    established standing for recency the study does not need, and some carry
    non-Apache licenses.
  - Apache 2.0. Downloading requires the one-time contact-information
    acceptance described in the General Notes.
  - Needs all three corrections: it has **no** `pad_token` and defaults to
    **left** padding, in addition to the pair-separator issue shared with Qwen.

---

# 📐 Part IV: Metrics

## 📐 Evaluation Metrics

Six metrics, adopted from the reviewed literature or built for this study where
nothing existing fit, each traced to its source:

| Metric | Measures | Unit | Source |
|--------|----------|------|--------|
| Relaxed Fooling Rate (RFR) | Share of hypotheses with AT LEAST ONE paraphrase that changes the prediction | per hypothesis | Arakelyan, Liu and Augenstein (2024), Eq. 3 |
| Strict Fooling Rate (SFR) | Same, restricted to a full Entailment <-> Contradiction reversal (any change counts for a Neutral original, which has no direct opposite) | per hypothesis | Arakelyan, Liu and Augenstein (2024), Eq. 4 |
| Paraphrastic Consistency (PC) | P(two paraphrases of the same hypothesis get the same verdict, both correct or both incorrect) | per hypothesis-bucket | Srikanth, Carpuat and Rudinger (2024), Eq. 2 |
| Pattern Accuracy (PA) | Share of hypotheses whose paraphrase accuracy meets a threshold (this study reports the strictest, 1.0: every paraphrase correct) | per hypothesis | MERGE, Zgreabăn, Deoskar and Abzianidze (2026), adopted from SpaceNLI, Abzianidze, Zwarts and Winter (2023) |
| Layer Distance | Per-layer cosine distance between a hypothesis's and its paraphrase's representation, with a data-derived threshold | per layer | Built for this study |
| DkNN Credibility | Layer-wise k-NN voting: share of neighbors, across all layers, agreeing with the model's own prediction | per query | Papernot and McDaniel (2018), adapted (see below) |

RFR is the headline metric of both phases.

**Credibility carries one deliberate adaptation from its source, and it must be
stated when the metric is cited.** Papernot and McDaniel define credibility as a
conformal p-value (Shafer and Vovk, 2008): the nonconformity of a prediction is compared against the
nonconformity distribution of a held-out CALIBRATION SET, and credibility is the
empirical p-value of that comparison. This study keeps the DkNN mechanism
(layer-wise nearest-neighbor voting over a labeled bank) and defines Credibility
as the normalized support fraction, `supporters / (K x layers)`, with no
calibration set. The uncalibrated form has precedent on text: Wallace, Feng and
Boyd-Graber (2018) use an uncalibrated score they call conformity, the
percentage of nearest neighbors belonging to the predicted class, and report
that calibrating it as Papernot and McDaniel do did not improve
interpretability. This study keeps the name Credibility, because the measure
answers the same question as in DkNN: how well the training examples support a
prediction.

This is a considered choice, not an omission. The study never asks whether a
single credibility value is high or low in absolute terms. Every threshold it
uses is derived from the distribution of the quantity being analyzed (the
anomalous-drop threshold is the mean plus one standard deviation of that
combination's own drops), so a conformal calibration step would rescale a
number that is only ever read relative to its own distribution, changing no
decision the pipeline makes. The sentence to use:

> We adopt the layer-wise neighbor-voting mechanism of DkNN and define
> Credibility as the normalized support fraction rather than the conformal
> p-value, an uncalibrated form Wallace et al. (2018) also use, as conformity,
> for text classification. Our thresholds are derived from the drop
> distribution itself rather than from a calibration set.

**Pattern Accuracy needs no such caveat.** The MERGE preprint (Zgreabăn,
Deoskar and Abzianidze, 2025) sets a quality threshold of 90 percent of
variants correct, over 20 variants per seed problem and word class. The
published version (2026) calls the metric Seed-Variant accuracy and reports it
across correctness thresholds rather than at one. This study builds at most
five paraphrases per hypothesis, and at that bucket size clearing 90 percent
requires clearing 100 percent, so the two thresholds are the same test for
every bucket of fewer than ten items. PA at threshold 1.0 as reported here IS
that quality threshold, not a stricter variant of it.

**One data-scale difference applies to all four output metrics, and it is not a
formula difference.** Each source paper fixes the number of variants per
problem: the anchor paper generates k candidates per hypothesis, MERGE samples
20 per seed problem and word class. This study's bank keeps whatever passes its verification
gates, up to five, and keeps hypotheses that yielded fewer rather than
discarding them, so bucket sizes range from 1 to 5 with a mean of 4.78 to 4.93
depending on the dataset. The formulas are applied exactly as defined. What
changes is how many chances each hypothesis gets to be broken. Fewer variants
means fewer opportunities for the "at least one" event, so RFR and SFR here are,
if anything, conservative relative to a fixed-k setup, and absolute values are
not directly comparable across papers with different variant counts. Every
comparison this study makes is WITHIN itself (between arms, against its own
baseline, across its own models), all measured on the identical banks, so the
difference cancels where it matters.

PC and PA score a paraphrase's prediction against the GOLD label of the
underlying problem. RFR and SFR score it against the prediction for its
hypothesis, which the anchor paper calls the original prediction. In Phase A the
evaluation population is restricted to hypotheses the model already answers
correctly (see [Phase A: Method](#-phase-a-method)), so the gold label and the
hypothesis prediction are the same value. In Phase B an arm's model can answer
a tested hypothesis differently, so RFR and SFR there are scored against the
arm's own answer ([Phase B: Method](#-phase-b-method)). RFR and SFR ask whether AT LEAST ONE of a
hypothesis's paraphrases changed the answer, not what share of individual rows
changed: a hypothesis with five paraphrases and one flip counts once, the same
as a hypothesis with five flips. PC and PA both operate on the hypothesis's
"bucket" of paraphrases: PC asks how often two members of a bucket agree in
correctness, PA asks whether the WHOLE bucket clears an accuracy bar. Layer
Distance and Credibility are the two internal lenses the study is built around,
and the four output-consistency metrics confirm what the internal lenses find,
at the output level.

**Threshold policy.** No fixed constant appears anywhere in the diagnosis. The
layer-distance threshold is the consistent group's mean plus one standard
deviation, computed fresh per layer per combination. The anomalous
credibility-drop threshold is the mean plus one standard deviation of all drops
for that combination. Both come from the data being analyzed, not from a number
chosen in advance.

---

# 🔩 Part V: Method

## 🔬 Phase A: Method

Four steps per combination and seed, run start to finish inside one workspace
that is wiped and rebuilt at the start of every run:

| Step | What it does |
|------|--------------|
| 1. Train, Filter, Encode | Fine-tune (or load the published checkpoint), keep only training rows the model classifies correctly (`train_correct.csv`), and encode every kept hypothesis at every layer into the representation bank |
| 2. Paraphrase Inference | One fused GPU pass: for every evaluation paraphrase, the model's prediction AND its nearest-neighbor labels at every layer |
| 3. DkNN Credibility and Layer Distance | Credibility for every hypothesis and paraphrase at K = 75, and the per-layer distance profile and its crossing layer |
| 4. Consistency and Diagnosis | RFR, SFR, PC and PA, the verdict, figures, the final report, and the seed's record |

**Why only correctly classified hypotheses are analyzed.** A hypothesis the
model already gets wrong cannot inform a study of what happens when its WORDING
changes: there is no correct baseline behavior to compare a paraphrase against.
The population being measured is exactly the one where the model's answer and
the gold label agree, and only its behavior under paraphrase is in question.

**Credibility.** For a query (a hypothesis or a paraphrase), find its K = 75
nearest neighbors in the representation bank at every layer (cosine distance),
and count how many of those neighbors, across all layers, share the model's OWN
predicted label for that query. Credibility is that count divided by K times the
number of layers. A query surrounded by neighbors that agree with the model is
credible, one surrounded by neighbors carrying other labels sits somewhere the
training data does not clearly support. A hypothesis never counts itself as its
own neighbor. Why K is 75: [K Is Fixed at 75](#-k-is-fixed-at-75).

**The drop, and what counts as anomalous.** `drop = Credibility(hypothesis) - Credibility(paraphrase)`. A positive drop means the paraphrase landed somewhere
less familiar to the model than its hypothesis did. A drop is anomalous when it
exceeds the mean plus one standard deviation of all drops for that combination,
a threshold read off the data, not set by hand. Each Credibility counts support
for the label predicted for that sentence, so when a paraphrase flips, its
Credibility is computed for a different label than its hypothesis's, and the
flip itself can change the drop.

**The held-out portion.** A fixed 20 percent of the hypotheses, chosen by a hash
of their id so that all paraphrases of a hypothesis fall on the same side, form a
validation portion. Everything the diagnosis reports (the low-against-high
credibility comparison, the correlation and the scenario) is measured on the
other 80 percent. K is fixed in advance, so nothing is selected on the
validation portion, and it is simply left out of the reported numbers.

**Layer Distance.** The cosine distance between a hypothesis's and its
paraphrase's representation, at every layer. The consistent group's mean plus
one standard deviation, per layer, is the threshold, so each layer is judged
on its own scale of distances. The first layer
(counted from 1) where the INCONSISTENT group's mean distance crosses it is the
crossing layer. Layer 1 is the first transformer block, and the embedding layer
is not counted, here and in Credibility. It is mapped to a region by relative depth: up to L/3
`representation`, up to 2L/3 `reasoning`, above that `classifier`.

**The verdict.** Credibility decides it, from the mean credibility of the
paraphrases (p) against the mean (m) and standard deviation (s) of their
hypotheses' credibility:

| Credibility scenario | Verdict | Reading |
|----------------------|---------|---------|
| p < m - s | `generalization` | the paraphrase lands in undercovered territory |
| p > m + s | `representation` | the model groups it with a confidently wrong label |
| neither, but some paraphrases still flip | `classifier` | the representation did not move, only the decision did |
| neither, and nothing flipped | `no_problem` | |

**The scenario is measured where an intervention would act**: on the rows that
showed an anomalous drop, in the held-out portion, not on every evaluation
paraphrase. Between 85.3 and 94.8 percent of paraphrase rows are consistent in
every run, so measured over all of them the signal is buried under the
consistent majority: over all rows the scenario reads `within_normal_range` in
all 105 runs, whatever the anomalous rows show.

**This choice favors `generalization`.** The rows are selected for a large drop,
so a low mean credibility is partly built in. In 80 of the 105 runs the
anomalous-drop threshold is already larger than the standard deviation the
verdict compares against, and 79 of those 80 return `generalization`. The
opposite reading, `representation`, is all but ruled out on these rows. The
verdict is therefore the rule that decides where Phase B runs, not independent
evidence of what causes the flips.

**The two lenses can disagree, and that is not a failure.** Layer Distance asks
WHERE the representations separate, Credibility asks WHERE the paraphrase lands
relative to training coverage. A paraphrase can travel alongside its hypothesis
through nearly the whole network, so that Layer Distance places the split late, in
the `classifier` region, and still land somewhere the training data barely
covers, so that Credibility calls it `generalization`. Both readings can be true at
once, and when they are, the inconsistency has more than one source. Only the
Credibility verdict gates Phase B, because Phase B's instrument is data, and the
question that matters for it is specifically whether the paraphrase landed
somewhere undercovered.

---

## 📏 K Is Fixed at 75

`k_values: [75]`. One value, every model, every dataset, decided in advance.

K is fixed at 75, the value of the original DkNN work. Credibility needs K large
enough for its support fraction to be a stable estimate, and small enough for
the neighborhood to stay local. At 75 over banks of this size both hold, as the
subsections below show.

This section is written to be usable directly in the paper. The last
subsection gives the passage to lift.

### 🔢 What K actually controls

Credibility is a support fraction: the share of a query's neighbors, across
all layers, whose training label agrees with what the model predicted for that
query. With K neighbors per layer and L layers it is a fraction over `K * L`
votes, so `K * L` sets the finest difference the measure can express.

| model | L | K=3 | K=5 | K=75 |
|---|---:|---:|---:|---:|
| BERT-base | 12 | 36 votes, step 0.0278 | 60 votes, step 0.0167 | 900 votes, step 0.0011 |
| RoBERTa-large | 24 | 72 votes, step 0.0139 | 120 votes, step 0.0083 | 1800 votes, step 0.0006 |
| DeBERTa-large | 24 | 72 votes, step 0.0139 | 120 votes, step 0.0083 | 1800 votes, step 0.0006 |
| ModernBERT-large | 28 | 84 votes, step 0.0119 | 140 votes, step 0.0071 | 2100 votes, step 0.0005 |
| Mistral-7B-v0.3 | 32 | 96 votes, step 0.0104 | 160 votes, step 0.0063 | 2400 votes, step 0.0004 |
| Qwen3-8B-Base | 36 | 108 votes, step 0.0093 | 180 votes, step 0.0056 | 2700 votes, step 0.0004 |
| DeBERTa-xlarge | 48 | 144 votes, step 0.0069 | 240 votes, step 0.0042 | 3600 votes, step 0.0003 |

Depth helps: the deepest model resolves credibility four times more finely
than the shallowest at any given K, because the fraction is taken over all
layers at once. The shallowest model in the roster therefore sets the binding
constraint, and BERT-base at K=3 is the worst case in the whole study.

### 🚨 Why a small K is not merely imprecise

**Per layer, K=3 admits four values: 0, 1/3, 2/3 and 1.** That is close to a
binary judgment. Aggregating over L layers recovers some resolution, but every
layer still contributes one of four coarse readings rather than an estimate.

The consequence is not a loss of precision. It is a shift in the verdict, and
the path is short:

1. a coarse per-layer estimate is a noisy estimate
2. noise widens the distribution of the credibility drop across the population
3. the anomaly threshold is that distribution's mean plus one standard
   deviation
4. a wider distribution means a wider threshold band
5. a signal of fixed size is therefore more likely to fall INSIDE the band and
   be read as ordinary

So K does not only set how finely credibility is measured. It moves the line
that credibility is compared against. A diagnostic whose conclusion moves with
a free parameter needs that parameter pinned, not searched.

### 📐 What the mathematics gives, and what it does not

Credibility is an estimated proportion over `K * L` votes, so its standard
error scales as `1 / sqrt(K * L)`. Moving from K=5 to K=75 reduces it by
`sqrt(15) = 3.87`.

**This argument gives a floor, not a point.** It says K must be large enough
for the support fraction to be a stable estimate. It does not distinguish 50
from 75 from 100. Two further caveats keep it honest: the votes across layers
are not independent, since adjacent layers return largely the same neighbors,
so the true noise is above this bound, and `p(1-p)` is largest at p = 0.5 while
credibility in practice sits higher, so the bound is pessimistic in that
direction. The DIRECTION, noise falling as `1 / sqrt(K)`, survives both.

### 🌍 The different-domain objection, answered

The original DkNN work is on images. The obvious challenge is that a value
tuned there need not transfer here. The value has been used on text before:
Wallace, Feng and Boyd-Graber (2018) use K = 75 at each layer on six text
classification datasets, SNLI among them.

K has to satisfy two conditions, and neither is domain-specific: enough
neighbors for a stable support fraction, and few enough that the neighborhood
stays local. The second is where the domain difference actually matters, and
it matters in this study's favor.

| setting | bank size | 75 neighbors as a share |
|---|---:|---:|
| MNIST, the original work | 60,000 | 0.1250% |
| ANLI | 158,610 to 162,865 | 0.0461% to 0.0473% |
| MNLI | 369,572 to 392,702 | 0.0191% to 0.0203% |
| SNLI | 510,252 to 549,367 | 0.0137% to 0.0147% |

The bank is the training rows the model classifies correctly, so its size
varies by model and seed. Each range runs from the fewest hypotheses any run
evaluated on that corpus, a lower bound on the bank, to the full training
split, its upper bound.

**Seventy-five neighbors are between 2.6 and 9.2 times more local here than in
the work the value comes from.** If 75 was local enough on MNIST, it is
comfortably local on banks of this size. The domain changed, and the condition
is satisfied more easily, not less.

### 📊 Why K is not scaled to the bank

If 75 neighbors are 0.125 percent of MNIST, should K here be raised to hold
that share? It is the natural follow-up question and the answer is no, for
three reasons.

| setting | n (training split) | K at a matched 0.125% | sqrt(n) |
|---|---:|---:|---:|
| MNIST, the original work | 60,000 | 75 | 245 |
| ANLI | 162,865 | 204 | 404 |
| MNLI | 392,702 | 491 | 627 |
| SNLI | 549,367 | 687 | 741 |

**A constant share is the wrong scaling.** Nearest-neighbor estimators require
both `k -> infinity` and `k / n -> 0` for the neighborhood to remain local in
the limit. Holding the share constant fixes `k / n` at 0.00125 forever, so the
second condition never holds. In a space of `n` points the k-NN radius behaves
as `(k / n)^(1/d)`, which means a fixed K over a larger bank SHRINKS the
radius while a matched share holds it still. Raising K to preserve the share
therefore asks for less locality, not more, which is the opposite of the
concern that prompted the question.

**It would break comparability across corpora.** A different K per dataset
gives a different granularity and a different noise level in each, so the
credibility-drop distributions would no longer be directly comparable. Since
the study compares the same diagnostic across three corpora, one K keeps one
measure.

**It would reintroduce the free parameter.** A per-dataset K needs a
per-dataset justification, which is exactly the researcher degree of freedom
that fixing K removes.

The cost is not negligible either. The stored paraphrase neighbor table grows
linearly with K, so a matched share would take DeBERTa-large x SNLI from 4.2GB
to about 38GB for no gain in either condition K has to satisfy.

### 🔒 Why the value is adopted rather than tuned

This is the argument that carries the most weight with a reviewer, and it is
deliberately one that weakens the authors.

Selecting K on this study's own data would couple the diagnostic to the
outcome it reports, through the threshold path described above. Adopting an
external value removes that coupling entirely. There is no K to choose, so
there is no choice to defend.

The value is not arbitrary at its source either. Papernot and McDaniel set
k=75 *by grid parameter search*, alongside a calibration set of 750 for MNIST
and SVHN and 850 for GTSRB. Sitawarin and Wagner reimplement DkNN "with the
same hyperparameters, including the network architecture and the value of
k = 75", the AdvKnn work follows Sitawarin unchanged, and Wallace, Feng and
Boyd-Graber use the same value for text classification, SNLI included.

### 🆚 The counterweight, stated rather than hidden

Work on proximity-informed calibration (Xiong et al., 2023) reports a
V-shaped relationship between neighbor count and performance, finds K=10
sufficient to capture a local neighborhood, and sees performance deteriorate
beyond roughly K=50 as the neighborhood becomes global rather than local, and
recommends K between 10 and 50. By that reading 75 lies above the recommended
range.

Two things reconcile it. That recommendation concerns a different method on a
different task, not DkNN credibility. And the locality table above shows the
concern behind it, a neighborhood turning global, does not arise at this bank
size.

### 🚫 Why no K-sweep is reported

The obvious follow-up is to run the diagnosis across a range of K and show the
finding holds. We do not, and the reason is the argument above rather than the
cost.

A sweep would necessarily include small K. Everything in this section explains
why small K produces a less reliable measurement: the per-layer estimate
becomes nearly binary, the drop distribution widens, and the threshold moves
with it. Presenting results computed under those conditions, after arguing they
are unreliable, would ask the reader to weigh numbers we have already said
should not be weighed.

Either the argument stands and the low-K numbers should not inform anything, or
the numbers matter and the argument does not. It cannot be both.

What the reader is owed is the reasoning, and that is what this section gives:
why K controls the verdict, why it must be fixed rather than tuned, why 75, and
why the domain difference works in this study's favor. A reviewer who disagrees
can compute a sweep without retraining: the released fine-tuned models and
evaluation banks are enough to rebuild the neighbor table, and a table built at
the largest K of the sweep serves every smaller K.

### 📝 The passage for the paper

> K is fixed at 75, the value Papernot and McDaniel obtained by grid search,
> which subsequent reimplementations adopt unchanged and which Wallace et al.
> (2018) use for text classification, SNLI included. We fix rather than
> tune it. The anomaly threshold is derived from the standard deviation of the
> credibility-drop distribution, and K controls the width of that
> distribution, so selecting K on our own data would couple the diagnostic to
> the outcome it reports. Credibility is a support fraction over K x L
> neighbor votes and its standard error scales as one over the square root of
> that count, so K must be large enough for the fraction to be a stable
> estimate: at K=3 each layer contributes one of only four values and the
> resulting spread widens the very threshold the drop is compared against. At
> 75 neighbors over banks of roughly 159,000 to 549,000 training examples, the
> neighborhood is between 2.6 and 9.2 times more local than in the work the
> value is taken from, so the locality condition is satisfied more comfortably
> here than at its source. We do not report a sweep over K: a sweep would have to
> include values at which we argue the measurement is unreliable, and results
> obtained under conditions we have just described as unreliable cannot
> inform the conclusion.

---

## 🔨 Phase B: Method

Phase A established that Credibility predicts inconsistency. Phase B asks the
constructive question: if the signal points at vulnerable hypotheses, does
augmenting training data for THOSE hypotheses help more than augmenting with an
equal amount of data chosen at random? "Equal amount" is doing the real work in
that sentence: without it, any improvement could be credited to the signal
when most of it might simply be the effect of more data.

**Three arms:**

| Arm | Hypotheses selected | How many | Question it answers |
|-----|----------------------|----------|----------------------|
| `targeted` | every hypothesis with at least one paraphrase that showed an anomalous credibility drop | all of them | the claim |
| `random` | drawn at random from every evaluated hypothesis, consistent ones included | as many as `targeted` selected | separates "the signal is informative" from "more data helps" |
| `oracle` | every hypothesis with at least one paraphrase that actually flipped | all of them | a reference (see below) |

Each selected hypothesis contributes its augmentation paraphrases, each entering
training as a triple of the original premise, the augmentation paraphrase and
the original gold label. No new hypothesis is created.

**Selection is by Credibility alone for `targeted`**, and it does not use the
flip label. Choosing hypotheses because they already failed and then reporting
that they fail less afterward would be a tautology, so the targeted set
deliberately contains both hypotheses whose paraphrases flipped and hypotheses
whose paraphrases did not. The separation is not complete, because a flip can
itself change the drop ([Phase A: Method](#-phase-a-method)). The signal is still not the
flip under another name: in every run, 47% to 80% of the anomalous held-out rows
did not flip.

**The oracle is a reference arm that selects on the outcome itself.** It
augments exactly the hypotheses whose evaluation paraphrases flipped, the very
events RFR then counts. It is a reference for selection by observed failure,
not the method under test, and it is not a ceiling. `targeted` reads the same
evaluation paraphrases through their Credibility and does not use the flip
label. Both arms need the trained model run on the evaluation
paraphrases, and `targeted` also needs the representation bank, so what
separates them is what they read, not when it becomes available.

**The row budget.** The augmentation bank holds whatever verified, so two arms
can end up with different numbers of training rows purely because their
sentences paraphrased more easily, and if the larger one then wins, the win is
unattributable to its selection criterion. The comparison that matters,
`targeted` against `random`, is therefore held to the SAME number of added rows:
both trimmed to the smaller of the two. Because `random` draws exactly as many
hypotheses as `targeted` selected and yield per hypothesis is uniform, the trim
is a rounding correction, not a meaningful cut. It removes the highest
paraphrase index first across all hypotheses: the fifth paraphrase is removed
from every hypothesis before any hypothesis loses its fourth, so coverage stays
uniform and the choice is deterministic. `oracle` keeps the rows its own
selection yields: it selects by a different criterion, and forcing the primary
comparison down to a reference's size would cut the claim to accommodate the
reference.

**Why the augmentation paraphrases stay OUT of the representation bank.** The
bank is the reference frame Credibility is measured against. If an arm's own
augmentation paraphrases entered the bank, a test paraphrase from one of the
hypotheses it treated would find its own augmentation paraphrases as neighbors,
carrying its own gold label, and Credibility would rise by construction, not
because the model improved. The bank in every arm therefore holds exactly Phase
A's hypotheses, re-encoded through that arm's fine-tuned weights: identical
membership across arms, only the vectors move.

**What is frozen, and why.** The comparison is meaningful only if the arms
differ in exactly one way:

| Quantity | Value | Why |
|----------|-------|-----|
| Tested paraphrases | Phase A's evaluation set for that seed, copied verbatim | re-deriving it per arm would let the tested population drift with each arm's own accuracy, scoring a model that improved on an easier set |
| Bank hypotheses | Phase A's, re-encoded through the arm's weights | same reference points, seen through the fine-tuned model |
| K | 75, as in Phase A | Credibility stays on one scale before and after the intervention |
| Seed | the Phase A seed, offset by a fixed amount derived from the arm's name | only the random draw differs between arms |

So the tested population in Phase B is exactly Phase A's, not one row more and not
one fewer. A hypothesis Phase A's model got wrong was never tested and is still
not tested here, even if an arm's model would now answer it correctly. A
hypothesis Phase A got right stays tested, even if an arm's model now gets it
wrong. RFR, SFR, PC and PA are computed from the prediction table alone and never
touch K.

**Consistency is measured against each arm's own answer.** Fine-tuning can make
an arm's model get a previously correct hypothesis wrong, so each arm
re-predicts every tested hypothesis with its own weights before scoring
consistency, since consistency asks whether the model gives the SAME answer to a
hypothesis and its paraphrase. Each arm also reports its own accuracy on the
dataset's validation and test splits, so a consistency gain bought by damaging
the model would be visible rather than hidden.

**Continuing from the checkpoint, not from scratch.** Every arm continues
training from that seed's Phase A weights (or from the published checkpoint,
for the two MNLI cells that use one) for one epoch at 0.2 of the tuned learning
rate. Phase B asks whether targeted data REPAIRS a specific model, not whether a
fresh model trained on more data would be better. A full-strength restart would
overwrite what Phase A learned rather than adjust it.

**Isolation from Phase A.** Phase A's working data, checkpoints and results are
the baseline every arm compares against, and are read through absolute paths and
never written to. Every arm clears its own working directories before it starts,
so a rerun never inherits a partial attempt.

**The seal.** The last arm to finish a seed seals it: the baseline's and each
arm's metrics, and the per-seed tests below, are computed from the prediction
tables at that moment and written into the seed's Phase B record.

---

## 📊 Statistical Tests

Two tests at two different levels, chosen to match the measure and the data
design as Dror et al. (2018) recommend, and reported together because neither
substitutes for the other.

**Within each seed.** Every arm is evaluated on the SAME hypotheses with the
SAME paraphrases, and the outcome per hypothesis is binary: did at least one of
its paraphrases flip the answer, which is the RFR event itself. Paired plus
binary is McNemar's test (McNemar, 1947), computed in its exact binomial form. It uses only the
DISCORDANT hypotheses: those one arm broke and the other did not. Beside it, a
paired bootstrap (Efron, 1979, in the paired form of Koehn, 2004) gives a 95 percent interval on the RFR difference, from 10,000
resamples of hypotheses with both arms always drawn together. Both are computed
for `targeted` against `random`, against the baseline and against `oracle`.

**Across combinations.** A two-sided sign test (Dixon and Mood, 1946), one vote per combination:
`targeted` wins a combination when its RFR, averaged over that combination's
tested seeds, is below `random`'s. A combination whose mean difference is
exactly zero casts no vote. This is the REPLICABILITY check. It asks whether the
direction holds independently of any one combination, and it is reported
beside the per-seed tests rather than instead of them, since on its own it
discards both the effect sizes and the paired structure of the data.
Combinations that share a model are not independent, so the test is repeated
with one vote per model, the mean gain over its corpora.

Method, inputs and functions:
[`PhaseB/Step-4_Significance/README.md`](Research-Pipeline/PhaseB/Step-4_Significance/README.md).

---

## 🔤 The Decoder Input Layer: Three Corrections and One Verification

The General Notes of Part III list three tokenizer corrections. A fourth requirement comes from how
the final token is located, and it matters most of the four, because getting it
wrong corrupts the measurement rather than crashing.

**The three corrections**, all driven by an optional `tokenizer:` block in the
model config, which only the two decoders carry:

1. `pair_separator`: decoder tokenizers have no pair template, so
   `tokenizer(premise, hypothesis)` concatenates with no boundary
2. `pad_token`: Mistral ships `pad_token = None`, so `padding=True` raises
3. `padding_side: right`: EOS pooling selects with
   `attention_mask.sum(1) - 1`, correct only under right padding. Mistral
   defaults to left, which points at the wrong token and **fails silently**

**The fourth requirement: two ways of locating the final token must agree.** Our
representation extraction finds it by ATTENTION MASK. HuggingFace's causal-LM
classification head finds it by matching `pad_token_id`. Those agree only when
no real token equals the pad id. Setting `pad_token = eos_token`, the obvious
choice for a decoder with no pad token, breaks that agreement the moment an
EOS appears inside the content.

Were they to disagree, the model would be TRAINED to put the class signal at
one position while the study READS a different one, the run would complete
normally, and every number downstream would be quietly wrong.

Three measures, in order of preference:

- **Mistral uses `pad_token: unk`**: `<unk>` never appears in content, so "is
  padding" and "is the last real token" can never be the same test.
  - The two decoders end up on DIFFERENT pad tokens, and that asymmetry is
    deliberate. Qwen's vendor tokenizer already pads with its EOS token,
    `<|endoftext|>`, and the study keeps the vendor's setting, so Qwen is kept
    safe by `add_eos_token = False` instead.
    Mistral ships no pad token at all, which leaves the choice open, so it
    takes the strictly safer one.
  - `unk` and `eos` in the config are ALIASES for tokens the tokenizer owns,
    never literal text. They resolve through a table and raise when the
    tokenizer lacks them, and an explicit literal is rejected unless it is
    already one of the tokenizer's special tokens, since an unknown literal would
    be padded with as ordinary text.
- **The decoder input is content only.** `add_eos_token` is pinned to False
  on both decoder tokenizers, so each pair reaches the model as
  `premise<separator>hypothesis` with no special token anywhere. Both base
  tokenizers already default to False, but that is a library choice that can
  change between versions, so it is pinned. This is what keeps Qwen safe, since
  Qwen pads with its EOS token. `_assert_decoder_content_only` stops the run if the
  decoder input ever carries a special token
- **The encoders are left untouched.** The policy applies to the two decoders
  alone. An encoder keeps its own pair template (a classification token
  first, separators between and after the two sentences, as in
  `[CLS] a [SEP] b [SEP]`), and `_assert_encoder_pair_template` stops the run
  if a probe pair does not start with a special token or carries fewer than
  three
- **`_assert_eos_position` verifies rather than assumes.** On the first batch
  of every decoder it checks that padding is genuinely right-sided, that no row
  has zero attended tokens (which would gather index -1, a pure padding
  vector), and that the head's selection and the pooling's selection agree.
  Any disagreement stops the run with an explanation

Each check runs once per model rather than every batch: the property is a
function of the tokenizer configuration, not of the data.

---

## 🧱 Encoding Batch Size: The Bank Is Width-Bound, Not Depth-Bound

The encoding batch size is set per model by the memory of the stage that builds
the layer-wise representation bank (Phase A Step-1c). What drives that memory
is worth recording, because the intuition it corrects is the natural one.

### What the bank builder holds

`rep_stream.iter_predictions_and_reps` runs one forward pass per batch and
stacks every layer's hidden states into a single tensor:

```
stacked = torch.stack(hidden_states, dim=1)      # [batch, layers, seq, hidden]
```

The source tuple stays alive while the copy is built, so the peak holds BOTH
copies at once, on top of the resident weights.

### The arithmetic, at the default batch of 256

| model | layers | hidden | one copy | peak with weights |
|---|---:|---:|---:|---:|
| BERT-base | 12 | 768 | 1.1GB | ~2.7GB |
| DeBERTa-large | 24 | 1024 | 3.0GB | ~7.5GB |
| ModernBERT-large | 28 | 1024 | 3.5GB | ~8.5GB |
| DeBERTa-xlarge | 48 | 1024 | 6.0GB | ~14.8GB |
| Mistral-7B | 32 | 4096 | 16.0GB | ~45.3GB |
| Qwen3-8B | 36 | 4096 | 18.0GB | ~50.1GB |

These are estimates at the longest input each model is tokenized to: 128
tokens at four bytes per value for the encoders, whose hidden states are fp32,
and 256 tokens at two bytes for the decoders, whose weights and hidden states
are bf16. The weights are those of the classification model. Sizes are in GiB,
and a 48GB card holds 44.7GiB. At a batch of 256 the two decoders' peak, about
45 to 50GiB, exceeds the memory of the 48GB cards they run on.

### Width, not depth

**DeBERTa-xlarge has 48 layers, more than either decoder, and stays under
15GB.** Its hidden size is 1024. Qwen3-8B has 36 layers and needs three times
as much, because its hidden size is 4096.

The tensor scales with `layers x hidden`: 48 x 1024 for DeBERTa-xlarge against
36 x 4096 for Qwen3-8B, three times as much. The depth axis of this study is
therefore cheap to encode and the architecture axis is expensive, which is the
opposite of what the layer counts suggest.

### The setting

`encoding.batch_size` is 64 for the two decoders, set in the same per-model
config that carries `amp` and `optimizer`. The five encoders use the default
of 256. The peak on Qwen falls to roughly 23GB.

Encoding is inference under `no_grad`, so a smaller batch costs forward passes
and changes nothing about the representations that come out. The bank is
identical either way.

---

# 🚀 Part VI: Running the Study

Every decision below is about making the same measurements run over 7 models, 3
datasets and 5 seeds, on a disk budget that will not hold everything at once.
None of them changes a metric formula.

## 🌱 Seeds and Records

`configs/seeds.json` holds an ORDERED registry of five seeds:
`1238762169, 1278837504, 1299843651, 1889936735, 2134331396`. Every combination
runs against them, in that order. A combination takes the first seed it has no
RECORD for, runs it, writes the record, and releases its disk. The record is a
small JSON holding every number the analysis will ever need.

Records per combination, rather than one shared run across all combinations,
are what make the study fit on disk: a shared run would have to keep every
combination's encodings and checkpoints alive until the last combination
finished, and with 48-layer encoders and 8B decoders the representation banks
alone run to hundreds of gigabytes. Three properties follow:

- a combination can never repeat a seed, because the record IS the marker
- combinations are independent: one can be on seed 5 while another is on
  seed 1, and nothing has to be held alive to coordinate them
- appending a seed, or a model, costs only the new runs. Nothing already
  recorded is invalidated and nothing is recomputed

**Order is meaningful and the file is append-only.** A combination that has
completed two seeds has completed the FIRST two. Reordering would make a
finished seed look pending. Within a run the seed is exported as `NLI_SEED`,
and training and every downstream step read it from there. The registry decides
WHICH seed a job runs, not what a seed means.

## 💾 Disk Policy: What Is Deleted, and When

Deletion happens only after the record is safely written, and only for the
combination that wrote it.

| Artifact | When Phase A seals the seed | When an arm completes | When Phase B seals the seed |
|---|---|---|---|
| layer encodings, neighbor tables | deleted | - | - |
| `paraphrases_used.csv`, `train_correct.csv` | **kept if Phase B is indicated**, otherwise deleted | kept | kept until the combination's next Phase A run resets its workspace |
| Phase A fine-tuned weights | **kept if Phase B is indicated**, otherwise deleted | kept | deleted |
| the export of an in-project model in `Models/finetuned/` | kept | kept | kept until the combination's next training replaces it |
| the arm's own working data and fine-tuned weights | - | deleted (kept if the arm fails) | - |
| published checkpoints | never deleted (shared across seeds, never run-derived) | never deleted | never deleted |
| results, records, result tables | never deleted | never deleted | never deleted |

**Why the two CSVs are kept.** Phase B does not rebuild them, it READS them.
`paraphrases_used.csv` is the evaluation set, copied verbatim into every arm so the
baseline and all three arms are measured on exactly the hypotheses Phase A
measured, and the Phase B seal reads its gold labels. `train_correct.csv` holds
the bank hypotheses, which every arm re-encodes through its own weights. Both
are a rounding error against the encodings.

**Why the export is kept.** After the fifth seed, it holds the fine-tuned model
the study releases. It is a hard link to the Phase A fine-tuned weights (a copy
where the filesystem cannot link), so the two take the disk of one model until
a seal deletes the weights.

**Why an arm's weights can go at once.** Every number the study uses is
computed from the arms' prediction tables when the seed is sealed, never from
weights, and a rerun retrains from Phase A's checkpoint.

## 🚦 Phase B Gating Is per Seed, Not per Combination

The verdict is a measurement, and measurements vary. A combination can return
`generalization` on one seed and `classifier` on another. Gating per
combination would have to pick one seed's answer and apply it to the rest,
which mixes samples and throws away information.

So the gate reads the Phase A record for the SPECIFIC seed being run. And a
combination that does not qualify still gets a Phase B record carrying
`needs_phase_b = false`, because the absence of a record means "not run yet",
and without an explicit exemption an excluded combination would be retried on
every submission forever and the aggregation could never distinguish
"excluded" from "pending".

**Verdict instability is a result, not an error.** `aggregate_seeds.py`
reports the SET of verdicts observed per combination and flags any that vary.
How stable the diagnosis is across seeds is itself worth reporting.

## 🤖 Eligibility Is Derived, Never Typed

Which combinations and seeds enter Phase B is not known until Phase A has run,
and a combination simply missing from a hand-typed list is not an error
anywhere. It fails silently. So nothing is typed by hand:

- `PhaseB/common/eligibility.py` derives the set from Phase A's verdict, and
  `compute_arm_budget` defaults to it
- each arm job decides for itself, per seed, from that seed's Phase A record
  (see [The Arm Jobs Gate Themselves](#-the-arm-jobs-gate-themselves))
- the per-seed tests are computed when the seed is sealed, and
  `aggregate_seeds.py` builds every table and the across-combination sign test
  from whatever Phase B records exist
- the model and dataset grid comes from `configs/models/*.yaml` and
  `configs/datasets/*.yaml`, so a new model is visible the moment its config
  exists

This matters most for the sign test: it counts how many combinations move the
same way, so a missing one changes the reported p-value directly.

## 🏭 The Arm Jobs Gate Themselves

The SLURM job files that ran the study are not part of this repository, since
they carry cluster account details. The arm jobs covered the FULL grid, three
per combination, and each decided at run time whether to run.

Each arm job first calls `phase_b_gate.py --decide`, which reads the Phase A
record of the combination's next pending seed. Exit 0 runs the arm. Exit 10
means Phase B is not indicated for that seed, and the `targeted` job then
records the exemption with `phase_b_gate.py --seal`. Only that one job records
it, so the three arms cannot race on the same file. Exit 20 means nothing is
pending, and the job ends without touching a GPU.

The same jobs therefore served every seed, and a combination whose verdict
differs between seeds is handled at run time.

## 🔒 What Is Held Fixed

- **One metric code.** Credibility, Layer Distance, RFR, SFR, PC and PA are
  computed by the same functions in every phase, and the Phase B arms are
  measured with the same function as Phase A. `record_seed` and
  `aggregate_seeds` copy the metrics from artifacts rather than recomputing
  them. `aggregate_seeds` adds only means, standard deviations, the sign test
  and a failed-run check, which sets aside any run whose test accuracy is
  within one point of always answering the majority class (none was), and the
  per-seed McNemar and bootstrap tests and the across-combination
  sign test all come from `significance_tests.py`
- **No sampling in the measurement.** `max_bank_examples` is `null`: the bank
  is the full correct-only train set. The only subsampling anywhere is Optuna's
  50,000 / 5,000 proxy (all 3,200 validation rows on ANLI), used solely to RANK hyperparameter sets (Part VII)
- **One bank per dataset.** The evaluation and augmentation banks are
  model-independent, built once, and read by every model and seed

## 🧪 Verification Performed, and Its Limits

**Before the runs**, two layers, run on every change:

- **Module wiring**: every pipeline module imported with torch,
  transformers, datasets, sklearn, matplotlib and optuna stubbed out. Catches
  broken imports, wrong path depths and renamed functions a caller still
  references
- **Artifact flow**: the real pure-python logic driven across three seeds and
  two combinations, one of which flips its verdict, asserting on every file
  the next step actually opens

Also verified independently: the five-way shard split loses no record for any
dataset size, the leak guard blocks casing, punctuation and whitespace
variants, the EOS position guard catches left padding, empty rows and the
pad/eos collision, and the tokenizer policy resolves correctly for all seven
models. These checks do not reach inside torch or transformers. The guards of
[The Decoder Input Layer](#-the-decoder-input-layer-three-corrections-and-one-verification) cover that boundary at run time.

**After the runs**, on the finished records:

- every one of the 21 combinations holds 5 Phase A and 5 Phase B records, and
  the seed inside each record matches its file name
- every metric field is present in every record. 99 seeds carry the arms and 3
  per-seed tests each (297 tests), and 6 carry an exemption
- rebuilding the nine result tables from the records with `aggregate_seeds.py`
  reproduces them byte for byte

## 🪜 Order of Operations

1. `main-setup.py`: environment, raw datasets, backbones
2. paraphrase evaluation banks: built once, model-independent, not rebuilt
3. augmentation banks: 15 shard jobs, then one merge per dataset
4. Optuna: 19 cells (the 2 published checkpoints need none)
5. Phase A and Phase B, one dependent chain per combination and seed: the
   Phase A job (Steps 1-4, record, release), then the arm budget, then the
   three arm jobs in parallel. Each arm job gates itself on that seed's Phase A
   verdict, and the last arm to finish seals the seed. A combination runs its
   five seeds as five chains, in registry order
6. `aggregate_seeds.py`: once every record exists, from the records alone

---

# 🪛 Part VII: Tuning as Run

Every in-project cell was tuned with Optuna (Akiba et al., 2019) before any diagnosis: 19 of the 21
cells. The two published checkpoints, RoBERTa-large and DeBERTa-large on MNLI,
never train locally.

The purpose of the search is to train every cell to a competitive level, so
that no conclusion can be attributed to an undertrained model. The evidence for
that is the final test accuracy of every combination, set against published
references where they exist ([The Role of Each Data Split](#-the-role-of-each-data-split) and [Part VIII](#-part-viii-results)).

---

## 🧮 The Search Rule

| Element | Setting |
|---|---|
| Objective | validation accuracy, maximized |
| Proxy | each trial trains on a seeded 50,000-row subsample of the training split and is scored on a seeded 5,000-row subsample of validation, all 3,200 rows on ANLI ([Datasets](#-datasets)) |
| Sampler | TPE (Bergstra et al., 2011), seeded |
| Pruner | median pruner, the median stopping rule of Golovin et al. (2017), active once 8 trials have completed. It can stop a trial after its first epoch: epochs are reported from step 1, so the setting `n_warmup_steps: 1` holds nothing back, and 3,464 of the 4,397 pruned trials stopped there |
| Budget | 100 **completed** trials (pruned and failed trials do not count toward it) |
| Attempt cap | at most 5 times the remaining budget, in attempts, per job |
| Patience | a job stops after 40 completed trials with no new best, counted from the accuracy already recorded in the overlay |
| Warm start | a new study first enqueues the overlay's configuration and up to 5 of the best configurations from earlier studies of the same cell |
| Overlay | `configs/tuned/<cell>.yaml` is rewritten only when a trial beats the recorded accuracy |

The budget counts completed trials because only a completed trial scores a
configuration at the end of its training, the accuracy the overlay records. A
pruned trial is how a bad region is abandoned cheaply. TPE still learns from
it, but ranks every pruned trial after the completed ones.

The search space, from `configs/base.yaml`:

| Hyperparameter | Values | Scale |
|---|---|---|
| learning rate | BERT-base 1e-5 to 6e-5, large encoders 3e-6 to 2e-5, decoders 1e-6 to 1.2e-5 | log-uniform |
| warmup ratio | 0.02 to 0.20 | uniform |
| epochs | 2 to 4 | integer |
| weight decay | 0.01, 0.1 | categorical |
| label smoothing | 0.0, 0.05, 0.1 | categorical |
| gradient accumulation | BERT-base 1 or 2, large encoders 1, 2 or 4, decoders 4, 8 or 16 | categorical |

The per-device batch is fixed per model: 32 for BERT-base, 16 for the large
encoders, 8 for DeBERTa-xlarge and 4 for the decoders.

The seven cells of BERT-base, RoBERTa-large and DeBERTa-large were tuned first,
with the same objective, proxy and search space but a budget of 100 attempts per
study rather than 100 completed trials. RoBERTa-large's two selected
configurations come from an earlier study of each cell, whose search space
covered the batch size and a continuous weight-decay range and did not cover
label smoothing or gradient accumulation.

---

## 📈 Selected Configurations and What Each Search Ran

Proxy validation accuracy of the selected configuration, and what each cell's
search ran, every study of the cell counted together. "Trials run" includes the
few trials that failed or were interrupted (0 to 9 per cell).

| Cell | Proxy validation acc. | Trials run | Completed | Pruned |
|---|---:|---:|---:|---:|
| BERT-base x SNLI | 0.8776 | 130 | 39 | 90 |
| BERT-base x MNLI | 0.8050 | 130 | 40 | 88 |
| BERT-base x ANLI | 0.4609 | 131 | 43 | 86 |
| RoBERTa-large x SNLI | 0.9216 | 140 | 35 | 105 |
| RoBERTa-large x ANLI | 0.5272 | 140 | 35 | 105 |
| DeBERTa-large x SNLI | 0.9272 | 130 | 40 | 88 |
| DeBERTa-large x ANLI | 0.5613 | 130 | 32 | 94 |
| DeBERTa-xlarge x SNLI | 0.9316 | 667 | 83 | 583 |
| DeBERTa-xlarge x MNLI | 0.9108 | 687 | 72 | 613 |
| DeBERTa-xlarge x ANLI | 0.6069 | 743 | 56 | 685 |
| ModernBERT-large x SNLI | 0.9198 | 560 | 91 | 469 |
| ModernBERT-large x MNLI | 0.8950 | 630 | 83 | 545 |
| ModernBERT-large x ANLI | 0.5709 | 620 | 82 | 538 |
| Qwen3-8B-Base x SNLI | 0.9326 | 101 | 48 | 45 |
| Qwen3-8B-Base x MNLI | 0.9178 | 86 | 41 | 36 |
| Qwen3-8B-Base x ANLI | 0.6991 | 64 | 30 | 26 |
| Mistral-7B-v0.3 x SNLI | 0.9356 | 191 | 88 | 98 |
| Mistral-7B-v0.3 x MNLI | 0.9134 | 139 | 67 | 66 |
| Mistral-7B-v0.3 x ANLI | 0.6944 | 77 | 34 | 37 |

- **No cell reached the budget of 100 completed trials.** The searches ended
  between 30 and 91 completed trials. For DeBERTa-xlarge, ModernBERT-large,
  Qwen3-8B-Base and Mistral-7B-v0.3 they were stopped by hand before the budget
  was used, once the best validation accuracy changed little from trial to
  trial.
- The two added encoders prune far more than the decoders: DeBERTa-xlarge and
  ModernBERT-large completed 7.5% to 16.3% of their attempts, the decoders
  44.2% to 48.2%.

---

## 🚨 The Proxy Is a Ranking Device

50,000 rows against the full split is a deliberate reduction whose only job is
to order hyperparameter sets. Phase A then trains on the full training split,
3x to 11x more data depending on the corpus, so treating these proxy
accuracies as results would understate every cell. The final accuracies are in
[Part VIII](#-part-viii-results).

---

# 📊 Part VIII: Results

## 🧭 How to Read This Part

- **The unit is the combination**: one model on one corpus, 21 in all. Every
  number is a mean over the combination's five seeds unless stated otherwise,
  and seed-level counts are given as detail.
- **Phase A covers all 105 runs.** Phase B runs on a seed only when that
  seed's Phase A verdict is `generalization` ([Phase B Gating Is per Seed](#-phase-b-gating-is-per-seed-not-per-combination)): 99 of the 105
  seeds, across 20 combinations.
- **RFR** is the relaxed fooling rate: the share of correctly classified
  hypotheses for which at least one paraphrase changes the prediction
  (Arakelyan, Liu and Augenstein, 2024). It is the headline metric of both
  phases.
- The tables behind every number:
  [`phase_a_runs.csv`](Research-Pipeline/PhaseA/Step-4_Consistency-and-Diagnosis/results/phase_a_runs.csv)
  and
  [`phase_a_summary.csv`](Research-Pipeline/PhaseA/Step-4_Consistency-and-Diagnosis/results/phase_a_summary.csv)
  for Phase A, and the `phase_b_*` tables in
  [`PhaseB/results/`](Research-Pipeline/PhaseB/results) for Phase B.
  All are built by `aggregate_seeds.py` from the per-seed records.

---

## 🎨 The Study in One Figure

![Figure 2](Research-Pipeline/figures/study_summary.png)

**Figure 2. Where inconsistency arises, what predicts it, and what repairs it.**
Each row is one model fine-tuned on one corpus. Small marks are seeds, and large
marks are means over five seeds (four for ModernBERT-large x SNLI in a and c).

**(a) Relative crossing depth.** The first layer at which a hypothesis and its
flipping paraphrase separate, divided by the model's number of layers. The gray
band is the middle third of the network. No combination separates in the lower
third. The encoders separate in the upper third in 13 of 15 combinations, and
the decoders in the middle third in all six.

**(b) Flip-rate ratio.** How many times as often the paraphrases of
low-Credibility hypotheses flip as those of all other hypotheses. The dashed
line at 1× marks equal rates, where Credibility would say nothing. At 3×, the
low-Credibility group flips three times as often. Every seed lies above 1×, from
1.81× to 4.23×.

**(c) Targeted gain.** The relaxed fooling rate after `random` augmentation minus
the rate after `targeted` augmentation, in percentage points, at an equal number
of added rows. The dashed line at 0 marks no difference between the two arms,
and right of it `targeted` leaves fewer hypotheses fooled. The means range from
0.51 to 2.07 points. On BERT-base x ANLI, for example, RFR is 0.364 before Phase
B, 0.222 after `random` and 0.201 after `targeted`, a difference of 2.07 points.
"Phase B not run" marks DeBERTa-xlarge x MNLI, where the diagnosis did not
indicate Phase B on any of the five seeds ([Notes on Reading the Numbers](#-notes-on-reading-the-numbers)).

---

## 🔬 Phase A: The Diagnosis

The columns, in the method's own terms:

- **Crossing layer**: the first layer, counted from 1, at which the mean
  hypothesis-to-paraphrase distance of the pairs that flip exceeds the
  threshold derived from the pairs that do not (mean + 1 standard deviation,
  per layer). Shown as the range over seeds.
- **Region**: where the crossing layer falls. Up to L/3 it is `representation`,
  up to 2L/3 `reasoning`, above that `classifier`.
- **Verdict**, from Credibility alone: `generalization` when the paraphrases'
  mean credibility falls more than one standard deviation below the
  hypotheses', `representation` when it rises more than one standard deviation
  above, `classifier` when it stays within that band while answers still flip.
  The paraphrases are the held-out rows that showed an anomalous drop.
- **Low/high flip ratio**: how many times as often the paraphrases of
  low-credibility hypotheses flip as those of the rest (low = below the mean
  minus one standard deviation of hypothesis credibility), on the held-out
  portion.
- **Corr.**: the correlation between the credibility drop and inconsistency,
  on the held-out portion.

| Combination | Layers | Crossing layer | Relative depth | Region | Verdict (seeds) | Test acc. | RFR | Low/high flip ratio | Corr. |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| BERT-base x SNLI | 12 | 6 | 0.50 | reasoning | generalization 5 | 0.904 | 0.270 | 3.69 | 0.236 |
| BERT-base x MNLI | 12 | 9-10 | 0.82 | classifier | generalization 5 | 0.848 | 0.341 | 2.64 | 0.126 |
| BERT-base x ANLI | 12 | 9 | 0.75 | classifier | generalization 5 | 0.494 | 0.364 | 2.68 | 0.196 |
| RoBERTa-large x SNLI | 24 | 20-21 | 0.86 | classifier | generalization 5 | 0.926 | 0.203 | 3.31 | 0.303 |
| RoBERTa-large x MNLI | 24 | 21 | 0.88 | classifier | generalization 5 | 0.901 | 0.192 | 3.82 | 0.219 |
| RoBERTa-large x ANLI | 24 | 20-21 | 0.87 | classifier | generalization 5 | 0.551 | 0.215 | 2.04 | 0.216 |
| DeBERTa-large x SNLI | 24 | 16 | 0.67 | reasoning | generalization 5 | 0.928 | 0.182 | 3.85 | 0.309 |
| DeBERTa-large x MNLI | 24 | 17 | 0.71 | classifier | generalization 5 | 0.909 | 0.179 | 4.23 | 0.249 |
| DeBERTa-large x ANLI | 24 | 17 | 0.71 | classifier | generalization 5 | 0.609 | 0.192 | 2.15 | 0.214 |
| DeBERTa-xlarge x SNLI | 48 | 35-36 | 0.74 | classifier | generalization 5 | 0.931 | 0.175 | 3.67 | 0.295 |
| DeBERTa-xlarge x MNLI | 48 | 40-41 | 0.85 | classifier | classifier 5 | 0.911 | 0.175 | 2.62 | 0.213 |
| DeBERTa-xlarge x ANLI | 48 | 40 | 0.83 | classifier | generalization 5 | 0.647 | 0.187 | 1.94 | 0.143 |
| ModernBERT-large x SNLI | 28 | 19 (4 seeds) | 0.68 | classifier | generalization 4, classifier 1 | 0.924 | 0.205 | 2.88 | 0.272 |
| ModernBERT-large x MNLI | 28 | 22-24 | 0.81 | classifier | generalization 5 | 0.905 | 0.200 | 2.88 | 0.201 |
| ModernBERT-large x ANLI | 28 | 22 | 0.79 | classifier | generalization 5 | 0.599 | 0.217 | 1.91 | 0.286 |
| Qwen3-8B-Base x SNLI | 36 | 23 | 0.64 | reasoning | generalization 5 | 0.930 | 0.188 | 2.78 | 0.210 |
| Qwen3-8B-Base x MNLI | 36 | 22-23 | 0.62 | reasoning | generalization 5 | 0.915 | 0.194 | 2.79 | 0.263 |
| Qwen3-8B-Base x ANLI | 36 | 23 | 0.64 | reasoning | generalization 5 | 0.715 | 0.194 | 2.49 | 0.228 |
| Mistral-7B-v0.3 x SNLI | 32 | 15 | 0.47 | reasoning | generalization 5 | 0.929 | 0.194 | 2.99 | 0.304 |
| Mistral-7B-v0.3 x MNLI | 32 | 13-14 | 0.43 | reasoning | generalization 5 | 0.911 | 0.185 | 2.88 | 0.312 |
| Mistral-7B-v0.3 x ANLI | 32 | 15 | 0.47 | reasoning | generalization 5 | 0.712 | 0.187 | 2.40 | 0.265 |

Relative depth is the mean crossing layer divided by the number of layers.

- **Credibility predicts inconsistency in every combination.** The
  paraphrases of low-credibility hypotheses flip 1.91 to 4.23 times as often
  as the rest (1.81 to 4.23 per run), and the correlation between the
  credibility drop and inconsistency is positive in all 105 runs (0.104 to
  0.340 per run). The ratio is the cleaner of the two: it groups hypotheses by
  their own Credibility alone, while a flip can itself change the drop that the
  correlation uses.
- **99 of 105 runs qualify for Phase B, with the verdict `generalization`.** The
  other six are `classifier`: all five seeds of DeBERTa-xlarge x MNLI and one
  seed of ModernBERT-large x SNLI. The verdict is measured on rows selected for
  a large drop, which favors `generalization` and all but rules out
  `representation` ([Phase A: Method](#-phase-a-method)), so this count
  says where Phase B applies and is not evidence of the cause.
- **Encoders split in the classifier region, decoders in the reasoning
  region.** 13 of the 15 encoder combinations cross in the upper third. The
  other two, BERT-base x SNLI (layer 6 of 12) and DeBERTa-large x SNLI (16 of
  24, the last layer of the middle third), cross in the middle third. All six
  decoder combinations cross in the middle third. No combination crosses in the
  lower third.
- **The diagnosis is stable across seeds.** Within a combination the crossing
  layer varies by at most two layers, and 20 of the 21 combinations return the
  same verdict on all five seeds.

---

## 🔄 What the Flips Look Like

RFR says how many hypotheses have a flip. This section looks at the flips
themselves, over all seven models and three corpora. It is on seed 2134331396,
the last of each combination, whose predictions are kept row by row. The
tables and the code are in
[`Flip-Analysis/`](Research-Pipeline/Flip-Analysis/README.md). Every number in
the tables is a mean over the seven models.

**From which label to which label.** The share of all the flips of a corpus
([`label_transitions.csv`](Research-Pipeline/Flip-Analysis/results/label_transitions.csv)):

| From | To | SNLI | MNLI | ANLI |
|---|---|---:|---:|---:|
| entailment | neutral | 28.2% | 34.0% | 22.2% |
| entailment | contradiction | 7.5% | 6.3% | 11.7% |
| neutral | entailment | 25.3% | 17.6% | 19.1% |
| neutral | contradiction | 19.4% | 15.4% | 11.9% |
| contradiction | entailment | 7.9% | 5.8% | 15.0% |
| contradiction | neutral | 11.7% | 21.0% | 20.2% |

- **Most flips go to or from `neutral`.** Direct changes between `entailment`
  and `contradiction` are 15.4% of the flips on SNLI, 12.0% on MNLI and 26.7%
  on ANLI.
- **The largest group on every corpus is from `entailment` to `neutral`.**

**After which rewording.** Each paraphrase is classified by fixed rules on its
words, with no language model, and it can be of several kinds. The ratio
compares paraphrases of the same hypothesis only: how often those of this kind
flip, divided by how often the others do (the Mantel-Haenszel risk ratio of
Mantel and Haenszel, 1959, with each hypothesis as a stratum). So it does not
depend on some hypotheses being harder than others. The last column counts the
combinations in which the ratio is above 1
([`rewording_types.csv`](Research-Pipeline/Flip-Analysis/results/rewording_types.csv), and
[`rewording_types_by_model.csv`](Research-Pipeline/Flip-Analysis/results/rewording_types_by_model.csv)
for each model).

| Rewording | Share in SNLI | MNLI | ANLI | Ratio in SNLI | MNLI | ANLI | Above 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| At most a third of the content words kept | 25.7% | 28.9% | 13.1% | 1.60 | 1.41 | 1.42 | 21 of 21 |
| At least two thirds of the content words kept | 43.0% | 28.3% | 53.8% | 0.61 | 0.65 | 0.67 | 0 of 21 |
| The kept content words in another order | 25.5% | 33.9% | 44.5% | 1.12 | 1.09 | 1.25 | 21 of 21 |
| A negation word where the hypothesis has none | 0.6% | 2.7% | 1.7% | 1.37 | 1.29 | 1.34 | 21 of 21 |
| No negation word where the hypothesis has one | 0.6% | 6.4% | 3.4% | 1.26 | 1.30 | 1.31 | 21 of 21 |
| Quantity words changed | 5.2% | 18.7% | 13.5% | 1.13 | 1.21 | 1.26 | 21 of 21 |
| More than 1.25 times as long, in words | 26.5% | 20.8% | 28.2% | 1.10 | 1.20 | 1.17 | 21 of 21 |
| Less than 0.8 times as long, in words | 6.7% | 8.0% | 5.4% | 1.14 | 0.97 | 1.03 | 13 of 21 |

- **The amount of wording that changes matters most.** A paraphrase that keeps
  at most a third of the content words flips 1.41 to 1.60 times as often as the
  other paraphrases of the same hypothesis. One that keeps at least two thirds
  flips 0.61 to 0.67 times as often. Both hold in all 21 combinations.
- **Adding or removing a negation word raises flips**, by 1.26 to 1.37 times,
  also in all 21. A change of word order or of quantity words has a smaller
  effect, 1.09 to 1.26 times.
- **This does not separate the model from the paraphrase.** A paraphrase that
  changes more words may also move further from the meaning. The analysis shows
  where flips are common, not whether the model or the paraphrase is at fault.

**How many models the same paraphrase flips.** Among the paraphrases that were
tested on all seven models and flipped at least one
([`flips_shared_by_models.csv`](Research-Pipeline/Flip-Analysis/results/flips_shared_by_models.csv)):

| Models that flip | SNLI | MNLI | ANLI |
|---:|---:|---:|---:|
| 1 | 48.1% | 55.8% | 55.0% |
| 2 | 18.7% | 19.8% | 19.8% |
| 3 | 11.0% | 10.7% | 10.9% |
| 4 | 7.8% | 6.4% | 6.6% |
| 5 | 5.9% | 3.9% | 4.2% |
| 6 | 4.9% | 2.3% | 2.4% |
| 7 | 3.6% | 1.1% | 1.1% |

- **About half of these paraphrases flip a single model**, and 1.1% to 3.6%
  flip all seven. Many flips are therefore specific to one model, and a small
  part is common to all of them.

**Examples.** Six hypotheses, two from each corpus, each with one paraphrase
that flips some of the seven models and one that flips none. The premises and
the hypotheses are from the training splits of the corpora, and all the
paraphrases are from the evaluation banks. No sentence was edited. The examples
were chosen by hand among paraphrases that keep the meaning, and all seven models
classify the hypotheses correctly. In parentheses are the gold label and the
predictions of the seven models
([`examples.csv`](Research-Pipeline/Flip-Analysis/results/examples.csv), with the `pair_id` of each):

| Corpus | Premise | Hypothesis | A paraphrase that flips | A paraphrase that does not |
|---|---|---|---|---|
| SNLI | A girl suns herself on a red blanket. | A girl is outdoors in the sunshine. (entailment) | Outside in the sunshine, a girl is spotted. (4 neutral, 3 entailment) | In the sun, a girl is outside. (7 entailment) |
| SNLI | Little girl brushing her teeth. | A little girl is brushing her teeth in the bathroom. (neutral) | In the bathroom, a little girl is seen brushing her teeth. (5 neutral, 2 entailment) | A little girl is in the bathroom brushing her teeth. (7 neutral) |
| MNLI | I am a nonsmoker and allergic to cigarette smoke. | I can not smoke due to an allergy to cigarette smoke. (entailment) | My allergy to cigarette smoke prevents me from smoking. (5 entailment, 2 neutral) | I am unable to smoke due to my cigarette smoke allergy. (7 entailment) |
| MNLI | On the other hand, they don't want to make it too easy. | They want this to be as hard as possible. (contradiction) | They are focused on making this as challenging as possible. (4 contradiction, 2 neutral, 1 entailment) | The objective is to make this as difficult as possible. (7 contradiction) |
| ANLI | U.S. light crude was trading erratically on the New York Mercantile Exchange, hitting \$44.50 a barrel before easing back a bit to \$44.10, still a gain of \$1.27. | The price of US light crude isn't static (entailment) | The worth of US light crude is not fixed. (5 entailment, 2 neutral) | The value of US light crude is not stagnant. (7 entailment) |
| ANLI | Ahern, who was travelling to Tokyo for an EU-Japan summit yesterday, will consult with other EU leaders about the election of the EU commission president. | The EU commission has no president. (contradiction) | The EU commission lacks a president. (5 contradiction, 1 neutral, 1 entailment) | The EU commission does not have a president. (7 contradiction) |

---

## 🔭 Phase A on the Test Splits

Phase A measures training hypotheses, because the neighbor bank of Credibility
needs a large set of labeled hypotheses that the model classifies correctly
([The Role of Each Data Split](#-the-role-of-each-data-split)). This section
repeats its two other measurements, consistency and layer distance, on the test
splits, which no model was trained on. For MNLI this is the mismatched development
set, whose genres are new as well. The section covers all 21 combinations on seed
2134331396, the only one whose weights were kept, and the training columns are of
the same seed. The code, the gates and every table are in
[`Held-Out-Evaluation`](Research-Pipeline/Held-Out-Evaluation/README.md).

- **The paraphrases.** A new bank for each test split, built by the generator, the
  verifier, the settings and the gates of the evaluation banks: 46,325
  paraphrases on SNLI, 47,701 on MNLI and 13,961 on ANLI. At least one paraphrase
  passes for 97.9%, 98.8% and 94.5% of the test hypotheses, against 97.1%, 99.3%
  and 99.1% in training
  ([`coverage.csv`](Research-Pipeline/Held-Out-Evaluation/results/coverage.csv)).
- **The hypotheses.** The rule of Phase A: the model classifies the hypothesis
  correctly, and it has at least one paraphrase. No test pair appears word for
  word in the training split of its corpus.
- **The control for the crossing layer.** For each combination, 10,000 random pairs
  of these hypotheses with different predicted labels, against 10,000 random pairs
  with the same one. The two hypotheses of a pair have different premises and
  nothing to do with each other. The first layer where the mean distance of the
  first group exceeds the mean plus one standard deviation of the second is the
  control crossing layer.
- **Confidence.** The largest class probability of the model on the hypothesis.
  AUROC says how well a low value finds the hypotheses with a flipping paraphrase
  (0.5 is chance), and the flip ratio is the one of Phase A, with confidence in
  place of Credibility.
- **The checks.** In all 21 combinations the loaded weights gave the test accuracy
  that Phase A recorded, and the same prediction on each of 20,000 evaluation
  paraphrases. On the training hypotheses of BERT-base x ANLI, the code gave the
  numbers of Phase A again.

The interval is a 95% bootstrap interval over the hypotheses (10,000 resamples).

| Combination | Test acc. | Test hypotheses | RFR, test | 95% interval | RFR, training | Layers | Crossing layer, test | Crossing layer, training | Crossing layer, control | Confidence AUROC | Confidence flip ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT-base x SNLI | 0.9034 | 8,784 | 0.2762 | 0.2668-0.2856 | 0.2745 | 12 | 6 | 6 | 6 | 0.7214 | 3.6 |
| BERT-base x MNLI | 0.8470 | 8,280 | 0.3214 | 0.3114-0.3315 | 0.3356 | 12 | 10 | 9 | 9 | 0.7394 | 3.6 |
| BERT-base x ANLI | 0.4941 | 1,533 | 0.5473 | 0.5225-0.5727 | 0.3625 | 12 | 11 | 9 | 11 | 0.7120 | 2.0 |
| RoBERTa-large x SNLI | 0.9265 | 9,006 | 0.1985 | 0.1903-0.2069 | 0.2047 | 24 | 20 | 20 | 19 | 0.7615 | 5.3 |
| RoBERTa-large x MNLI | 0.9009 | 8,828 | 0.1768 | 0.1690-0.1849 | 0.1915 | 24 | 21 | 21 | 20 | 0.7675 | 5.9 |
| RoBERTa-large x ANLI | 0.5550 | 1,747 | 0.4253 | 0.4018-0.4482 | 0.2130 | 24 | 21 | 21 | 21 | 0.6863 | 2.3 |
| DeBERTa-large x SNLI | 0.9297 | 9,040 | 0.1844 | 0.1765-0.1925 | 0.1831 | 24 | 16 | 16 | 15 | 0.7580 | 5.0 |
| DeBERTa-large x MNLI | 0.9090 | 8,905 | 0.1611 | 0.1536-0.1688 | 0.1793 | 24 | 17 | 17 | 16 | 0.7635 | 5.3 |
| DeBERTa-large x ANLI | 0.6047 | 1,901 | 0.3956 | 0.3735-0.4171 | 0.1910 | 24 | 18 | 17 | 18 | 0.6956 | 2.6 |
| DeBERTa-xlarge x SNLI | 0.9312 | 9,059 | 0.1788 | 0.1711-0.1868 | 0.1808 | 48 | 35 | 35 | 35 | 0.7603 | 5.7 |
| DeBERTa-xlarge x MNLI | 0.9099 | 8,913 | 0.1640 | 0.1564-0.1718 | 0.1725 | 48 | 40 | 40 | 40 | 0.7482 | 5.8 |
| DeBERTa-xlarge x ANLI | 0.6516 | 2,049 | 0.3753 | 0.3543-0.3963 | 0.1860 | 48 | 41 | 40 | 41 | 0.6766 | 2.6 |
| ModernBERT-large x SNLI | 0.9257 | 9,003 | 0.2108 | 0.2025-0.2194 | 0.2114 | 28 | none | none | none | 0.7393 | 4.8 |
| ModernBERT-large x MNLI | 0.9059 | 8,876 | 0.1949 | 0.1868-0.2032 | 0.1958 | 28 | 23 | 23 | 21 | 0.7606 | 5.8 |
| ModernBERT-large x ANLI | 0.5991 | 1,877 | 0.4246 | 0.4022-0.4470 | 0.2192 | 28 | 22 | 22 | 25 | 0.7225 | 2.3 |
| Qwen3-8B-Base x SNLI | 0.9306 | 9,040 | 0.1951 | 0.1872-0.2033 | 0.1988 | 36 | 23 | 23 | 22 | 0.6645 | 5.2 |
| Qwen3-8B-Base x MNLI | 0.9132 | 8,942 | 0.1828 | 0.1750-0.1909 | 0.1936 | 36 | 23 | 22 | 20 | 0.6538 | 5.8 |
| Qwen3-8B-Base x ANLI | 0.7184 | 2,245 | 0.3804 | 0.3604-0.4004 | 0.1914 | 36 | none | 23 | none | 0.6978 | 3.0 |
| Mistral-7B-v0.3 x SNLI | 0.9288 | 9,034 | 0.1980 | 0.1898-0.2063 | 0.1974 | 32 | 16 | 15 | 13 | 0.7016 | 5.0 |
| Mistral-7B-v0.3 x MNLI | 0.9111 | 8,921 | 0.1790 | 0.1712-0.1870 | 0.1820 | 32 | 14 | 13 | 12 | 0.7052 | 6.0 |
| Mistral-7B-v0.3 x ANLI | 0.7116 | 2,227 | 0.3619 | 0.3422-0.3817 | 0.1841 | 32 | 16 | 15 | 15 | 0.6368 | 2.9 |

The unrounded values:
[`held_out_summary.csv`](Research-Pipeline/Held-Out-Evaluation/results/held_out_summary.csv).
"none" means that no layer crosses the threshold.

- **On SNLI and MNLI the models are as inconsistent on unseen hypotheses as on
  training ones.** RFR on the test hypotheses minus RFR on the training ones is
  -0.62 to +0.17 points on SNLI and -1.82 to -0.09 points on MNLI. The training
  value is inside the interval in all seven combinations of SNLI and in two of the
  seven of MNLI. In the other five, the test value is slightly lower.
- **On ANLI they are far more inconsistent on unseen ones.** RFR is 0.362 to 0.547
  on the test hypotheses, 17.8 to 21.2 points above the training one: 1.5 times as
  high for BERT-base and 1.9 to 2.1 times for the other six models. The ANLI rates
  of Phase A therefore understate what happens on new hypotheses. The number of
  paraphrases does not explain it. A test hypothesis has fewer of them, a mean of
  4.62 for each hypothesis with a paraphrase, against 4.91 in training, and fewer
  paraphrases give fewer chances to flip. ANLI is also the corpus with the largest
  gap between training and test accuracy, but whether that is the reason was not
  tested.
- **The order of the models is almost the same.** The Spearman correlation between
  the RFR of the seven models on the two splits is 0.96 on SNLI and 0.93 on MNLI
  and on ANLI.
- **The crossing layer stays in the same third.** 19 combinations have one on both
  splits. In 11 it is the same layer, in seven it is one layer later on the test
  hypotheses, and on BERT-base x ANLI two layers later. The region is the same in
  all 19. ModernBERT-large x SNLI has no crossing layer on either split, and
  Qwen3-8B-Base x ANLI has one on the training hypotheses only.
- **Unrelated hypotheses cross at almost the same layers.** The control crosses at
  the same layer as the paraphrases in seven of these 19 combinations, one to
  three layers earlier in 11, and three layers later in ModernBERT-large x ANLI.
  The region is the same in 18. The exception, DeBERTa-large x MNLI, crosses at 17
  and its control at 16, the last layer of the middle third. The two combinations
  with no crossing layer on the test hypotheses have none in the control either.
  So the crossing layer mostly shows the depth at which a model separates its
  labels, for any two hypotheses, and not a place where a rewording in particular
  goes wrong. A flipping paraphrase separates from its hypothesis about where a
  hypothesis with another label does.
- **Low confidence finds the inconsistent hypotheses too.** The AUROC is 0.64 to
  0.77, and the paraphrases of low-confidence hypotheses flip 2.0 to 6.0 times as
  often as the rest. Confidence costs one forward pass and needs no bank. The next
  section, [Credibility Next to Confidence](#-credibility-next-to-confidence),
  compares it with Credibility on the same hypotheses.
- **What the verifier rejects.** On the ANLI test split, the gold label gate rejects
  7.9 candidates per hypothesis, against 1.5 in training. A likely reason is that
  the data the verifier was trained on includes the ANLI training split. The
  hypotheses that lose all their paraphrases to this gate alone, 194 on SNLI, 111
  on MNLI and 169 on ANLI, are measured apart, in columns of their own in
  `held_out_summary.csv`, and are not in the table above.

---

## 📡 Credibility Next to Confidence

Credibility needs a bank of the whole training set and a neighbor search at every
layer. The confidence of a model, its largest class probability, needs one forward
pass. This section compares how well a low value of each finds the hypotheses with a
flipping paraphrase, on the same hypotheses. It also measures Credibility on
hypotheses that no model was trained on, and in each part of the network. Nothing is
trained here. The section covers all 21 combinations on seed 2134331396, like
[Phase A on the Test Splits](#-phase-a-on-the-test-splits). The code, the gates and
every table are in
[`Signal-Comparison`](Research-Pipeline/Signal-Comparison/README.md).

- **The hypotheses.** Two groups, each with its own flips: the training hypotheses
  that Phase A evaluated, and the test hypotheses of the previous section. The
  neighbors of both come from the bank of Phase A, the training hypotheses that the
  model classifies correctly, with K = 75. A training hypothesis is never its own
  neighbor, and the test hypotheses are not in the bank.
- **The parts of the network.** Credibility is the mean agreement of the neighbors
  with the predicted label over all layers. The same mean is also taken over the
  lower, the middle and the upper third of the layers, and at the last layer alone.
- **The measure.** AUROC, as in the previous section (0.5 is chance). The difference
  is Credibility minus confidence, with a 95% bootstrap interval over the hypotheses
  (1,000 resamples, the same ones for both signals). A negative difference means that
  the confidence finds the flips better.
- **The checks.** Every gate passed in all 21 combinations. In 20 of them the
  Credibility of the training hypotheses is the one that Phase A recorded, with a mean
  difference below 0.0001. In Qwen3-8B-Base x SNLI the mean difference is 0.0015, and
  79 of the 519,382 training hypotheses and three of the 9,040 test ones got another
  prediction in this run and are left out.

| Combination | Credibility, training | Confidence, training | Difference, training (95% interval) | Credibility, test | Confidence, test | Difference, test (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| BERT-base x SNLI | 0.6711 | 0.7212 | -0.0501 (-0.0520 to -0.0483) | 0.6786 | 0.7214 | -0.0428 (-0.0560 to -0.0294) |
| BERT-base x MNLI | 0.6764 | 0.7319 | -0.0555 (-0.0573 to -0.0536) | 0.6824 | 0.7394 | -0.0570 (-0.0688 to -0.0446) |
| BERT-base x ANLI | 0.7062 | 0.7139 | -0.0077 (-0.0102 to -0.0051) | 0.6684 | 0.7120 | -0.0436 (-0.0680 to -0.0175) |
| RoBERTa-large x SNLI | 0.6547 | 0.7410 | -0.0863 (-0.0884 to -0.0842) | 0.6523 | 0.7615 | -0.1091 (-0.1249 to -0.0934) |
| RoBERTa-large x MNLI | 0.6864 | 0.7696 | -0.0832 (-0.0852 to -0.0811) | 0.6921 | 0.7675 | -0.0754 (-0.0889 to -0.0616) |
| RoBERTa-large x ANLI | 0.6144 | 0.7301 | -0.1156 (-0.1195 to -0.1117) | 0.5846 | 0.6863 | -0.1017 (-0.1309 to -0.0724) |
| DeBERTa-large x SNLI | 0.6665 | 0.7490 | -0.0824 (-0.0844 to -0.0802) | 0.6693 | 0.7580 | -0.0887 (-0.1024 to -0.0735) |
| DeBERTa-large x MNLI | 0.6635 | 0.7738 | -0.1103 (-0.1124 to -0.1082) | 0.6497 | 0.7635 | -0.1138 (-0.1286 to -0.0981) |
| DeBERTa-large x ANLI | 0.6293 | 0.6676 | -0.0383 (-0.0430 to -0.0333) | 0.6401 | 0.6956 | -0.0556 (-0.0852 to -0.0251) |
| DeBERTa-xlarge x SNLI | 0.6437 | 0.7420 | -0.0983 (-0.1005 to -0.0962) | 0.6475 | 0.7603 | -0.1127 (-0.1294 to -0.0975) |
| DeBERTa-xlarge x MNLI | 0.6195 | 0.7554 | -0.1359 (-0.1384 to -0.1334) | 0.6039 | 0.7482 | -0.1443 (-0.1608 to -0.1275) |
| DeBERTa-xlarge x ANLI | 0.6293 | 0.7153 | -0.0860 (-0.0900 to -0.0818) | 0.6025 | 0.6766 | -0.0741 (-0.1043 to -0.0468) |
| ModernBERT-large x SNLI | 0.6219 | 0.7269 | -0.1050 (-0.1071 to -0.1030) | 0.6179 | 0.7393 | -0.1214 (-0.1383 to -0.1053) |
| ModernBERT-large x MNLI | 0.6319 | 0.7376 | -0.1058 (-0.1081 to -0.1032) | 0.6499 | 0.7606 | -0.1108 (-0.1250 to -0.0956) |
| ModernBERT-large x ANLI | 0.6216 | 0.6865 | -0.0649 (-0.0693 to -0.0611) | 0.6027 | 0.7225 | -0.1198 (-0.1530 to -0.0891) |
| Qwen3-8B-Base x SNLI | 0.6227 | 0.6486 | -0.0260 (-0.0284 to -0.0235) | 0.6365 | 0.6629 | -0.0264 (-0.0447 to -0.0090) |
| Qwen3-8B-Base x MNLI | 0.6343 | 0.6183 | +0.0160 (+0.0130 to +0.0189) | 0.6342 | 0.6538 | -0.0196 (-0.0412 to -0.0005) |
| Qwen3-8B-Base x ANLI | 0.6407 | 0.5907 | +0.0500 (+0.0455 to +0.0544) | 0.6354 | 0.6978 | -0.0624 (-0.0868 to -0.0385) |
| Mistral-7B-v0.3 x SNLI | 0.6400 | 0.6881 | -0.0481 (-0.0504 to -0.0458) | 0.6561 | 0.7016 | -0.0455 (-0.0627 to -0.0278) |
| Mistral-7B-v0.3 x MNLI | 0.6364 | 0.6547 | -0.0183 (-0.0218 to -0.0150) | 0.6566 | 0.7052 | -0.0486 (-0.0676 to -0.0290) |
| Mistral-7B-v0.3 x ANLI | 0.6393 | 0.5446 | +0.0947 (+0.0902 to +0.0995) | 0.6371 | 0.6368 | +0.0003 (-0.0278 to +0.0265) |

The unrounded values:
[`credibility_vs_confidence.csv`](Research-Pipeline/Signal-Comparison/results/credibility_vs_confidence.csv).

- **Credibility also works on hypotheses that the model never saw.** Its AUROC is 0.585
  to 0.692 on the test hypotheses, against 0.614 to 0.706 on the training ones, and
  the change within a combination is -0.038 to +0.020. By the rule of Phase A, the
  paraphrases of low-credibility test hypotheses flip 1.86 to 4.16 times as often as
  the rest, against 1.93 to 4.23 in training. The link between low Credibility and
  flips is therefore not limited to hypotheses that the model was trained on.
- **The confidence finds the flips better in most combinations.** On the training
  hypotheses this holds in 18 of the 21, and the interval excludes zero in all 21. On
  the test hypotheses it holds in 20, and the interval excludes zero in these 20. In
  the encoders it holds in all 15 combinations on both splits, by 0.008 to 0.136 in
  training and 0.043 to 0.144 on test. In the decoders the two are closer: on the test
  hypotheses the confidence is ahead by 0.020 to 0.062 in five combinations, and in
  Mistral-7B-v0.3 x ANLI there is no measurable difference.
- **The three exceptions are decoders on training hypotheses.** Credibility is ahead in
  Mistral-7B-v0.3 x ANLI, Qwen3-8B-Base x ANLI and Qwen3-8B-Base x MNLI, by 0.095, 0.050
  and 0.016. This comes from a weaker confidence and not from a stronger Credibility,
  whose AUROC there is 0.634 to 0.641, about the same as in the other three decoder
  combinations. In all six decoder combinations the AUROC of the confidence is lower on
  the training hypotheses than on the test ones, by 0.01 to 0.11. Why was not tested.
- **Groups of the same size give the same picture.** Among the 10% of the hypotheses
  with the lowest value, the flip ratio of the confidence is the higher one in 18 of
  the 21 combinations on each split. It is 2.0 to 6.2 in training and 2.1 to 5.9 on
  test, against 2.0 to 4.5 and 1.9 to 4.5 for Credibility
  ([`signal_comparison.csv`](Research-Pipeline/Signal-Comparison/results/signal_comparison.csv)).
- **Credibility adds to the confidence in the decoders, and little in the encoders.** A
  logistic regression on both signals, each as its rank, in 5-fold cross-validation, is
  compared with one on the confidence alone. In the six decoder combinations the AUROC
  rises by 0.014 to 0.098 in training and by 0.003 to 0.026 on test, and the two
  together are better than either one alone in all six on both splits. In the encoders
  the change is -0.001 to +0.033 in training and -0.001 to +0.010 on test, so there the
  confidence already holds most of what Credibility tells about a flip. The change has
  no interval, so the smallest ones say little.

The AUROC of each part of the network, on the training hypotheses and then on the test
ones:

| Combination | All layers | Lower third | Middle third | Upper third | Last layer |
|---|---:|---:|---:|---:|---:|
| BERT-base x SNLI | 0.6711 / 0.6786 | 0.6345 / 0.6423 | 0.6732 / 0.6768 | 0.5848 / 0.5982 | 0.5263 / 0.5365 |
| BERT-base x MNLI | 0.6764 / 0.6824 | 0.6126 / 0.6163 | 0.6502 / 0.6539 | 0.6738 / 0.6875 | 0.5393 / 0.5629 |
| BERT-base x ANLI | 0.7062 / 0.6684 | 0.6855 / 0.6270 | 0.6661 / 0.6356 | 0.5964 / 0.6181 | 0.5224 / 0.5993 |
| RoBERTa-large x SNLI | 0.6547 / 0.6523 | 0.6028 / 0.6038 | 0.6182 / 0.6110 | 0.6728 / 0.6666 | 0.5059 / 0.5116 |
| RoBERTa-large x MNLI | 0.6864 / 0.6921 | 0.5454 / 0.5398 | 0.6110 / 0.6148 | 0.7123 / 0.7071 | 0.5235 / 0.5326 |
| RoBERTa-large x ANLI | 0.6144 / 0.5846 | 0.5823 / 0.5452 | 0.5928 / 0.5290 | 0.6542 / 0.6413 | 0.5112 / 0.5550 |
| DeBERTa-large x SNLI | 0.6665 / 0.6693 | 0.6005 / 0.6051 | 0.6522 / 0.6519 | 0.6193 / 0.6242 | 0.5370 / 0.5487 |
| DeBERTa-large x MNLI | 0.6635 / 0.6497 | 0.5535 / 0.5568 | 0.6480 / 0.6242 | 0.6860 / 0.6745 | 0.5584 / 0.5649 |
| DeBERTa-large x ANLI | 0.6293 / 0.6401 | 0.5755 / 0.5626 | 0.6304 / 0.5940 | 0.6303 / 0.6917 | 0.5049 / 0.5378 |
| DeBERTa-xlarge x SNLI | 0.6437 / 0.6475 | 0.6252 / 0.6239 | 0.6304 / 0.6318 | 0.6226 / 0.6324 | 0.5152 / 0.5240 |
| DeBERTa-xlarge x MNLI | 0.6195 / 0.6039 | 0.5678 / 0.5549 | 0.5858 / 0.5741 | 0.6339 / 0.6174 | 0.5306 / 0.5397 |
| DeBERTa-xlarge x ANLI | 0.6293 / 0.6025 | 0.5907 / 0.5524 | 0.6161 / 0.5708 | 0.6540 / 0.6489 | 0.5086 / 0.5457 |
| ModernBERT-large x SNLI | 0.6219 / 0.6179 | 0.5979 / 0.5952 | 0.6129 / 0.6046 | 0.5535 / 0.5574 | 0.5584 / 0.5687 |
| ModernBERT-large x MNLI | 0.6319 / 0.6499 | 0.5789 / 0.5612 | 0.5715 / 0.5752 | 0.6459 / 0.6774 | 0.5144 / 0.5427 |
| ModernBERT-large x ANLI | 0.6216 / 0.6027 | 0.5990 / 0.5356 | 0.6085 / 0.5673 | 0.6024 / 0.6424 | 0.5061 / 0.5701 |
| Qwen3-8B-Base x SNLI | 0.6227 / 0.6365 | 0.6050 / 0.6153 | 0.6355 / 0.6482 | 0.5308 / 0.5450 | 0.5096 / 0.5166 |
| Qwen3-8B-Base x MNLI | 0.6343 / 0.6342 | 0.6079 / 0.5986 | 0.6372 / 0.6408 | 0.5218 / 0.5508 | 0.5071 / 0.5197 |
| Qwen3-8B-Base x ANLI | 0.6407 / 0.6354 | 0.6069 / 0.5496 | 0.6483 / 0.6378 | 0.5699 / 0.6675 | 0.5355 / 0.6178 |
| Mistral-7B-v0.3 x SNLI | 0.6400 / 0.6561 | 0.6229 / 0.6337 | 0.6672 / 0.6792 | 0.5660 / 0.5879 | 0.5189 / 0.5313 |
| Mistral-7B-v0.3 x MNLI | 0.6364 / 0.6566 | 0.6209 / 0.6341 | 0.6515 / 0.6759 | 0.5217 / 0.5555 | 0.5125 / 0.5412 |
| Mistral-7B-v0.3 x ANLI | 0.6393 / 0.6371 | 0.6219 / 0.5813 | 0.6487 / 0.6590 | 0.5102 / 0.5884 | 0.5048 / 0.5554 |

The single layers:
[`per_layer.csv`](Research-Pipeline/Signal-Comparison/results/per_layer.csv).

- **The last layer alone is not enough.** Its AUROC is 0.505 to 0.558 on the training
  hypotheses and 0.512 to 0.618 on the test ones, and it is below the one of all layers
  together in every combination on both splits. Most of the information is in
  the layers before it.
- **The most informative third is mostly the one where the model separates its
  labels.** The third with the highest AUROC is the region of the crossing layer in 16
  of the 20 combinations that have one on the training hypotheses, and in 18 of the 19
  that have one on the test ones. In the decoders the highest is the middle third,
  except for Qwen3-8B-Base x ANLI on the test hypotheses, and the middle third alone is
  above all layers together in all six combinations on both splits. In the encoders it
  is most often the upper third, in 8 of the 15 combinations in training and in 11 on
  test.
- **What this means for the study.** To find unstable hypotheses, the confidence is
  usually the better and cheaper signal, and in the decoders Credibility improves it.
  What the confidence cannot show is where inside the network the support is missing,
  because it is one number at the output. The selection of Phase B uses a third
  quantity, the drop of Credibility from a hypothesis to its paraphrases, which is not
  compared here.

---

## 🔨 Phase B: The Intervention

Three arms continue training each eligible seed's Phase A model on added
paraphrases of the hypotheses they select, and all are measured on the same
evaluation paraphrases as Phase A, which reword training hypotheses:

- **targeted**: hypotheses whose paraphrases showed an anomalous credibility
  drop. The claim.
- **random**: the same number of hypotheses drawn at random, held to exactly
  the same number of added rows as targeted. The control.
- **oracle**: hypotheses whose paraphrases actually flipped. A reference,
  defined in the next subsection.

Targeted and random each add 155,090 to 1,000,464 rows, 0.95 to 1.87 times the
size of the original training split.

RFR per arm, five-seed means:

| Combination | Seeds | Baseline | Random | Targeted | Oracle | Random removes | Targeted removes | Targeted - random | Relative to random |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT-base x SNLI | 5 | 0.270 | 0.143 | 0.130 | 0.139 | 47.2% | 51.9% | -1.27 pts | -8.9% |
| BERT-base x MNLI | 5 | 0.341 | 0.225 | 0.205 | 0.210 | 33.9% | 39.7% | -1.98 pts | -8.8% |
| BERT-base x ANLI | 5 | 0.364 | 0.222 | 0.201 | 0.204 | 39.1% | 44.8% | -2.07 pts | -9.4% |
| RoBERTa-large x SNLI | 5 | 0.203 | 0.109 | 0.100 | 0.109 | 46.6% | 50.8% | -0.86 pts | -8.0% |
| RoBERTa-large x MNLI | 5 | 0.192 | 0.135 | 0.124 | 0.142 | 29.7% | 35.5% | -1.11 pts | -8.2% |
| RoBERTa-large x ANLI | 5 | 0.215 | 0.159 | 0.148 | 0.141 | 25.9% | 30.9% | -1.08 pts | -6.8% |
| DeBERTa-large x SNLI | 5 | 0.182 | 0.096 | 0.088 | 0.100 | 47.2% | 51.5% | -0.80 pts | -8.3% |
| DeBERTa-large x MNLI | 5 | 0.179 | 0.132 | 0.116 | 0.129 | 26.6% | 35.4% | -1.57 pts | -12.0% |
| DeBERTa-large x ANLI | 5 | 0.192 | 0.130 | 0.113 | 0.111 | 32.3% | 41.1% | -1.68 pts | -13.0% |
| DeBERTa-xlarge x SNLI | 5 | 0.175 | 0.090 | 0.082 | 0.094 | 48.7% | 53.1% | -0.78 pts | -8.7% |
| DeBERTa-xlarge x MNLI | 0 | - | - | - | - | - | - | - | - |
| DeBERTa-xlarge x ANLI | 5 | 0.187 | 0.134 | 0.127 | 0.116 | 28.6% | 31.9% | -0.61 pts | -4.6% |
| ModernBERT-large x SNLI | 4 | 0.204 | 0.110 | 0.100 | 0.107 | 45.9% | 51.1% | -1.06 pts | -9.6% |
| ModernBERT-large x MNLI | 5 | 0.200 | 0.132 | 0.118 | 0.124 | 34.2% | 41.1% | -1.38 pts | -10.5% |
| ModernBERT-large x ANLI | 5 | 0.217 | 0.147 | 0.128 | 0.124 | 32.2% | 40.8% | -1.85 pts | -12.6% |
| Qwen3-8B-Base x SNLI | 5 | 0.188 | 0.108 | 0.103 | 0.114 | 42.5% | 45.2% | -0.51 pts | -4.7% |
| Qwen3-8B-Base x MNLI | 5 | 0.194 | 0.143 | 0.131 | 0.141 | 26.3% | 32.3% | -1.16 pts | -8.1% |
| Qwen3-8B-Base x ANLI | 5 | 0.194 | 0.140 | 0.131 | 0.141 | 27.6% | 32.5% | -0.95 pts | -6.7% |
| Mistral-7B-v0.3 x SNLI | 5 | 0.194 | 0.103 | 0.096 | 0.110 | 47.1% | 50.5% | -0.65 pts | -6.4% |
| Mistral-7B-v0.3 x MNLI | 5 | 0.185 | 0.127 | 0.114 | 0.121 | 31.3% | 38.6% | -1.36 pts | -10.7% |
| Mistral-7B-v0.3 x ANLI | 5 | 0.187 | 0.135 | 0.127 | 0.134 | 27.9% | 32.2% | -0.80 pts | -6.0% |

"Removes" is the reduction relative to the baseline's RFR. "Targeted - random"
is in percentage points, and "Relative to random" is that difference
as a share of random's RFR. Differences are computed before rounding.

- **Both arms cut RFR substantially.** Random removes 25.9% to 48.7% of the
  baseline RFR, targeted 30.9% to 53.1%.
- **Targeted beats random in all 20 combinations**, by 0.51 to 2.07 points
  (mean 1.18), which is 4.6% to 13.0% of random's RFR (mean 8.6%). The sign
  test over combinations gives 20 of 20, p = 1.9e-06.
- **And in every seed.** In all 99 seeds targeted ends below random, by 0.43
  to 2.30 points, with an exact McNemar p of at most 3.8e-10 and a 95%
  bootstrap interval (10,000 resamples) entirely below zero.
- **With one vote per model**, targeted is better in all seven models,
  p = 0.016. The mean gain of a model is 0.70 to 1.77 points.
- **Most of the improvement comes from adding paraphrases at all.** Random
  itself removes 7.7 points on average. What Credibility adds is the choice of
  hypotheses, with the same amount of data.
- **The depth of the separation is not linked to the repair.** Targeted removes
  41.8% of the baseline RFR on average in the 40 runs that cross in the middle
  third, and 41.2% in the 59 that cross in the upper third.
- **Against the untouched baseline**, targeted is lower in all 99 seeds,
  significant in every one.

### 🎯 The oracle arm

**What it is.** The oracle selects the hypotheses whose paraphrases actually
flipped, the very events RFR counts. It is therefore a reference for selection
by observed failure, not the method under test, and it is not a ceiling
either. Targeted reads the same paraphrases through Credibility alone and
does not use the flip label.

**Its size is not matched.** Targeted and random are held to the same row
count, while the oracle keeps the rows its own selection yields, which is fewer in
every combination, 46% to 97% of targeted's:

| Combination | Targeted rows added | Oracle rows added | Oracle / targeted | Targeted - oracle RFR |
|---|---:|---:|---:|---:|
| BERT-base x SNLI | 863,947 | 654,850 | 0.76 | -0.86 pts |
| BERT-base x MNLI | 706,078 | 619,672 | 0.88 | -0.48 pts |
| BERT-base x ANLI | 304,514 | 283,466 | 0.93 | -0.35 pts |
| RoBERTa-large x SNLI | 825,702 | 495,181 | 0.60 | -0.90 pts |
| RoBERTa-large x MNLI | 587,054 | 350,139 | 0.60 | -1.86 pts |
| RoBERTa-large x ANLI | 169,033 | 164,477 | 0.97 | +0.71 pts |
| DeBERTa-large x SNLI | 705,569 | 442,176 | 0.63 | -1.16 pts |
| DeBERTa-large x MNLI | 525,590 | 328,737 | 0.63 | -1.28 pts |
| DeBERTa-large x ANLI | 180,756 | 147,335 | 0.82 | +0.20 pts |
| DeBERTa-xlarge x SNLI | 821,187 | 423,958 | 0.52 | -1.23 pts |
| DeBERTa-xlarge x ANLI | 155,090 | 143,719 | 0.93 | +1.14 pts |
| ModernBERT-large x SNLI | 754,875 | 496,223 | 0.66 | -0.72 pts |
| ModernBERT-large x MNLI | 612,260 | 374,633 | 0.61 | -0.62 pts |
| ModernBERT-large x ANLI | 175,120 | 168,072 | 0.96 | +0.46 pts |
| Qwen3-8B-Base x SNLI | 1,000,464 | 458,734 | 0.46 | -1.08 pts |
| Qwen3-8B-Base x MNLI | 633,050 | 361,372 | 0.57 | -0.92 pts |
| Qwen3-8B-Base x ANLI | 246,927 | 149,677 | 0.61 | -0.96 pts |
| Mistral-7B-v0.3 x SNLI | 920,530 | 473,963 | 0.51 | -1.36 pts |
| Mistral-7B-v0.3 x MNLI | 559,189 | 347,704 | 0.62 | -0.74 pts |
| Mistral-7B-v0.3 x ANLI | 236,049 | 143,905 | 0.61 | -0.75 pts |

Row counts are five-seed means (four for ModernBERT-large x SNLI). The size
follows from the definition of each arm: in 97 of the 99 runs, fewer hypotheses
have a flip than an anomalous drop. The number of hypotheses that flipped is
given, so the oracle cannot be matched to the other two.

- **Targeted ends below the oracle in 16 of 20 combinations.** The oracle is
  lower in four, all on ANLI: RoBERTa-large, DeBERTa-large, DeBERTa-xlarge and
  ModernBERT-large.
- **By seed:** targeted significantly lower in 78, the oracle significantly
  lower in 19 (all on those four ANLI combinations), no significant
  difference in 2 (BERT-base x ANLI and DeBERTa-large x ANLI, one seed each).
- **Size and selection are confounded in this comparison.** In the 14
  combinations where the oracle adds less than 80% of targeted's rows,
  targeted is lower in all 14. In the 6 where it adds 80% or more, the oracle
  is lower in 4. The 16 of 20 therefore cannot be read as the signal
  outperforming knowledge of the outcome. What it does show is that the arm
  selected by Credibility, with no access to the outcome, ends at most 1.14
  points above the outcome-selected arm, and below it in 16 combinations.
- **The two selections overlap.** On seed 2134331396, in the 19 combinations
  that ran Phase B on it, targeted includes 59% to 78% of the hypotheses that
  the oracle selects, while it takes 21% to 39% of all the evaluated
  hypotheses. Of the hypotheses in targeted, 34% to 64% have a flip
  ([`arm_overlap.csv`](Research-Pipeline/Flip-Analysis/results/arm_overlap.csv)).

### 📏 Secondary metrics and the accuracy guardrail

- **Against the baseline, targeted improves every consistency metric in all
  20 combinations:** paraphrastic consistency by 0.022 to 0.062, pattern
  accuracy by 0.060 to 0.161, and the strict fooling rate falls by 0.005 to
  0.106.
- **Against random:** paraphrastic consistency and pattern accuracy are
  higher in all 20 combinations. The strict fooling rate is lower in 15. The
  five exceptions are all on MNLI (BERT-base, RoBERTa-large, DeBERTa-large,
  ModernBERT-large and Qwen3-8B-Base), by at most 0.006.
- **Test accuracy holds.** Targeted against baseline: -0.008 to +0.017.
  Random against baseline: -0.005 to +0.013. Targeted against random: -0.005
  to +0.010. The two largest drops, on Qwen3-8B-Base x ANLI (-0.0083) and
  BERT-base x ANLI (-0.0066), occur under random as well (-0.0035 and
  -0.0051). The reduction
  in inconsistency is not bought with a systematic loss of accuracy (see
  [The Role of Each Data Split](#-the-role-of-each-data-split)).

---

## ❓ Answers to the Research Questions

**Main question: does semantic inconsistency arise already in the internal
representations, not only in the output?** Not at the representation stage, and
where it does arise depends on the architecture. No combination's
representations separate in the lower third of the network. In the encoders,
the hypothesis and its flipping paraphrase are represented alike through most
of the network and separate in the upper third, at the decision layers, in 13
of 15 combinations. In the decoders they separate in the middle third, in all
six combinations. In 104 of the 105 runs the separation sits at an identifiable
layer. Two unrelated hypotheses with different predicted labels separate at almost
the same layers, so the layer says where a model separates its labels more than
it says something special about rewording
([Phase A on the Test Splits](#-phase-a-on-the-test-splits)). And the
inconsistency is foreseeable from inside the model: in all 105
runs Credibility, read from the internal layers' neighborhoods in the training
data, predicts which hypotheses' paraphrases flip (Q1).

**Q1: Is low Credibility associated with semantic inconsistency?** Yes, in
all 21 combinations and all 105 runs. Low-credibility hypotheses' paraphrases
flip 1.81 to 4.23 times as often per run, and the correlation between the
credibility drop and inconsistency is positive in every run (0.104 to 0.340).
On one seed, low Credibility goes with flips on the test hypotheses as well. It is
not the strongest signal for finding them: the confidence of the model does it better
in most combinations, and in the decoders the two together do better than either one
alone
([Credibility Next to Confidence](#-credibility-next-to-confidence)).

**Q2: In which layer region is the problem most pronounced, and what does it
imply?** In the encoders, mostly the upper third: 13 of 15 combinations cross
in the `classifier` region, where by the method's reading the two sentences
are represented alike until late and the final decision is what differs. In
the decoders, the middle third: all six combinations cross in the `reasoning`
region, where by the same reading the inference goes wrong mid-model. No
combination crosses in the lower third, so by that reading in no model are a
hypothesis and its flipping paraphrase encoded apart from the start. On the test
hypotheses the region is the same in all 19 combinations that have one on both
splits. The control limits the reading: pairs of unrelated hypotheses with
different predicted labels cross in the same region in 18 of the 19, so the region
is where the model separates its labels in general
([Phase A on the Test Splits](#-phase-a-on-the-test-splits)). Credibility points to
the same place: the third of the network where low agreement goes most with flips is
the region of the crossing layer in 16 of 20 combinations on training hypotheses and
in 18 of 19 on test ones
([Credibility Next to Confidence](#-credibility-next-to-confidence)).

**Q3: Can Credibility serve as a signal for targeted model improvement?**
Yes. At an equal number of added rows, augmenting the hypotheses Credibility
flags beats augmenting random ones in all 20 eligible combinations (sign test
p = 1.9e-06) and in all 99 seeds, by 0.51 to 2.07 points of RFR (4.6% to 13.0%
relative to random), with test accuracy within -0.008 to +0.017 of the
baseline. Selection and evaluation use the same training hypotheses, so gains on
unseen hypotheses were not tested ([Limitations](#-limitations)).

---

## 🧭 Answers by Axis

**Depth: DeBERTa-large (24 layers) to DeBERTa-xlarge (48).** The split stays
in the upper part of the network: layers 16 to 17 of 24 for large (relative
depth 0.67 to 0.71) and 35 to 41 of 48 for xlarge (0.74 to 0.85). Doubling
depth moves it slightly later in relative terms, from the edge of the
`reasoning` region into `classifier` on SNLI. RFR is lower for xlarge on all
three corpora, by 0.004 to 0.007. On MNLI xlarge returns `classifier` on all
five seeds, so Phase B does not run there.

**Generation: RoBERTa-large (2019) to ModernBERT-large (2024).** Both cross in
the `classifier` region: RoBERTa-large at 20 to 21 of 24 (0.86 to 0.88),
ModernBERT-large at 19 to 24 of 28 (0.68 to 0.81). ModernBERT-large's RFR is
0.002 to 0.009 higher, depending on the corpus. Test accuracy is within 0.004
on SNLI and MNLI, and ModernBERT-large is higher on ANLI, 0.599 against 0.551.
The finding is not a residue of 2019-era pretraining.

**Architecture: encoders to decoders.** The decoders cross in the middle
third in all six combinations, the encoders in the upper third in 13 of 15.
Credibility predicts inconsistency in both, every decoder run qualifies for
Phase B, and targeted beats random in all six decoder combinations.
The decoders reach the highest ANLI accuracy in the study, 0.715 and 0.712.

**Family: Qwen3-8B-Base against Mistral-7B-v0.3.** Both cross in the middle
third, but at different relative depths: Qwen at 22 to 23 of 36 (0.62 to
0.64), Mistral at 13 to 15 of 32 (0.43 to 0.47). The region is shared across
the two families, and the exact depth is family-specific. Their RFR is nearly the
same (0.188 to 0.194 against 0.185 to 0.194).

---

## 📝 Notes on Reading the Numbers

- **Pattern accuracy equals 1 - RFR in Phase A.** PA's formula is the
  original one from SpaceNLI (Abzianidze, Zwarts and Winter, 2023), as MERGE
  uses it (Zgreabăn, Deoskar and Abzianidze, 2026), at a threshold of 1.0,
  which at five or fewer variants is the same as the 0.9 quality threshold of
  the MERGE preprint (2025). The identity comes from
  the evaluation set, not the formula: only hypotheses the model classifies
  correctly are evaluated, and every paraphrase preserves the label, so a
  pattern is fully correct exactly when no paraphrase flips. In the Phase B
  arms it holds to within 0.0021, because the retrained arm misclassifies 0.02%
  to 1.02% of the evaluated hypotheses. PA is reported for comparability with
  the literature, and here it carries no information beyond RFR.
- **Wrong but consistent answers.** RFR compares an arm with its own prediction,
  so it counts an answer that is wrong but stays the same as consistent. This
  cannot explain the gain of targeted: PA counts only correct answers and
  favors targeted over random in all 20 combinations, and every arm still
  classifies at least 98.97% of the evaluated hypotheses correctly.
- **Region labels near a boundary.** The region is read from the crossing
  layer with `<=` at L/3 and 2L/3, so a label is only as decisive as the
  distance from the boundary. DeBERTa-large x SNLI crosses at layer 16 of 24,
  exactly 2/3, and is `reasoning` by that rule. One layer later it would be
  `classifier`. ModernBERT-large x SNLI crosses at 19 of 28, one third of a
  layer above 2/3. Qwen3-8B-Base crosses at 22 to 23 of 36, one to two layers
  below 2/3. The layer is reported beside every label for this reason.
- **Exemptions.** Six seeds have no Phase B arms. All five seeds of
  DeBERTa-xlarge x MNLI return `classifier`: the paraphrases' credibility stays
  within one standard deviation of the hypotheses' while answers still flip,
  so more data is not the indicated lever. Seed 2134331396 of
  ModernBERT-large x SNLI returns `classifier` as well, and on that seed the
  flipping pairs never cross the distance threshold, so it has no crossing
  layer and no region. That combination's crossing layer and Phase B results
  are over its other four seeds.
- **The 20 percent that is left out gives the same picture.** In all 105 runs,
  the correlation between the drop and flips on the validation portion differs
  from the reported one by less than 0.025. On seed 2134331396, the low/high
  flip ratio over all the hypotheses differs from the reported one by less than
  0.03
  ([`diagnosis_80_and_100.csv`](Research-Pipeline/Flip-Analysis/results/diagnosis_80_and_100.csv)).
- **The threshold of one standard deviation.** Phase A uses it in three places,
  and each was repeated with 0.5 to 2 standard deviations, from the saved
  results
  ([`check_thresholds.py`](Research-Pipeline/Flip-Analysis/check_thresholds.py)).
  The low/high flip ratio is above 1 in all 21 combinations at every value,
  from 1.81 to 6.12, and in each of them it grows as the threshold becomes
  stricter
  ([`threshold_flip_ratio.csv`](Research-Pipeline/Flip-Analysis/results/threshold_flip_ratio.csv)).
  From 0.75 to 2, no combination crosses in the lower third of the network. At
  0.5, three do
  ([`threshold_crossing_layer.csv`](Research-Pipeline/Flip-Analysis/results/threshold_crossing_layer.csv)).
  Both are on seed 2134331396. The rule that decides which runs enter Phase B is
  the part that does depend on the value: 105 of the 105 runs enter at 0.75, 99
  at 1 and 57 at 2
  ([`threshold_phase_b_rule.csv`](Research-Pipeline/Flip-Analysis/results/threshold_phase_b_rule.csv)).
- **Hypotheses with fewer than five paraphrases.** RFR counts a hypothesis with
  any flip, so it can depend on how many paraphrases a hypothesis has. On seed
  2134331396, counting only the hypotheses with exactly five lowers RFR by 0.14
  to 0.50 points
  ([`rfr_by_paraphrase_count.csv`](Research-Pipeline/Flip-Analysis/results/rfr_by_paraphrase_count.csv)).
- **Inputs longer than the limit.** The encoders read at most 128 tokens and
  the decoders 256. These limits cut no training pair on SNLI and fewer than
  0.3% on MNLI. On ANLI, whose premises are longer, they cut 5.3% to 6.3% of
  the pairs in the encoders and 0.03% in the decoders. In nearly all of these
  pairs the encoders lose only the end of the premise. The counts are over the
  training pairs in the evaluation banks
  ([`truncation.csv`](Research-Pipeline/Flip-Analysis/results/truncation.csv)).
- **105 runs, 97 distinct Phase A models.** 19 combinations are trained with
  five seeds each, 95 models, and the two published checkpoints are one model
  each.
- **Zero spread on the published checkpoints.** RoBERTa-large x MNLI and
  DeBERTa-large x MNLI load the same published weights on every seed, and
  every Phase A number for them is identical across the five seeds (standard
  deviation at most 1.5e-15, floating-point noise). Any non-determinism in
  encoding, neighbor search or metric computation would have shown up here,
  and none did. Their Phase B numbers do vary, because each arm trains with its
  own seed.
- **The p-values are small because n is large.** Each per-seed test pairs
  158,610 to 520,831 hypotheses, so a difference of under half a point is
  already significant. The effect size, the difference in points, is the
  number to read.
- **The test accuracies.** SNLI is the official test split, MNLI the
  mismatched development set, ANLI the three test rounds combined. On ANLI, the
  comparison with the published reference is in
  [The Role of Each Data Split](#-the-role-of-each-data-split).

---

# 🚧 Part IX: Limitations, Compute and Ethics

## 🚨 Limitations

- **Only a small sample of the paraphrases was checked by hand.** Every
  paraphrase passed fixed gates, among them the verifier's test that it and the
  hypothesis entail each other, and the banks hold no repeated paraphrase or
  augmentation ([Why the Banks Are Sound and Do Not Bias the
  Study](#-why-the-banks-are-sound-and-do-not-bias-the-study)). A manual check of
  a few hundred paraphrases found no problem, but a few hundred against 5,268,551
  evaluation and 5,232,386 augmentation paraphrases cannot bound the error
  rate, and no systematic human annotation was done. Checking them by hand was
  not feasible at this scale. Every model and arm reads the same banks, so an
  accepted paraphrase that changes the meaning is the same input for all of
  them, but its effect need not be equal: a model that correctly reads a
  changed meaning is counted as flipping. In Phase B, such a paraphrase becomes
  a training row with the wrong label. Annotating a larger random sample by
  hand would measure this error rate.
- **One generator, one verifier, one side of the pair.** The rewording measured
  is the kind one T5-base generator produces and one DeBERTaV3 verifier
  accepts. Rewordings made by other models or by rule may flip the models at
  other rates. Only the hypothesis is reworded. The premise is never changed.
- **English only, one task.** The three corpora are English NLI. Whether the
  findings hold in other languages or other tasks is not tested.
- **Absolute fooling rates do not transfer across papers.** A hypothesis keeps
  between one and five paraphrases (a mean of 4.78 to 4.93), where the source
  papers fix the count, so the rates compare within this study and not with
  published numbers ([Evaluation Metrics](#-evaluation-metrics)).
- **Tuning ranked on a proxy and stopped short of its budget.** Hyperparameters
  were ranked on 50,000 training rows and 5,000 validation rows (all 3,200
  validation rows on ANLI), and no cell reached its budget of 100 completed trials (the searches
  ended between 30 and 91). A longer search could change a selected
  configuration ([Part VII](#-part-vii-tuning-as-run)).
- **Two cells do not vary across seeds in Phase A.** RoBERTa-large x MNLI and
  DeBERTa-large x MNLI load the same published checkpoint on every seed, so
  their five Phase A seeds repeat one model rather than sample five trainings
  ([Notes on Reading the Numbers](#-notes-on-reading-the-numbers)).
- **Credibility is shown to predict and to help, not to explain.** Phase A shows
  that low Credibility goes with flips in every run, and Phase B that data
  chosen by it lowers the fooling rate more than random data of the same size.
  Neither shows that the neighborhoods Credibility reads are what makes a
  paraphrase flip.
- **Credibility is not the strongest signal for finding unstable hypotheses.** On one
  seed, the confidence of the model finds them better in 18 of the 21 combinations on
  training hypotheses and in 20 on test ones, at the cost of one forward pass
  ([Credibility Next to Confidence](#-credibility-next-to-confidence)). Phase B
  selects by the drop of Credibility, and no arm selects by confidence, so whether such
  a selection would repair as much is not known.
- **The crossing layer is not specific to paraphrases.** On the test hypotheses,
  random pairs of unrelated hypotheses with different predicted labels cross at
  the same layer as the flipping paraphrases or up to three layers away. The layer
  shows where a model separates its labels, and does not by itself locate a cause
  of the inconsistency
  ([Phase A on the Test Splits](#-phase-a-on-the-test-splits)).
- **On ANLI, training hypotheses understate the inconsistency.** Phase A and Phase B
  measure RFR on training hypotheses. On the test hypotheses of ANLI it is 1.5 to
  2.1 times as high, and on SNLI and MNLI it is about the same. The test splits
  were measured on one seed
  ([Phase A on the Test Splits](#-phase-a-on-the-test-splits)).
- **Gains on unseen hypotheses were not tested.** Selection and evaluation use
  the same training hypotheses, and targeted is chosen from the evaluation
  paraphrases that RFR is then measured on. The added paraphrases never repeat
  an evaluation paraphrase of the same hypothesis, and the comparison with
  random is even: the same number of hypotheses, the same number of added rows
  and the same evaluation set. RFR covers every evaluated hypothesis, of which
  each run's targeted selection takes 19% to 41%. Whether the advantage carries
  over to hypotheses outside this set is not known.
- **The verdict favors `generalization` by construction.** It is measured on
  rows selected for a large drop, and over all rows the scenario reads
  `within_normal_range` in all 105 runs ([Phase A: Method](#-phase-a-method)). It
  decides which runs enter Phase B and does not enter the comparison between
  the arms.
- **The drop is not fully independent of the flip.** A paraphrase's Credibility
  is computed for its own predicted label, so a flip can change the drop. This
  touches the correlation and the targeted selection. It does not touch the
  low/high flip ratio, whose groups depend on the hypothesis alone.
- **One remedy, one schedule.** Phase B tests one data-side remedy, trained with
  one fixed schedule, one epoch at 0.2 of the tuned learning rate, so whether
  other schedules would widen or narrow the gaps is not known. Where the verdict
  is `classifier` (all five seeds of DeBERTa-xlarge x MNLI and one seed of
  ModernBERT-large x SNLI), more data is not the indicated lever, and no remedy
  at the classifier was tested.
- **The oracle comparison mixes size with selection.** The oracle adds 46% to
  97% of targeted's rows, so its higher fooling rate in 16 of 20 combinations
  may reflect fewer added rows rather than worse selection
  ([The oracle arm](#-the-oracle-arm)).
- **Region labels near a boundary.** A crossing layer at or near L/3 or 2L/3
  gives a label that one layer could change
  ([Notes on Reading the Numbers](#-notes-on-reading-the-numbers)).
- **The link to hypothesis length is observed, not tested.** Hypothesis length
  lines up with almost every difference between the corpora's banks, but no
  experiment varies length to test it ([Datasets](#-datasets)).

## 💻 Compute and Software

**Hardware.** Every job ran on Ben-Gurion University's SLURM cluster with one
GPU. Of the GPU-hours below, 74% ran on RTX 6000 cards (48GB), 26% on RTX 3090
cards (24GB) and under one GPU-hour on older cards.

**GPU time.** Taken from the scheduler's accounting records (`sacct`) as elapsed
time times the GPUs allocated, for the GPU jobs of the run reported here, between
July 20 and December 18, 2026:

- **Paraphrase banks:** the three jobs that wrote the evaluation banks, and for
  each augmentation bank, its generation jobs from the first one whose output is
  kept
- **Optuna tuning:** every tuning job that ran while its cell's Optuna studies
  were recording the trials they hold
- **Phase A and Phase B:** for each combination, every job from the one that
  wrote the first seed's Phase A record to the one that sealed its last Phase B
  record

Jobs inside these spans that failed, ran out of memory, reached their time
limit or were canceled are counted, since running the study included them.

| Stage | Jobs | GPU-hours |
|---|---:|---:|
| Paraphrase banks | 18 | 211.5 |
| Optuna tuning | 88 | 2,888.0 |
| Phase A | 108 | 1,222.6 |
| Phase B | 424 | 3,933.3 |
| **Total** | **638** | **8,255.4** |

Qwen3-8B-Base and Mistral-7B-v0.3 account for 61% of the total.

**Software.** The versions installed in the study's conda environment,
`nlu_env`, when the study ended. The `+cu130` in the PyTorch version marks its
CUDA 13.0 build. The minimum versions the code requires are in
[`setup-files/requirements.txt`](setup-files/requirements.txt).

| Package | Version |
|---|---|
| Python | 3.13.14 |
| `torch` | 2.13.0+cu130 |
| `transformers` | 5.14.1 |
| `datasets` | 5.0.0 |
| `accelerate` | 1.14.0 |
| `optuna` | 4.9.0 |
| `numpy` | 2.5.1 |
| `pandas` | 3.0.3 |

## 🧭 Ethics and Intended Use

- **Data.** The study uses three public corpora under their own licenses (the
  release terms are in [Contributions](#-contributions)). It collects no
  personal data, and no text enters the study except the corpora's own and the
  paraphrases generated from them.
- **No human subjects.** No annotators, crowdworkers or study participants took
  part. Every judgment beyond the corpora's own labels comes from the verifier,
  apart from a manual check of a few hundred paraphrases, the point
  [Limitations](#-limitations) opens with.
- **Inherited bias.** Crowdsourced NLI corpora carry annotation artifacts that
  let a model guess the label from the hypothesis alone ([Gururangan et al.,
  2018](https://aclanthology.org/N18-2017/), [Poliak et al.,
  2018](https://aclanthology.org/S18-2023/)), and SNLI's hypotheses contain
  stereotyped associations ([Rudinger, May and Van Durme,
  2017](https://aclanthology.org/W17-1609/)). The models trained here learn from
  that data, and the banks reword its hypotheses, so both carry the same
  content. The study neither measures nor reduces these biases.
- **Machine-generated text.** The paraphrases are written by a model trained on
  gpt-3.5-turbo paraphrases (Vorobev and Kuznetsov, 2023b) and may repeat that
  model's habits and errors. The released banks are machine-generated text, and
  each bank card names the generator that wrote it.
- **Intended use.** The fine-tuned models and the banks are research artifacts,
  released to reproduce and extend this study, and the models are not meant for
  decisions about people. Credibility was tested on three English corpora and on
  paraphrase flips only, and a high Credibility does not certify that a
  prediction is correct. The banks and models derived from ANLI are for
  non-commercial use.

---

# 📚 References

**Fragility and consistency of NLI models**

- Abzianidze, Zwarts and Winter (2023). *SpaceNLI: Evaluating the Consistency of Predicting Inferences in Space.* Proceedings of the 4th Natural Logic Meets Machine Learning Workshop (NALOMA), 12-24. [aclanthology.org/2023.naloma-1.2](https://aclanthology.org/2023.naloma-1.2/)
- Arakelyan (2025). *Reasoning Inconsistencies and How to Mitigate Them in Deep Learning.* PhD thesis, University of Copenhagen. [arXiv:2504.02577](https://arxiv.org/abs/2504.02577)
- Arakelyan, Liu and Augenstein (2024). *Semantic Sensitivities and Inconsistent Predictions: Measuring the Fragility of NLI Models.* EACL 2024, 432-444. [aclanthology.org/2024.eacl-long.27](https://aclanthology.org/2024.eacl-long.27/)
- Glockner, Shwartz and Goldberg (2018). *Breaking NLI Systems with Sentences that Require Simple Lexical Inferences.* ACL 2018, 650-655. [aclanthology.org/P18-2103](https://aclanthology.org/P18-2103/)
- Han, Rizk and Santosh (2026). *Fragile Reasoning: A Mechanistic Analysis of LLM Sensitivity to Meaning-Preserving Perturbations.* arXiv preprint. [arXiv:2604.01639](https://arxiv.org/abs/2604.01639)
- Jang, Kwon and Lukasiewicz (2021). *Accurate, yet Inconsistent? Consistency Analysis on Language Understanding Models.* arXiv preprint. [arXiv:2108.06665](https://arxiv.org/abs/2108.06665)
- Laban, Schnabel, Bennett and Hearst (2022). *SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization.* Transactions of the Association for Computational Linguistics 10, 163-177. [aclanthology.org/2022.tacl-1.10](https://aclanthology.org/2022.tacl-1.10/)
- McCoy, Pavlick and Linzen (2019). *Right for the Wrong Reasons: Diagnosing Syntactic Heuristics in Natural Language Inference.* ACL 2019, 3428-3448. [aclanthology.org/P19-1334](https://aclanthology.org/P19-1334/)
- Naik, Ravichander, Sadeh, Rose and Neubig (2018). *Stress Test Evaluation for Natural Language Inference.* COLING 2018, 2340-2353. [aclanthology.org/C18-1198](https://aclanthology.org/C18-1198/)
- Richardson, Hu, Moss and Sabharwal (2020). *Probing Natural Language Inference Models through Semantic Fragments.* AAAI 2020, 8713-8721. [doi.org/10.1609/aaai.v34i05.6397](https://doi.org/10.1609/aaai.v34i05.6397)
- Srikanth, Carpuat and Rudinger (2024). *How Often Are Errors in Natural Language Reasoning Due to Paraphrastic Variability?* Transactions of the Association for Computational Linguistics 12, 1143-1162. [aclanthology.org/2024.tacl-1.63](https://aclanthology.org/2024.tacl-1.63/)
- Verma, Lal, Sinha, Van Durme and Poliak (2023). *Evaluating Paraphrastic Robustness in Textual Entailment Models.* ACL 2023, Short Papers, 880-892. [aclanthology.org/2023.acl-short.76](https://aclanthology.org/2023.acl-short.76/)
- Wu and Last (2025). *Transitive Self-Consistency Evaluation of NLI Models without Gold Labels.* EMNLP 2025, 22626-22642. [aclanthology.org/2025.emnlp-main.1152](https://aclanthology.org/2025.emnlp-main.1152/)
- Zgreabăn, Deoskar and Abzianidze (2025). *MERGE: Minimal Expression-Replacement GEneralization Test for Natural Language Inference.* arXiv preprint, the version that sets the 90 percent quality threshold. [arXiv:2510.24295](https://arxiv.org/abs/2510.24295)
- Zgreabăn, Deoskar and Abzianidze (2026). *MERGE: Minimal Expression-Replacement GEneralization Test for Natural Language Inference.* Proceedings of the 9th BlackboxNLP Workshop, 937-964. [aclanthology.org/2026.blackboxnlp-1.53](https://aclanthology.org/2026.blackboxnlp-1.53/)

**Bias in NLI data**

- Gururangan, Swayamdipta, Levy, Schwartz, Bowman and Smith (2018). *Annotation Artifacts in Natural Language Inference Data.* NAACL-HLT 2018, 107-112. [aclanthology.org/N18-2017](https://aclanthology.org/N18-2017/)
- Poliak, Naradowsky, Haldar, Rudinger and Van Durme (2018). *Hypothesis Only Baselines in Natural Language Inference.* \*SEM 2018, 180-191. [aclanthology.org/S18-2023](https://aclanthology.org/S18-2023/)
- Rudinger, May and Van Durme (2017). *Social Bias in Elicited Natural Language Inferences.* Proceedings of the First ACL Workshop on Ethics in Natural Language Processing, 74-79. [aclanthology.org/W17-1609](https://aclanthology.org/W17-1609/)

**Deep k-Nearest Neighbors, model internals, calibration and conformal prediction**

- Li, Chen, He and Xue (2019). *AdvKnn: Adversarial Attacks On K-Nearest Neighbor Classifiers With Approximate Gradients.* arXiv preprint. [arXiv:1911.06591](https://arxiv.org/abs/1911.06591)
- Papernot and McDaniel (2018). *Deep k-Nearest Neighbors: Towards Confident, Interpretable and Robust Deep Learning.* arXiv preprint. [arXiv:1803.04765](https://arxiv.org/abs/1803.04765)
- Rajani, Krause, Yin, Niu, Socher and Xiong (2020). *Explaining and Improving Model Behavior with k Nearest Neighbor Representations.* arXiv preprint. [arXiv:2010.09030](https://arxiv.org/abs/2010.09030)
- Shafer and Vovk (2008). *A Tutorial on Conformal Prediction.* Journal of Machine Learning Research 9, 371-421. [jmlr.org/papers/v9/shafer08a](https://jmlr.org/papers/v9/shafer08a.html)
- Sitawarin and Wagner (2019). *On the Robustness of Deep K-Nearest Neighbors.* 2019 IEEE Security and Privacy Workshops (SPW), 1-7. [doi.org/10.1109/SPW.2019.00014](https://doi.org/10.1109/SPW.2019.00014)
- Swayamdipta, Schwartz, Lourie, Wang, Hajishirzi, Smith and Choi (2020). *Dataset Cartography: Mapping and Diagnosing Datasets with Training Dynamics.* EMNLP 2020, 9275-9293. [aclanthology.org/2020.emnlp-main.746](https://aclanthology.org/2020.emnlp-main.746/)
- Ulanovski, Blyachman and Bechler-Speicher (2026). *Improving LLM Final Representations with Inter-Layer Geometry.* NeurIPS 2026. [neurips.cc/virtual/2026/poster/150649](https://neurips.cc/virtual/2026/poster/150649), [arXiv:2603.22665](https://arxiv.org/abs/2603.22665)
- Wallace, Feng and Boyd-Graber (2018). *Interpreting Neural Networks with Nearest Neighbors.* Proceedings of the 2018 EMNLP Workshop BlackboxNLP, 136-144. [aclanthology.org/W18-5416](https://aclanthology.org/W18-5416/)
- Xiong, Deng, Koh, Wu, Li, Xu and Hooi (2023). *Proximity-Informed Calibration for Deep Neural Networks.* NeurIPS 2023, 68511-68538. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2023/file/d826f5aadb26db488b8686097ceea2d1-Paper-Conference.pdf)

**NLI corpora**

- Bowman, Angeli, Potts and Manning (2015). *A Large Annotated Corpus for Learning Natural Language Inference.* EMNLP 2015, 632-642. [aclanthology.org/D15-1075](https://aclanthology.org/D15-1075/) (SNLI)
- Liu, Swayamdipta, Smith and Choi (2022). *WANLI: Worker and AI Collaboration for Natural Language Inference Dataset Creation.* Findings of EMNLP 2022, 6826-6847. [aclanthology.org/2022.findings-emnlp.508](https://aclanthology.org/2022.findings-emnlp.508/) (WANLI, in the verifier's training data)
- Nie, Chen and Bansal (2019). *Combining Fact Extraction and Verification with Neural Semantic Matching Networks.* AAAI 2019, 6859-6866. [doi.org/10.1609/aaai.v33i01.33016859](https://doi.org/10.1609/aaai.v33i01.33016859) (FEVER-NLI, in the verifier's training data)
- Nie, Williams, Dinan, Bansal, Weston and Kiela (2020). *Adversarial NLI: A New Benchmark for Natural Language Understanding.* ACL 2020, 4885-4901. [aclanthology.org/2020.acl-main.441](https://aclanthology.org/2020.acl-main.441/) (ANLI)
- Parrish, Huang, Agha, Lee, Nangia, Warstadt, Aggarwal, Allaway, Linzen and Bowman (2021). *Does Putting a Linguist in the Loop Improve NLU Data Collection?* Findings of EMNLP 2021, 4886-4901. [aclanthology.org/2021.findings-emnlp.421](https://aclanthology.org/2021.findings-emnlp.421/) (LingNLI, in the verifier's training data)
- Williams, Nangia and Bowman (2018). *A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference.* NAACL-HLT 2018, 1112-1122. [aclanthology.org/N18-1101](https://aclanthology.org/N18-1101/) (MultiNLI)

**Models**

- Devlin, Chang, Lee and Toutanova (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL-HLT 2019, 4171-4186. [aclanthology.org/N19-1423](https://aclanthology.org/N19-1423/)
- He, Gao and Chen (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.* ICLR 2023. [arXiv:2111.09543](https://arxiv.org/abs/2111.09543) (the verifier's base model)
- He, Liu, Gao and Chen (2021). *DeBERTa: Decoding-enhanced BERT with Disentangled Attention.* ICLR 2021. [arXiv:2006.03654](https://arxiv.org/abs/2006.03654)
- Jiang, Sablayrolles, Mensch, Bamford, Chaplot, de las Casas, Bressand, Lengyel, Lample, Saulnier, Renard Lavaud, Lachaux, Stock, Le Scao, Lavril, Wang, Lacroix and El Sayed (2023). *Mistral 7B.* arXiv preprint. [arXiv:2310.06825](https://arxiv.org/abs/2310.06825)
- Liu, Ott, Goyal, Du, Joshi, Chen, Levy, Lewis, Zettlemoyer and Stoyanov (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* arXiv preprint. [arXiv:1907.11692](https://arxiv.org/abs/1907.11692)
- Raffel, Shazeer, Roberts, Lee, Narang, Matena, Zhou, Li and Liu (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.* Journal of Machine Learning Research 21(140), 1-67. [jmlr.org/papers/v21/20-074](https://jmlr.org/papers/v21/20-074.html) (T5, the paraphrase generator's base model)
- Warner, Chaffin, Clavie, Weller, Hallstrom, Taghadouini, Gallagher, Biswas, Ladhak, Aarsen, Adams, Howard and Poli (2025). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference.* ACL 2025, 2526-2547. [aclanthology.org/2025.acl-long.127](https://aclanthology.org/2025.acl-long.127/)
- Yang et al. (2025). *Qwen3 Technical Report.* arXiv preprint. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)

**Model checkpoints on Hugging Face**

| Checkpoint | Role in the study | Cite |
|---|---|---|
| [`google-bert/bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased) | BERT-base backbone (`bert-base-uncased` in the config) | Devlin et al. (2019) |
| [`FacebookAI/roberta-large`](https://huggingface.co/FacebookAI/roberta-large) | RoBERTa-large backbone (`roberta-large` in the config) | Liu et al. (2019) |
| [`FacebookAI/roberta-large-mnli`](https://huggingface.co/FacebookAI/roberta-large-mnli) | published checkpoint, RoBERTa-large x MNLI | Liu et al. (2019) |
| [`microsoft/deberta-large`](https://huggingface.co/microsoft/deberta-large) | DeBERTa-large backbone | He, Liu, Gao and Chen (2021) |
| [`microsoft/deberta-large-mnli`](https://huggingface.co/microsoft/deberta-large-mnli) | published checkpoint, DeBERTa-large x MNLI | He, Liu, Gao and Chen (2021) |
| [`microsoft/deberta-xlarge`](https://huggingface.co/microsoft/deberta-xlarge) | DeBERTa-xlarge backbone | He, Liu, Gao and Chen (2021) |
| [`answerdotai/ModernBERT-large`](https://huggingface.co/answerdotai/ModernBERT-large) | ModernBERT-large backbone | Warner et al. (2025) |
| [`Qwen/Qwen3-8B-Base`](https://huggingface.co/Qwen/Qwen3-8B-Base) | Qwen3-8B-Base backbone | Yang et al. (2025) |
| [`mistralai/Mistral-7B-v0.3`](https://huggingface.co/mistralai/Mistral-7B-v0.3) | Mistral-7B-v0.3 backbone | Jiang et al. (2023) |
| [`humarin/chatgpt_paraphraser_on_T5_base`](https://huggingface.co/humarin/chatgpt_paraphraser_on_T5_base) | paraphrase generator | Vorobev and Kuznetsov (2023a) |
| [`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) | paraphrase verifier | Laurer et al. (2024) |

**Paraphrase generation and verification**

- Laurer, van Atteveldt, Casas and Welbers (2024). *Less Annotating, More Classifying: Addressing the Data Scarcity Issue of Supervised Machine Learning with Deep Transfer Learning and BERT-NLI.* Political Analysis 32(1), 84-100. [doi.org/10.1017/pan.2023.20](https://doi.org/10.1017/pan.2023.20)
- Vorobev and Kuznetsov (2023a). *A paraphrasing model based on ChatGPT paraphrases.* Model card. [huggingface.co/humarin/chatgpt_paraphraser_on_T5_base](https://huggingface.co/humarin/chatgpt_paraphraser_on_T5_base)
- Vorobev and Kuznetsov (2023b). *ChatGPT paraphrases dataset.* Dataset card, with paraphrases written by gpt-3.5-turbo, the generator's training data. [huggingface.co/datasets/humarin/chatgpt-paraphrases](https://huggingface.co/datasets/humarin/chatgpt-paraphrases)

**Large language models and NLI**

- Brown et al. (2020). *Language Models are Few-Shot Learners.* NeurIPS 2020, 1877-1901. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2020/hash/1457c0d6bfcb4967418bfb8ac142f64a-Abstract.html) (GPT-3)
- Madaan, Esiobu, Stenetorp, Plank and Hupkes (2025). *Lost in Inference: Rediscovering the Role of Natural Language Inference for Large Language Models.* NAACL 2025, 9229-9242. [aclanthology.org/2025.naacl-long.466](https://aclanthology.org/2025.naacl-long.466/)
- Yousefiramandi and Cooney (2026). *Fine-Tuning Causal LLMs for Text Classification: Embedding-Based vs. Instruction-Based Approaches.* arXiv preprint. [arXiv:2512.12677](https://arxiv.org/abs/2512.12677)

**Training and tuning**

- Akiba, Sano, Yanase, Ohta and Koyama (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework.* KDD 2019, 2623-2631. [arXiv:1907.10902](https://arxiv.org/abs/1907.10902)
- Bergstra, Bardenet, Bengio and Kégl (2011). *Algorithms for Hyper-Parameter Optimization.* NIPS 2011. [proceedings.nips.cc](https://proceedings.nips.cc/paper_files/paper/2011/file/86e8f7ab32cfd12577bc2619bc635690-Paper.pdf) (the TPE sampler)
- Golovin, Solnik, Moitra, Kochanski, Karro and Sculley (2017). *Google Vizier: A Service for Black-Box Optimization.* KDD 2017, 1487-1495. [research.google/pubs/pub46180](https://research.google/pubs/pub46180/) (the median stopping rule)
- Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang and Chen (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Loshchilov and Hutter (2019). *Decoupled Weight Decay Regularization.* ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101) (AdamW)
- Paszke et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS 2019. [arXiv:1912.01703](https://arxiv.org/abs/1912.01703)
- Shazeer and Stern (2018). *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost.* ICML 2018, PMLR 80, 4596-4604. [proceedings.mlr.press/v80/shazeer18a](https://proceedings.mlr.press/v80/shazeer18a.html)
- Wolf et al. (2020). *Transformers: State-of-the-Art Natural Language Processing.* EMNLP 2020, System Demonstrations, 38-45. [aclanthology.org/2020.emnlp-demos.6](https://aclanthology.org/2020.emnlp-demos.6/)

**Statistical testing**

- Dixon and Mood (1946). *The Statistical Sign Test.* Journal of the American Statistical Association 41, 557-566. [doi.org/10.2307/2280577](https://doi.org/10.2307/2280577)
- Dror, Baumer, Shlomov and Reichart (2018). *The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing.* ACL 2018, 1383-1392. [aclanthology.org/P18-1128](https://aclanthology.org/P18-1128/)
- Efron (1979). *Bootstrap Methods: Another Look at the Jackknife.* The Annals of Statistics 7(1), 1-26. [doi.org/10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552)
- Koehn (2004). *Statistical Significance Tests for Machine Translation Evaluation.* EMNLP 2004, 388-395. [aclanthology.org/W04-3250](https://aclanthology.org/W04-3250/) (paired bootstrap resampling)
- Mantel and Haenszel (1959). *Statistical Aspects of the Analysis of Data from Retrospective Studies of Disease.* Journal of the National Cancer Institute 22(4), 719-748. [doi.org/10.1093/jnci/22.4.719](https://doi.org/10.1093/jnci/22.4.719) (the ratio within a hypothesis)
- McNemar (1947). *Note on the sampling error of the difference between correlated proportions or percentages.* Psychometrika 12(2), 153-157. [doi.org/10.1007/BF02295996](https://doi.org/10.1007/BF02295996)