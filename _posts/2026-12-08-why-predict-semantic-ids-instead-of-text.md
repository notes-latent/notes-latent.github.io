---
layout: post
math: true
title: "Why Predict Semantic IDs Instead of Text?"
description: "A theoretical perspective on small generative retrieval models for intent prediction: target entropy, learning objectives, structured codes, and decoding."
---
*A theoretical perspective on small generative retrieval models for intent prediction*

**Status:** Research note · Living document

**Tags:** Semantic ID, generative retrieval, intent prediction, conditional entropy, semantic equivalence, information bottleneck, statistical efficiency, decoding, online serving

Related notes: [Constructing good SIDs](/notes/constructing-good-semantic-ids-for-llm-prediction/) · [SID inference and serving](/notes/sid-inference-and-serving/)

## TL;DR

I have spent a substantial amount of time working on semantic IDs (SIDs), primarily as a representation of user search intent rather than individual items. One observation from building small, online-serving generative retrieval models motivated this note: given the same continuous input embeddings and the same backbone architecture and parameter count, predicting an intent SID directly performed better in my experiments than generating query text and subsequently mapping that text to the same SID space.

My initial intuition was that SIDs have a smaller output vocabulary, cleaner training targets, and a simpler decoding process. A more fundamental explanation is that **the unit of prediction should match the unit of retrieval utility**. A retrieval model that only needs to predict what a user wants does not necessarily benefit from learning every way in which the user might express that intent.

There are three distinct sources of difficulty:

| Dimension | Question | Relevant concepts |
|---|---|---|
| Task | How uncertain is the prediction target itself? | Semantic equivalence, conditional entropy, information bottleneck |
| Learning | How well can a finite model estimate the target distribution? | Cross-entropy, KL divergence, label sparsity, inductive bias, parameter sharing |
| Decoding | How well can inference recover useful candidates? | Probability aggregation, beam search, vocabulary projection, constrained decoding |

Direct SID prediction may improve all three. The reduction in target entropy is a mathematical fact under deterministic many-to-one mapping; the improvements in learning, retrieval quality and serving efficiency are empirical questions.

---

## 1. Observation: a surprising result from intent prediction

My original motivation was practical: build a small generative retrieval model that can be deployed under a realistic online latency and throughput budget.

The input is already a continuous representation of user behavior, such as embeddings of engaged visual items or previous search queries. The output is a prediction of the user's next likely search intent. I compared two approaches:

<div style="max-width:100%;overflow-x:auto" tabindex="0" role="region" aria-label="text versus sid">
<img src="/assets/diagrams/why-semantic-ids/text-versus-sid.svg" alt="The same user behavior embeddings feed two small Transformer backbones: one generates text and maps it to an intent SID, while the other generates the intent SID directly. Both reach the same retrieval space." width="900" height="760" style="display:block;min-width:900px" loading="lazy">
</div>

| Component | Text → SID | Direct SID |
|---|---|---|
| Input | Continuous behavior embeddings | Same |
| Backbone | Small Transformer | Same architecture and parameter count |
| Supervision | Query text | SID assigned to the query |
| Output vocabulary | Natural-language tokenizer vocabulary | Compact, level-specific SID tokens |
| Generation | Variable-length text | Fixed-depth SID sequence |
| Post-processing | Map generated text to SID | SID lookup / validity check |
| Observed result | Weaker intent prediction | Better intent prediction |

What makes this comparison interesting is that I did **not** increase the backbone parameter count to obtain the improvement. The output representation and projection changed, while the input representation and backbone size stayed the same.

This does not mean the two trained backbones had identical weights, or that all other training and decoding conditions were necessarily controlled. It is an empirical observation, not yet a causal attribution to one mechanism.

The question I wanted to answer was: **why can a smaller output space produce a better prediction of the same retrieval target?**

## 2. My initial intuition

I originally had three explanations:

1. **Parameter and compute efficiency.** A smaller vocabulary requires fewer output projection parameters and less projection work per decoding step.
2. **Cleaner supervision.** Different textual expressions of the same intent create different training sequences. Mapping them to one SID removes some unnecessary target variation.
3. **Simpler generation.** Predicting a short, structured identifier may be easier than generating a valid, meaningful query and mapping it back to an intent.

These are not independent mechanisms, but it is useful to separate them. In particular, a small output vocabulary is not by itself an explanation for higher accuracy at fixed backbone size. Nor is generating three tokens automatically easier than generating four text tokens. The important question is what information the tokens represent and which distribution the model must learn.

## 3. The unit of prediction: text versus intent

Let:

- `\textstyle X` denote the input user context, represented by continuous embeddings;
- `\textstyle Y` denote the user's next search query as a complete text sequence;
- `\textstyle Z=f(Y)` denote the SID assigned by a fixed semantic tokenizer;
- `\textstyle P` denote the true data-generating distribution;
- `Q_\theta` denote a learned model distribution.

For now, assume `\textstyle f` is deterministic and defined for all valid queries under consideration. Queries mapped to the same SID form an equivalence class:

```math
\mathcal C_z=\{y:f(y)=z\}.
```

This is an equivalence class induced by the tokenizer, not a guarantee of perfect semantic equivalence in the real world.

The text model estimates `P(Y\mid X)`. The direct SID model estimates `P(Z\mid X)`. These are related by marginalization:

```math
P(Z=z\mid X=x)=\sum_{y\in\mathcal C_z} P(Y=y\mid X=x).
```

The SID distribution is the *pushforward distribution* of the text distribution under `\textstyle f`. In other words, I am not necessarily predicting an entirely different phenomenon; I am predicting the same behavior at a different level of abstraction.

### 3.1 Probability mass fragmentation

Consider an illustrative distribution conditioned on a user who has just engaged with a kitchen-design image.

| Next query | Probability | Intent SID |
|---|---:|---|
| modern kitchen ideas | 15% | A |
| modern kitchen design | 15% | A |
| modern kitchen inspiration | 15% | A |
| contemporary kitchen | 15% | A |
| farmhouse kitchen | 40% | B |

Assume the first four queries are sufficiently equivalent for the retrieval task. The text-level mode is `farmhouse kitchen` (40%), but the intent-level mode is **SID A (60%)**.

```text
Text distribution                           Intent distribution

modern kitchen ideas        15% ──┐
modern kitchen design       15% ──┤
modern kitchen inspiration  15% ──┼──────► A: Modern kitchen    60%
contemporary kitchen        15% ──┘
farmhouse kitchen           40% ─────────► B: Farmhouse kitchen 40%
```

This illustrates why the following two operations are not interchangeable in general:

```math
f\left(\arg\max_y P(y\mid x)\right)
\neq
\arg\max_z\sum_{y:f(y)=z}P(y\mid x).
```

Even a perfectly calibrated text model may yield the wrong intent-level top-1 prediction if it first selects the most probable text and only then maps it to a SID.

This is a **decision-rule mismatch**, not necessarily a modeling error. A perfect text model followed by exact marginalization would recover the same intent distribution as a perfect SID model. In practice, enumerating every textual expression is expensive, and beam search retrieves only a small subset of that probability mass.

For a single observed next intent and a fixed budget of `\textstyle K` distinct intent candidates, the Bayes-optimal hit-rate decision is to retrieve the `\textstyle K` largest intent probabilities. This is not generally equivalent to retrieving the `\textstyle K` most probable text sequences and deduplicating their SIDs.

## 4. Mechanism I: conditional entropy reduction

### 4.1 What entropy means

Entropy measures uncertainty in a probability distribution. For a discrete target `\textstyle Y` given a particular context `\textstyle x`:

```math
H_P(Y\mid X=x)=-\sum_y P(y\mid x)\log_2 P(y\mid x).
```

Conditional entropy `H_P(Y\mid X)` averages this quantity over contexts. It measures the uncertainty remaining in the target after observing the input. It is a property of the data distribution and the chosen representation, not a property of a particular neural network.

Even an ideal model cannot predict an inherently stochastic user's next exact query with certainty.

### 4.2 Derivation: why SID can be an easier target

By the chain rule of entropy:

```math
\begin{aligned}
H(Y,Z\mid X)&=H(Y\mid X)+H(Z\mid Y,X)\\
&=H(Z\mid X)+H(Y\mid Z,X).
\end{aligned}
```

Since `\textstyle Z=f(Y)` is deterministic, `H(Z\mid Y,X)=0`. Therefore:

```math
\boxed{H(Y\mid X)=H(Z\mid X)+H(Y\mid Z,X)}
```

and

```math
\boxed{H(Y\mid X)-H(Z\mid X)=H(Y\mid Z,X)\geq 0.}
```

The last term quantifies the remaining uncertainty about the exact text given both the context and its SID. When clusters capture retrieval-equivalent expressions, much of that term can correspond to wording, syntax, synonyms, or other unnecessary variation.

For the example in Section 3:

- Text entropy: `-4(0.15\log_2 0.15)-0.4\log_2 0.4\approx2.171` bits.
- SID entropy: `-0.6\log_2 0.6-0.4\log_2 0.4\approx0.971` bits.
- Removed entropy: `\textstyle 1.2` bits, exactly `0.6\times\log_2 4` in this example.

```text
Text target:  [ 0.971 bits: intent uncertainty ][ 1.200 bits: within-intent uncertainty ]
SID target:   [ 0.971 bits: intent uncertainty ]
```

The numbers are illustrative, not experimental results.

### 4.3 What this result does and does not establish

This identity establishes that deterministic coarsening cannot increase joint target entropy. The reduction is strict if more than one text realization remains possible within a SID given the context, with positive probability.

Two important distinctions:

- **Many-to-one mapping versus short encoding.** If every distinct text maps to a unique SID, then the two complete targets have the same conditional entropy. Compact codes and hierarchical decomposition may still help optimization or decoding, but they do not remove intrinsic uncertainty.
- **Sequence entropy versus per-token loss.** The identity is about the full text sequence and full SID tuple, not average cross-entropy per token. The latter cannot be compared directly across tokenizers or sequence lengths.

This also distinguishes intent SID retrieval from item-level generative retrieval. An item identifier often needs to preserve the identity of every individual item. By contrast, an intent identifier can intentionally merge multiple equivalent queries. The full target entropy of a one-to-one item ID need not decrease.

## 5. Mechanism II: a more aligned training objective

Entropy reduction is only one part of the explanation. A finite neural network also incurs an estimation or approximation error.

### 5.1 Cross-entropy and KL divergence

For sequence-level negative log-likelihood with a consistent log base,

```math
\begin{aligned}
\mathcal L_{\mathrm{text}}(\theta)
&=\mathbb E_{X,Y\sim P}[-\log Q_\theta(Y\mid X)]\\
&=H_P(Y\mid X)+\mathbb E_X D_{\mathrm{KL}}\left(P_Y(\cdot\mid X)\parallel Q_Y(\cdot\mid X)\right).
\end{aligned}
```

Here `D_{\mathrm{KL}}(P\parallel Q)=\sum_y P(y)\log(P(y)/Q(y))` measures distribution mismatch. The entropy term is the optimal achievable log loss if the model exactly recovers `\textstyle P`. The KL term is the excess expected log loss due to the mismatch between `\textstyle P` and `\textstyle Q`. It can reflect finite capacity, data scarcity, optimization limitations, and other sources of error.

For direct SID prediction:

```math
\mathcal L_{\mathrm{SID}}(\theta)
=H_P(Z\mid X)+\mathbb E_X D_{\mathrm{KL}}(P_Z\parallel Q^{\mathrm{direct}}_Z).
```

The direct SID model has a lower or equal intrinsic entropy term. Whether it also has a smaller KL error on the intent distribution is a separate hypothesis.

### 5.2 The deeper result: the KL chain rule

Let `\textstyle Q_Y` be a text model and define its induced intent distribution as

```math
Q_Z^{\mathrm{text}}(z\mid x)=\sum_{y:f(y)=z}Q_Y(y\mid x).
```

For a fixed context `\textstyle x`, assuming the relevant probability distributions have compatible support, the KL chain rule gives

```math
\boxed{\begin{aligned}
D_{\mathrm{KL}}(P_Y\parallel Q_Y)
&=D_{\mathrm{KL}}(P_Z\parallel Q_Z^{\mathrm{text}})\\
&\quad+\mathbb E_{z\sim P_Z}D_{\mathrm{KL}}(P_{Y\mid z}\parallel Q_{Y\mid z}).
\end{aligned}}
```

The text objective penalizes two distinct errors:

1. Getting the user's intent distribution wrong.
2. Getting the distribution of specific textual expressions wrong, even when the intent is correct.

Combining the entropy and KL chain rules gives an even simpler cross-entropy identity:

```math
\begin{aligned}
\mathcal L_{\mathrm{text}}
&=\underbrace{\mathbb E[-\log Q_Z^{\mathrm{text}}(Z\mid X)]}_{\text{intent-level log loss}}\\
&\quad+\underbrace{\mathbb E[-\log Q_Y(Y\mid Z,X)]}_{\text{within-intent text log loss}}.
\end{aligned}
```

If the system only evaluates intent retrieval, the second term may be largely auxiliary. I hypothesize that with a small backbone, spending training effort on the within-intent distribution can compete with learning the intent transition itself. Direct SID supervision avoids requiring that extra conditional distribution.

This is not a theorem that the separately trained direct model has lower intent KL. Text generation can share useful linguistic structure, and a pretrained model can benefit from its knowledge of words and their meanings. The question is whether that auxiliary structure helps more than it costs for the particular task and model scale.

## 6. Mechanism III: statistical efficiency and supervision aggregation

When behavior data contain many equivalent expressions, the observed probability of an intent is distributed among numerous individual query targets. This produces sparse supervision at the full-sequence level.

Suppose a family of comparable contexts produces 1,000 observations of one intent across ten equally frequent query variants. Each text variant receives about 100 observations; direct SID training receives all 1,000 observations under the same target.

The intuition is not that ten times as many examples magically appear. The number of behavior events is unchanged. Rather, multiple observations now reinforce the same prediction target instead of different full sequences. In a simple multinomial estimation problem with `\textstyle N` independent observations, the variance of an empirical probability `\widehat p` is `\textstyle p(1-p)/N`. Pooling semantically equivalent outcomes changes which probability is estimated and may reduce relative estimation noise for a rare variant family.

In a neural model, text variants can already share subwords and hidden representations. Therefore, the number of variants is not a direct multiplier of actual sample efficiency. Incorrect clustering can also pool conflicting supervision. The useful hypothesis is **better learning curves at equal numbers of behavior events**, particularly for long-tail intents and small models.

Potential multilingual benefits follow the same logic: if different languages express the same intent and the retrieval task is language-invariant, mapping them to the same target can aggregate supervision. However, language and region may be important to the final query or content relevance; they should be preserved as conditioning information or downstream constraints where needed.

## 7. Mechanism IV: compact, structured prediction without collapsing the codebook

A crucial distinction in my SID work is the difference between the semantic representation space and the generative vocabulary.

### 7.1 Local codebooks versus token vocabulary

Consider an illustrative three-level nested quantization tree with branching factors `\textstyle (K_0,K_1,K_2)=(1024,256,256)`. Each parent may have its own independently learned child centroids. If every branch is fully populated, the representation inventory is:

| Quantity | Formula | Worked example |
|---|---|---:|
| Level-0 centroids | `\textstyle K_0` | 1,024 |
| Level-1 local centroids | `\textstyle K_0K_1` | 262,144 |
| Level-2 local centroids | `\textstyle K_0K_1K_2` | 67,108,864 |
| Maximum number of leaf SID tuples | `\textstyle K_0K_1K_2` | 67,108,864 |
| Level-specific token vocabulary | `\textstyle K_0+K_1+K_2` | 1,536 |

These are theoretical counts for a fully nested tree, not a claim about the number of occupied clusters or stored vectors in a production system. Actual codebook storage depends on its implementation and population.

For example, the level-1 centroid table could have shape `\textstyle [K_0,K_1,d_e]`, where `\textstyle d_e` is the embedding dimension used for clustering. The centroid associated with local index 37 under one parent is not the same centroid as local index 37 under another parent.

<div style="max-width:100%;overflow-x:auto" tabindex="0" role="region" aria-label="local codebooks and shared tokens">
<img src="/assets/diagrams/why-semantic-ids/local-codebooks-and-shared-tokens.svg" alt="Parents A and B each keep their own local centroids. Aligned labels let different parent-specific centroids share local tokens without merging their centroid vectors." width="980" height="610" style="display:block;min-width:980px" loading="lazy">
</div>

A decoder can reuse local indices across parents because the prefix identifies the parent. Alignment attempts to make the reuse semantically meaningful, rather than forcing unrelated local clusters to share a token arbitrarily. The alignment changes the correspondence between local centroids and token indices; it does not require merging the independently learned centroid vectors.

An important correction to my own intuition: **alignment is not required to obtain the compact vocabulary size**. Unaligned local-index reuse already has that property. The hypothesized extra benefit of alignment is better cross-parent knowledge sharing and a more consistent prediction function.

A pure within-parent permutation of child labels is a bijection on full SID tuples. It preserves the full target entropy. Its effect is on the parameterization, token-level conditional distributions, and ease of learning with shared weights.

### 7.2 Hierarchical prediction as an inductive bias

The SID probability is factorized as

```math
P(Z\mid X)=P(z_0\mid X)P(z_1\mid X,z_0)P(z_2\mid X,z_0,z_1).
```

For a useful hierarchy, nearby intents share coarse semantic prefixes. A model can learn broad interest prediction and then refine it conditionally. Supervision from multiple leaf intents can reinforce the same coarse decision.

The chain rule also gives

```math
H(Z\mid X)=H(z_0\mid X)+H(z_1\mid X,z_0)+H(z_2\mid X,z_0,z_1).
```

This factorization does not reduce the joint entropy of a fixed intent label space. Its value is an **inductive bias**: it encourages learning a particular structured decomposition, ideally one that matches the data distribution.

## 8. Mechanism V: model capacity, output projection and online serving

Let `\textstyle d_h` be the decoder hidden dimension and `\textstyle V` the vocabulary cardinality. A standard dense output head has shape `\textstyle [V,d_h]` and approximately `\textstyle Vd_h` weight parameters, excluding bias. Its matrix-vector multiplication requires about `\textstyle Vd_h` multiply-accumulates per decoded token and beam hypothesis.

For an illustrative `\textstyle d_h=256`, a text vocabulary of 32,768, and a shared SID vocabulary of 1,536:

| Quantity | Text | SID |
|---|---:|---:|
| Backbone parameters | Held fixed | Held fixed |
| Output projection weights | 8,388,608 | 393,216 |
| Vocabulary ratio | 21.3x | 1x |
| Decode length | Depends on tokenizer and query | Three SID tokens (excluding special tokens) |

The compact head saves about 8.0 million output projection weights in this example. With separate level-specific heads, each step can also score only its own level's vocabulary. Tied input/output embeddings, bias, padding, special tokens and actual head implementation change the complete parameter accounting.

At equal backbone size, the compact vocabulary reduces the output head's footprint and projection work. It does **not** make the existing backbone larger. A separate equal-total-parameter experiment could reallocate the savings to additional backbone capacity, but that would be a different experiment from my original observation.

For a dense projection, approximate decoding head work scales as `\textstyle O(BTd_hV)` for beam width `\textstyle B` and generation length `\textstyle T`. With level-specific SID projections, replace `\textstyle TV` with `\sum_l K_l` over levels. This describes only head work, not end-to-end serving FLOPs or latency. Attention, feed-forward layers, prefill, KV caching, beam management, index lookup and hardware utilization also matter.

The important design principle is to decouple the number of representable intents from the number of output logits required at each decision. A flat classifier over every leaf can be prohibitively large, while a hierarchical classifier or generator can reuse a compact vocabulary across a large address space.

## 9. Mechanism VI: decoding and the mismatch between search spaces

For a text model, the deployed decision often resembles:

```text
Generate top-B text sequences → map each to SID → deduplicate → retrieve
```

Ideally, one would aggregate the original model probability over **all** text sequences mapping to each SID. With a finite beam `\mathcal B(x)`, the practical approximation is

```math
\widehat Q_Z(z\mid x)=\sum_{y\in\mathcal B(x):f(y)=z}Q_Y(y\mid x).
```

Using actual sequence probabilities, this is at most the full induced probability mass for that SID. Different intents can lose different amounts of mass outside the beam, which can change the ranking. Renormalizing the beam scores does not recover the missing probability mass. Multiple text variants may also occupy beam slots that could otherwise cover distinct intents.

The direct SID model spends its decoding budget on intent candidates. A fixed-depth sequence and level-specific token masks can simplify search. An occupied-prefix trie can further constrain generation to valid candidate SIDs, if the SID catalog is available. This avoids empty leaves but can restrict exploration; a valid SID still need not be relevant.

There is also a trade-off: a wrong coarse prefix may prevent greedy decoding from reaching a correct fine-grained SID. If level accuracies conditional on all previous levels being correct are 80%, 75% and 70%, the complete greedy SID accuracy is `0.8\times0.75\times0.7=42\%` in this illustrative example. Beam search, wider early-stage exploration, or a flatter hierarchy may mitigate this.

Text generation can also be constrained with a query trie or a canonical text catalog. Therefore, a strong text baseline should include probability aggregation, deduplication, and comparable serving budgets, not just greedy generation followed by mapping.

## 10. Limitation: lower entropy is not automatically better retrieval

A trivial tokenizer mapping every query to a single SID achieves zero target entropy and perfect SID prediction, yet it is useless for distinguishing intents.

Let `\textstyle R` represent a downstream relevance or engagement variable. Since `\textstyle Z=f(Y)`, the conditional data processing inequality gives

```math
I(Z;R\mid X)\leq I(Y;R\mid X).
```

Mutual information measures how much knowing a variable reduces uncertainty about another. Ideally, a useful intent tokenizer preserves most of the task-relevant information while removing unnecessary textual variation:

```math
I(Z;R\mid X)\approx I(Y;R\mid X),\qquad H(Z\mid X)<H(Y\mid X).
```

An information-bottleneck-inspired research objective for a deterministic tokenizer would be

```math
\max_f \; I(Z;R\mid X)-\beta H(Z\mid X).
```

This is a conceptual objective, not the loss used by nested K-means. It also requires a meaningful definition of `\textstyle R` and care about exposure and selection bias when using logged engagement.

<div style="max-width:100%;overflow-x:auto" tabindex="0" role="region" aria-label="information bottleneck">
<img src="/assets/diagrams/why-semantic-ids/information-bottleneck.svg" alt="A semantic tokenizer maps query text to an intent SID used for downstream retrieval. It can discard irrelevant wording but risks discarding specificity, location, style, or language." width="1210" height="520" style="display:block;min-width:1210px" loading="lazy">
</div>

This helps explain why embedding reconstruction error alone is not sufficient to evaluate a SID tokenizer. A tokenizer can preserve geometric information that is irrelevant to the prediction task, or lose low-variance attributes that matter greatly to users. The desirable granularity depends on the backbone size, available training data, candidate inventory and downstream relevance requirements.

## 11. How this connects to prior research

I see this observation as a connection between several established research threads rather than a claim that semantic aggregation or efficient identifiers are new ideas.

| Work | What it establishes in its own setting | Connection to my question |
|---|---|---|
| [Clustering Query Refinements by User Intent](https://research.google/pubs/clustering-query-refinements-by-user-intent/) (WWW 2010) | Query refinements can be grouped using click and session behavior to improve suggestion organization. | Intent-level query aggregation is a longstanding idea. It does not compare small direct SID and text generators. |
| [A Neural Corpus Indexer for Document Retrieval](https://arxiv.org/abs/2206.02743) (NeurIPS 2022) | Hierarchical semantic document IDs and prefix-aware decoding can improve generative document retrieval. | Related to nested identifiers and parent-dependent token meanings. |
| [TIGER: Recommender Systems with Generative Retrieval](https://arxiv.org/abs/2305.05065) (NeurIPS 2023) | Semantic item codes enable sharing and improve next-item retrieval; a disambiguation token makes item IDs unique. | Supports compact, structured prediction and semantic inductive bias, but does not establish entropy reduction from merging equivalent queries. |
| [Semantic Uncertainty](https://arxiv.org/abs/2302.09664) (ICLR 2023) | Grouping linguistically equivalent answers produces an uncertainty measure that better predicts QA correctness in the studied settings. | Closely related to the distinction between text-level uncertainty and meaning-level uncertainty. Here I apply it to the choice of training target, not post-generation uncertainty estimation. |
| [C2T-ID](https://arxiv.org/abs/2510.19221) (SIGIR-AP 2025) | Textual identifiers can exploit language-model knowledge, while compact hierarchical numerical identifiers constrain search; a hybrid is evaluated. | Shows that the identifier-design trade-off is real and that text is not intrinsically inferior. |
| [Understanding Generative Recommendation with Semantic IDs from a Model-scaling View](https://arxiv.org/abs/2509.25522) (KDD 2026; preprint 2025) | SID-based item recommendation saturates under scaling in its experiments; the authors identify information loss and find stronger scaling with LLM-as-recommender. | An important counterpoint. Continuous input plus task-specific discrete output may behave differently from quantizing both inputs and outputs. |
| [The Information Bottleneck Method](https://arxiv.org/abs/physics/0004057) (1999; arXiv 2000) | Formalizes representation compression while preserving relevant information about another variable. | Motivates the trade-off between prediction difficulty and downstream relevance. |

### A particularly useful result from TIGER

TIGER's [Table 2](https://arxiv.org/html/2305.05065) compares random codes, locality-sensitive hashing (LSH), and RQ-VAE semantic codes of similar cardinality and length. Recall@10 on Sports and Outdoors is 0.0116, 0.0321 and 0.0400 respectively. This is evidence that code structure matters even when compactness is approximately controlled.

TIGER also explicitly appends a token to disambiguate items with the same initial semantic code. Thus, for its unique item IDs, the full label mapping is effectively one-to-one; the same argument about reduced entropy from merging text expressions does not automatically apply.

My specific question is how these ideas interact when the **output is a many-to-one search-intent representation, the input remains continuous, and the model is deliberately small for online serving**. The references above support individual mechanisms and identify trade-offs. They do not collectively prove that direct SID prediction must outperform text in this setting.

## 12. Ideas worth exploring: isolate the mechanisms

The existing observation is a good motivation. I want to understand which mechanism dominates before making broader claims about model design.

### 12.1 A controlled ablation matrix

Hold the continuous input, training events and split, backbone architecture and parameter count, intent mapping, and final candidate budget fixed. Change the training target or encoding:

| Variant | Output | What it helps isolate |
|---|---|---|
| A | Original query text | Baseline with natural-language variation |
| B | One canonical query per intent | Benefit of collapsing multiple text expressions |
| C | Random three-token code per intent | Compact encoding without a semantic hierarchy |
| D | Hierarchical SID with unaligned local indices | Semantic-prefix structure |
| E | Hierarchical SID with aligned local indices | Incremental effect of cross-parent alignment |

Variants B–E should encode the same intent partition. Canonical text should be an unambiguous representative per SID, while random codes should preserve the active intent count and comparable length and vocabulary. Code utilization and prefix frequency may differ between random and semantic assignment, so those should be reported or further controlled. Alignment in D and E should change the local label correspondence without changing cluster membership.

Comparisons A→B, B→C, C→D and D→E are informative, though not perfectly isolated because sequence factorization, initialization, token frequencies and decoding can interact.

In addition, compare the text model under three inference strategies: top-text-to-SID, finite-beam probability aggregation by SID, and, where feasible, exact or high-budget marginalization over a fixed query catalog. This tests how much of the direct SID advantage is a decision-rule or search-budget effect rather than a training effect.

### 12.2 Hypotheses and validation plan

| My hypothesis | Paper evidence / mathematical basis | What remains unknown | How I would validate it |
|---|---|---|---|
| Target simplification improves intent prediction. | Entropy identity; Semantic Uncertainty; query intent clustering. | How much removed variation is genuinely irrelevant? | Raw vs. canonical text; inspect within-cluster semantic and behavioral consistency. |
| Aggregation improves sample efficiency. | Pooling equivalent observations changes the target distribution. | Can text token sharing already recover most of this benefit? | Training-data learning curves, long-tail slices, repeated seeds. |
| Semantic hierarchy helps small models. | TIGER's random-vs-semantic ablation; NCI's hierarchical decoder. | How useful is my own hierarchy for intent transitions? | Random vs. hierarchical codes, per-level accuracy, same target partition. |
| Internal alignment improves parameter sharing. | Motivated by parent-conditioned prediction and shared token semantics. | Does alignment reduce conflicting supervision across parents? | Aligned vs. permuted local indices with unchanged centroids and vocabulary. |
| Direct intent generation uses inference budget more effectively. | Marginalization identity and finite-beam truncation. | How much is due to training versus inference? | Beam-width sweep; text probability aggregation; equal latency / distinct candidate budget. |
| The relative advantage depends on model scale and granularity. | Information bottleneck; model-scaling study; vocabulary cost. | Does a larger or pretrained text model close the gap? | Joint sweep over backbone size, SID depth, leaf granularity and pretraining. |

### 12.3 Evaluation: avoid confusing an easier label with a better system

For a single held-out next query `\textstyle y_i`, define its reference intent as `\textstyle z_i=f(y_i)`. If `\textstyle S_K(x_i)` is the set of at most `\textstyle K` distinct retrieved intents, then

```math
\operatorname{HitRate@K}=\frac{1}{N}\sum_{i=1}^N\mathbf 1[z_i\in S_K(x_i)].
```

This equals single-target Recall@K. Use the same mapping and deduplication policy for text and SID predictions, and report the number of distinct valid candidates returned. Evaluate both intent-level retrieval and the final expanded query/item candidates at the same output budget. Do not compare raw text exact-match accuracy with SID exact-match accuracy or compare average token losses across tokenizations as though they measure the same target.

Useful diagnostics:

- Intent HitRate@K, MRR, calibration and sequence-level intent log loss where computable.
- Coarse-to-fine conditional accuracy, prefix errors, code occupancy, and invalid SID rate.
- Distinct intent coverage per beam and final candidate relevance/diversity/engagement.
- Model parameters, output-head parameters, memory, throughput, p50/p95 latency, and text-to-SID mapping cost.
- Long-tail, multilingual and new-intent slices, with temporal splits and uncertainty estimates.

Estimating `H(Y\mid X)` directly from high-dimensional, near-unique contexts is difficult. An empirical entropy within coarse context cohorts measures a different conditional distribution, not the exact entropy given full `\textstyle X`. Held-out sequence-level cross-entropy is an upper bound on entropy in expectation, not an unbiased entropy estimate. I would treat these as diagnostic proxies and explicitly report their limitations.

## 13. My current takeaway

The most compelling explanation is not simply that SID is a compressed form of text. It is that semantic tokenization can change the **statistical problem being solved**.

<div style="max-width:100%;overflow-x:auto" tabindex="0" role="region" aria-label="mechanism summary">
<img src="/assets/diagrams/why-semantic-ids/mechanism-summary.svg" alt="A task-relevant intent partition aggregates equivalent text outcomes, removes within-intent uncertainty, concentrates supervision, and enables structured shared tokens. These may improve estimation and decoding, which must be evaluated through retrieval quality and serving cost." width="1100" height="930" style="display:block;min-width:1100px" loading="lazy">
</div>

The task uncertainty, model estimation error, and decoding error are separate. A better tokenizer should balance all three against the information required by the downstream task. In particular, a good intent SID should not be judged only by its clustering reconstruction quality, vocabulary size, or predictability.

> Retrieval models should learn what users want, rather than every way in which users might express what they want — as long as the abstraction preserves what matters for retrieval.

---

## Appendix A. Foundational concept map / review cards

| Concept | Definition or key result | Why I care |
|---|---|---|
| Equivalence class | `\mathcal C_z=\{y:f(y)=z\}` | Defines which expressions the tokenizer treats as the same target. |
| Marginalization | `P(z\mid x)=\sum_{y:f(y)=z}P(y\mid x)` | Explains probability aggregation and why text MAP need not be intent MAP. |
| Conditional entropy | `H(Y\mid X)=\mathbb E[-\log P(Y\mid X)]` | Intrinsic uncertainty of the chosen target. |
| Entropy chain rule | `H(Y\mid X)=H(Z\mid X)+H(Y\mid Z,X)` for deterministic `\textstyle Z=f(Y)` | Separates intent uncertainty from within-intent uncertainty. |
| Cross-entropy | `\mathcal L=H(P)+D_{\mathrm{KL}}(P\parallel Q)` | Separates irreducible uncertainty from model mismatch. |
| KL chain rule | Text mismatch = intent mismatch + conditional text mismatch | Explains why text training can optimize an extra objective. |
| Mutual information | `I(Z;R\mid X)=H(R\mid X)-H(R\mid X,Z)` | Measures retained task-relevant information. |
| Statistical efficiency | Learning useful distributions from finite behavior events | Motivates label pooling and learning-curve experiments. |
| Inductive bias | Structured assumptions that guide learning | Explains benefits and risks of hierarchy and aligned token sharing. |
| Decoding/search error | Failure of finite search to find high-probability useful outputs | Distinguishes model quality from beam-search limitations. |

**Questions for future review**

- If I replace every intent with a unique random code, which entropy terms stay unchanged? Which potential benefits disappear?
- Can a perfect text generator choose the wrong intent when decoded greedily? How could I recover the correct intent distribution?
- Why does a smaller head not automatically make a fixed backbone more expressive?
- Does aligning local indices reduce codebook storage, vocabulary size, or joint entropy? What is the actual proposed benefit?
- What information would a too-coarse intent SID discard? How would I measure its downstream effect?
- How do I distinguish an improvement in learning from an improvement in beam-search utilization?

## Appendix B. References and open questions

**Discussed and incorporated above:** TIGER, NCI, Semantic Uncertainty, C2T-ID, Understanding Generative Recommendation with Semantic IDs from a Model-scaling View, Clustering Query Refinements by User Intent, and The Information Bottleneck Method. Links in Section 11 point to the original papers or publisher pages.

**Open questions to carry into the next note:** optimal SID granularity, scaling with model capacity and training data, aligned local codebook design, and multi-intent retrieval under a fixed candidate budget.
