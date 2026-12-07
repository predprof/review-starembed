# review-starembed

Notes on reproducing **StarEmbed: Benchmarking Time Series Foundation Models on Astronomical Observations of Variable Stars**.

| | |
| --- | --- |
| Paper | [arXiv:2510.06200](https://arxiv.org/abs/2510.06200) |
| Venue | [ICML 2026 Workshop on AI for Physics](https://ai4physics-workshop.github.io/) |
| Code | [skai-institute/StarEmbed](https://github.com/skai-institute/StarEmbed/tree/41f6220d9e37203543745cd6c110f1f9ad5635cc) @ `41f6220` |

Notebooks: [starembed_clustering_validation.ipynb](starembed_clustering_validation.ipynb), [classification/classification-pipeline-chronos.ipynb](classification/classification-pipeline-chronos.ipynb), [classification/classification-pipeline-astronomer-2.ipynb](classification/classification-pipeline-astronomer-2.ipynb).

## 2 November 2026

**Proposal.** Check whether the released pipeline reproduces the clustering result for frozen Chronos-tiny embeddings on ZTF variable stars: Table 2, row Chronos, ARI (K-Means) `0.1596 (0.0029)`. The follow-up is to rerun the experiment across random seeds and see how K-Means initialization changes the score.

**Smoke test.** A 70-object subset of ZTF (10 stars per class) was embedded with Chronos-T5-tiny and Chronos-Bolt-tiny, then clustered with the paper's K-Means and Ward setup. Recorded metrics are ARI, NMI, and macro-F1, together with a t-SNE plot and a dendrogram.

Notebook: [starembed_validation.ipynb](starembed_validation.ipynb)

## Report

StarEmbed is a public benchmark for embeddings of real stellar light curves. Time-series foundation models are usually pretrained on commerce, energy, and traffic series: regularly sampled, single-variate, and without a measurement error on each point. A ground-based light curve is different. ZTF observes the same star for years, but only at night, so the time gaps are irregular and often long. Every flux has its own uncertainty, and the star is measured through more than one filter. The paper asks whether a model trained far from astronomy still builds a useful representation of these curves, and whether a model trained on light curves does better.

The dataset is about 40,000 periodic variable stars. Light curves come from 6.5 years of ZTF DR23 and are cross-matched to the expert-labeled Catalina catalog, so the labels are human classes rather than the output of another classifier. Seven classes remain after types with fewer than 350 examples are removed: EW, EA, RRab, RRc, RRd, RS CVn, and LPV. The \(i\) band is dropped because most stars have almost no \(i\) observations. Each class is split into train, validation, and test in a 7:1:2 ratio. A curve is embedded separately in \(g\) and \(r\) (context 200) and the two vectors are concatenated.

The compared representations stay frozen in the main tables. The general models are Chronos and Chronos-Bolt, Moirai and Moirai-2, and Time-MoE. The astronomy-specific transformers are Astromer-1 and Astromer-2, both pretrained on MACHO. The domain baseline is a 138-dimensional hand-crafted vector, 69 features per band from FATS and `light_curve`, including the Lomb–Scargle period. A uniform random vector of size 256 is the floor. The same embeddings are scored on three tasks. Unsupervised clustering runs K-Means and Ward with seven clusters and reports NMI, ARI, and macro-F1 after Hungarian matching. Supervised classification fits k-NN, logistic regression, a random forest, and an MLP on the training embeddings and scores them on the test split. Out-of-distribution detection mixes the test set with the rare classes held out of the seven-class split and ranks them with a multi-class isolation forest. A separate experiment later fine-tunes Chronos itself; that is a different setup from the classifier changes in the tables below.

The paper finds that Chronos, pretrained only on regularly sampled non-astronomical series, is the strongest foundation model on clustering. Chronos-Bolt leads out-of-distribution detection. On classification, hand-crafted features with a random forest remain best, and no foundation model strictly beats that baseline. Astromer stays near chance on clustering despite in-domain pretraining.

> **Chronos, K-Means ARI: 0.1596 (0.0029).**
>
> **Hand-crafted features, random forest: accuracy 0.920, macro-F1 0.804.**

This report reruns the frozen clustering and classification setup for three of those encoders: Chronos-T5-tiny, the Chronos model behind that ARI, Chronos-Bolt-tiny, and ASTROMER 2. Moirai, Time-MoE, the hand-crafted baseline, and out-of-distribution detection are left as published.

### Unsupervised clustering

The paper clusters the pooled train + validation + test embeddings (`mode=all`) after a `StandardScaler` fit on train. The number of clusters is the number of classes. The authors' released summary repeats K-Means on three seeds, `42`, `100`, and `200`. Parentheses there are a sample standard deviation.

| Model | NMI (K-Means) | ARI (K-Means) | F1 (K-Means) | NMI (Ward) | ARI (Ward) | F1 (Ward) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chronos-T5 | 0.2432 (0.0000) | 0.1590 (0.0001) | 0.3410 (0.0000) | 0.1890 | 0.1217 | 0.3671 |
| Chronos-Bolt | 0.2134 (0.0004) | 0.1245 (0.0010) | 0.3136 (0.0011) | 0.2273 | 0.1553 | 0.3662 |
| ASTROMER 2 | 0.0076 (0.0003) | 0.0143 (0.0002) | 0.1571 (0.0030) | 0.0091 | 0.0310 | 0.1600 |

Our code uses ten seeds: `42`, `100`, `200`, `12344556`, `564`, `876`, `23457654`, `999`, `1000`, and `333`. The table is the mean and the sample standard deviation `np.std(..., ddof=1)` on the pooled split. Ward ignores the seed, so its standard deviation is zero.

| Model | NMI (K-Means) | ARI (K-Means) | F1 (K-Means) | NMI (Ward) | ARI (Ward) | F1 (Ward) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chronos-T5 | 0.2212 (0.0224) | 0.1536 (0.0139) | 0.3204 (0.0161) | 0.2171 (0.0000) | 0.1941 (0.0000) | 0.3000 (0.0000) |
| Chronos-Bolt | 0.2136 (0.0004) | 0.1249 (0.0008) | 0.3142 (0.0010) | 0.2132 (0.0000) | 0.1309 (0.0000) | 0.3158 (0.0000) |
| ASTROMER 2 | 0.0078 (0.0009) | 0.0173 (0.0079) | 0.1574 (0.0024) | 0.0094 (0.0000) | 0.0318 (0.0000) | 0.1609 (0.0000) |

Chronos-Bolt stays on the authors' K-Means ARI, 0.1249 against 0.1245. Chronos-T5 moves down to 0.1536 (0.0139) from the authors' 0.1590, because the extra seeds are less stable than the first three. ASTROMER 2 stays near chance. Ward does not reproduce the released summary, especially for the two Chronos models.

The earlier slide used only seeds `42`, `100`, and `200`, and the parentheses there are the half-width of a 95% Student-t interval. On that subset Chronos-T5 K-Means ARI is 0.1592. That slide is not the ten-seed run above.

### Supervised classification

Classifiers are fit on the frozen embeddings and evaluated on the test split. **Paper** is the number from StarEmbed. **Base** is our rerun of that setup. **Fine-tune** does not update the encoder. For ASTROMER 2 it drops `class_weight` on logistic regression, keeps the same random forest, and replaces the MLP with a deeper network trained on unscaled embeddings. k-NN is unchanged, which is why its Base and Fine-tune cells match.

Accuracy:

| Classifier | Chronos-T5 paper | base | fine-tune | Chronos-Bolt paper | base | fine-tune | ASTROMER 2 paper | base | fine-tune |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| k-NN | 0.8570 | 0.8559 | 0.8559 | 0.8070 | 0.8075 | 0.8075 | 0.8230 | 0.8236 | 0.8236 |
| Logistic | 0.7500 | 0.7481 | 0.8678 | 0.7090 | 0.7083 | 0.8430 | 0.6480 | 0.6486 | 0.8336 |
| Random forest | 0.8630 | 0.8610 | 0.8626 | 0.8260 | 0.8252 | 0.8253 | 0.8460 | 0.8464 | 0.8464 |
| MLP | 0.7750 | 0.7704 | 0.8781 | 0.7210 | 0.7248 | 0.8520 | 0.6270 | 0.6349 | 0.8230 |

Macro-F1:

| Classifier | Chronos-T5 paper | base | fine-tune | Chronos-Bolt paper | base | fine-tune | ASTROMER 2 paper | base | fine-tune |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| k-NN | 0.6720 | 0.6670 | 0.6670 | 0.5700 | 0.5685 | 0.5685 | 0.5370 | 0.5458 | 0.5458 |
| Logistic | 0.6170 | 0.6159 | 0.6895 | 0.5800 | 0.5780 | 0.6314 | 0.5210 | 0.5210 | 0.5735 |
| Random forest | 0.6400 | 0.6364 | 0.6438 | 0.5820 | 0.5811 | 0.5795 | 0.5800 | 0.5823 | 0.5823 |
| MLP | 0.6450 | 0.6220 | 0.7102 | 0.5890 | 0.5884 | 0.6570 | 0.4700 | 0.4663 | 0.5057 |

Base accuracy sits within about 0.01 of the paper for every classifier. The large jumps are in the modified logistic regression and MLP. Chronos-T5 remains the strongest frozen representation under the paper's own classifiers. ASTROMER 2 leads the random forest and is weakest on the MLP.

## Agent audit

The clustering notebook was drafted by an agent and then corrected against `clustering.py` and the released logs.

What it got wrong:

- Outlier indices 23082, 473, and 7880 were skipped whenever the embedding split was shorter than the raw ZTF split. On the filtered sets those indices are in range, and the paper drops them.
- Macro-F1 aligned clusters by label value. The paper aligns confusion-matrix indices.
- Ward was skipped on the pooled set once it passed 30,000 objects. The paper runs it.
- Only seed 42 was used. The released summary uses 42, 100, and 200.
- The first summary wrote a 95% confidence-interval half-width in parentheses. The paper's parentheses are a sample standard deviation. The slide still shows the interval.
- The Chronos row of Table 2 was easy to read as Chronos-Bolt. The matching model is Chronos-T5.
- K-Means on our embeddings matches the authors' three-seed means. Ward does not: ASTROMER 2 ARI is 0.0318 against 0.0310, and the Chronos Ward ARI values are farther from the released summary.

What was fixed by hand:

- The protocol was reset to the paper: those outlier indices, matrix-index F1, both clustering methods, and a scaler fit only on train.
- The displayed table was restricted to the pooled split.
- Imports were collected into the first code cell, and `PAPER_OUTLIERS`, `drop_bad_rows`, the seed list, and the CSV writer were shared instead of copied into each model cell.
- K-Means was rerun for ten seeds and summarized as mean and `np.std(..., ddof=1)`.

What could not be verified:

- Why Table 2 prints Chronos ARI `0.1596 (0.0029)` while the checked-in three-seed summary is `0.1590 (0.0001)`.
- The Ward gap. Linkage follows the same SciPy call, but the numeric result still differs.
- The classification notebooks were executed on Kaggle. They were not rerun in this environment, so the screenshot is the source for those cells.
- The fine-tune column does not record a training curve or a fixed epoch budget for the MLP, so those gains are not checked beyond the printed test scores.

## Conclusion

The frozen-embedding classification pipeline reproduces the paper: base accuracy and macro-F1 stay close to the published cells for all three encoders. K-Means on the first three seeds matches the authors' means, and Chronos-T5 there sits near the published Chronos ARI. The code reports ten seeds, and that wider set pulls Chronos-T5 K-Means ARI to 0.1536 (0.0139). ASTROMER 2 stays near chance. Ward was not reproduced. The gains labeled fine-tune come from changing the classifier, not from training the time-series model.
