# Line-level localization of AI-generated and third-party fragments in source code

Code and result tables for the article *"Line-level localization of AI-generated and
third-party fragments in source code"*.

**Authors:** Ruslan H. Nemov (ORCID [0009-0006-3219-450X](https://orcid.org/0009-0006-3219-450X)),
Serhii V. Holub (ORCID [0000-0002-5523-6120](https://orcid.org/0000-0002-5523-6120)) —
Department of Software of Automated Systems, Cherkasy State Technological University,
Cherkasy, Ukraine.

The method builds a character-level authorship profile by aggregating, over overlapping
windows of an informative-feature array (IFA), the decisions of a collective of lightweight
models with log-odds weights, and delineates foreign fragments by hysteresis segmentation.
For the line-level benchmark it uses a line-centred IFA formation with a block feature
structure, document-contrast blocks, token-level features in the adaptive dictionary and a
gradient-boosted member of the collective.

## Main result

HybridCodeAuthorship benchmark (Python, per-line human/AI labels), **file-grouped split**
(no test record shares its source GitHub file with a training record), line-level F1 on the
test set, mean ± σ over three seeds:

| Scorer | F1 (all lines) | F1 (non-trivial) |
|---|---|---|
| This method (token features + document contrast + boosted member) | **0.656 ± 0.002** | **0.661 ± 0.002** |
| Line-centred IFA collective (block features) | 0.619 ± 0.002 | 0.627 ± 0.002 |
| CodeBERT baseline (frozen encoder, line with context window + logistic regression) | 0.603 ± 0.001 | 0.622 |
| Published line-level state of the art (AIGCode Detector) | 0.56 | 0.53 |

Inference cost of the IFA pipeline: about 2.3 ms per line on a four-core CPU (CodeBERT
embedding: about 60 ms per line). No GPU is used.

## Layout

```
src/
  core/                    method: features (character n-grams, cross-links K(k,d), tokens),
                           adaptive dictionary (tis.py), IFA matrix (ida.py), model collective
                           (models/), segmentation and profile (segmentation.py), canonicalization
                           layers (canonical.py)
  hcab_benchmark.py        benchmark loading, line metrics, operating-point selection
  hcab_ablation.py         run-window method and its ablations (record-level split)
  hcab_by_generator.py     comparison with the published detector by generator
  hcab_line_cache.py       line-centred block features (--group-by-file for the file-grouped split,
                           --extractors baseline,crosslink,tokens for token features)
  hcab_line_models.py      model collective on block features (variants incl. document contrast "rel")
  hcab_gbdt.py             gradient-boosted scorer; --ensemble = collective with a boosted member
  hcab_neural_baseline.py  CodeBERT baseline on the same split
  hcab_ifa_cost.py         inference-cost measurement
  localization_*.py        in-house corpus experiments (corpus not included, see below)
results/                   all result tables (CSV) reported in the article
figures/make_figures.py    figures of the article
```

## Reproduction

1. Python 3.10, `pip install -r requirements.txt`.
2. Download the benchmark (Apache 2.0) into `data/`:
   `git clone https://github.com/CapitalOne-Research/c1-hybrid-code-authorship data/c1-hybrid-code-authorship`
3. From `src/`:

```bash
# file-grouped split, block features with token features (≈ 20 min on a CPU)
python hcab_line_cache.py --data ../data/c1-hybrid-code-authorship/data \
    --out ../cache/hcab_lines_grouped_tok.npz --group-by-file --train-cap 0 \
    --extractors baseline,crosslink,tokens

# final configuration: document contrast + boosted scorer, three seeds
python hcab_gbdt.py --cache ../cache/hcab_lines_grouped_tok.npz \
    --variants ctx+line+nb+rel --seeds 42,43,44 --out ../results/gbdt_tok_rel.csv

# collective with a boosted member (six members, log-odds weights)
python hcab_gbdt.py --cache ../cache/hcab_lines_grouped_tok.npz \
    --variants ctx+line+nb+rel --seeds 42,43,44 --ensemble --out ../results/ensemble_tok_rel.csv

# line-centred collective without refinements (character + cross-link dictionary)
python hcab_line_cache.py --data ../data/c1-hybrid-code-authorship/data \
    --out ../cache/hcab_lines_grouped.npz --group-by-file --train-cap 0
python hcab_line_models.py --cache ../cache/hcab_lines_grouped.npz --variants ctx,ctx+line+nb --seed 42

# CodeBERT baseline (≈ 4.5 h of embedding on a CPU; cached afterwards)
python hcab_neural_baseline.py --variants ctx --cache ../cache/hcab_codebert_grouped.npz
```

Seeds 42, 43 and 44 are used throughout; the split itself is fixed by seed 42.

## Data availability

The HybridCodeAuthorship benchmark is publicly available from its authors (link above). The
in-house Java corpus of twelve authors used for the character-level localization experiments
is not redistributed because of the authors' licences; it is available from the corresponding
author on reasonable request. The result tables of these experiments are in `results/`
(`localization_batch.csv`, `ablation_*.csv`).

## Citation

If you use this code, please cite the article (citation will be added on publication).

Contact (corresponding author): Ruslan H. Nemov, r.nemov@chdtu.edu.ua.
Serhii V. Holub: s.holub@chdtu.edu.ua.
