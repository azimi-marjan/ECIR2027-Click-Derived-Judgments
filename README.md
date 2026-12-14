# An Experimental Sensitivity Analysis for Click-Derived Judgments

**Marjan Azimi, Alistair Moffat, and Justin Zobel**  
Accepted at ECIR 2027.

This repository accompanies our study of how choices in constructing
relevance judgements from clicks affect the evaluation of academic
expert-finding systems.

Using the University of Melbourne’s Find an Expert (FaE) dataset, we
compare four click-derived judgement schemes across 20 configurations
and five retrieval systems. The study examines how the judgement scheme,
the timing of search result captures, the treatment of clicks with no
captured rank, and the definition of a session affect system rankings
and per-query scores.

## Reproducing the analysis

1. Construct relevance judgements (qrels) from the FaE interaction logs
   and captured search results.
2. Evaluate the five retrieval runs using each of the 20 configurations,
   saving both aggregate and per-query scores.
3. Use the saved scores to compare system rankings across configurations
   and assess the stability of per-query NDCG@10 scores.

## Data access

The FaE dataset is available for research by email request to Alistair
Moffat or Justin Zobel. A signed licence agreement is required before
the data can be shared.

Access to the derived qrels and additional search result captures is
subject to the FaE licence and privacy requirements.

## Citation

If you use this code or build on this work, please cite:

> Marjan Azimi, Alistair Moffat, and Justin Zobel. 2027.
> An Experimental Sensitivity Analysis for Click-Derived Judgments.
> European Conference on Information Retrieval (ECIR 2027).
