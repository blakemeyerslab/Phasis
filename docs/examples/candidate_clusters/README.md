# Maize candidate-cluster example

`W23_2.0_1.21-PHAS.candidate.clusters` holds two complete clusters, copied
unchanged from the candidate file that Phasis wrote for library `W23_2.0_1` in
the [README example](../../../README.md#run-a-real-example):

| Cluster ID | Chromosome | Alignment starts (1-based) | Records |
|---|---|---|---|
| `W23_2.0_1-4_1228_4` | `4` | 2993270-2994498 | 30 |
| `W23_2.0_1-10_8376_10` | `10` | 24037717-24038223 | 25 |

The library is GEO GSM4180401 and the reference is maize B73 RefGen v2. The
run used numeric chromosome IDs: `Chr1`-`Chr10` are `1`-`10`, `Mt` is `11`,
`Cp` is `12` and `UNMAPPED` is `13`.

## Inputs

Reuse the files from the README example, or download them:

```bash
mkdir candidate_example_data
cd candidate_example_data
wget "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSM4180401&format=file&file=GSM4180401%5FTP%5FW23%5F2%5F0%5F1%5Fchopped%2Etxt%2Egz" -O W23_2.0_1.tag.gz
wget https://download.maizegdb.org/B73_RefGen_v2/B73_RefGen_v2.fa.gz
```

Then run the [classification-only command](../../candidate_clusters.md#real-example-and-runnable-command)
with `data` set to this directory. Nothing is mapped again.

## Expected result

One call, `10:24037717..24038223`, in `21_calls.tsv`, with two rows in
`21_all_clusters.tsv` and `21_classification_evidence.tsv`.

The classifier is fitted to the clusters it is given, so a two-cluster run
shows how the interface works; it is not a substitute for classifying the
full candidate set.
