# Evidence modes: per-library, pooled and combined

[Back to the README](../README.md#choose-the-evidence-mode)

Phasis can analyse your libraries one at a time, pooled into one library, or
both ways in one run. The combined mode uses what the per-library analysis
finds to decide which loci seen only in the pooled data are worth keeping.

| Mode | Option | What you get |
| --- | --- | --- |
| Individual (default) | none, or `--evidence_mode individual` | Calls for each library, cross-library heatmaps and locus plots. |
| Pooled | `--evidence_mode pooled` (or `--pool_libraries`) | Calls from all libraries merged into one virtual library, `ALL_LIBS`. No cross-library heatmaps. |
| Combined | `--evidence_mode combined` | Every per-library call, plus the pooled-only loci that pass three tests learned from the per-library calls. |

## Why not just pool?

Pooling adds up the reads of all libraries, so a locus too weak to call in
any single library can reach the calling thresholds. But pooling also adds
noise. Where many unrelated small RNAs pile up, some reads fall into a
21- or 24-nt register by chance, and the pooled cluster can look phased.

A locus that is also called in individual libraries is unlikely to be such an
artefact. A locus seen only in the pooled data needs a closer look. The
combined mode does that check for you.

## How the combined mode decides

```bash
phasis -mindepth 1 -phase 24 -libformat T \
  -reference genome.fa.gz -cores 12 -maxhits 25 \
  -libs lib1.tag.gz lib2.tag.gz lib3.tag.gz lib4.tag.gz \
  --evidence_mode combined
```

1. **Per-library pass.** Phasis runs the individual analysis and writes it to
   `{phase}_results_individual/`.
2. **Pooled pass.** It runs the pooled analysis in the same run directory,
   reusing the reference index and the processed libraries, and writes it to
   `{phase}_results_pooled/`.
3. **Sort the pooled loci.** A pooled locus that overlaps a per-library call
   is an **anchor**: it confirms a locus already found. A pooled locus that
   overlaps none is **pooled-only**.
4. **Learn the yardstick from the per-library calls.** **Reference loci** are
   anchors whose overlapping per-library calls come from at least three
   different libraries. These are the best-supported loci in the data.
   Their scores in the pooled analysis set the bar for pooled-only loci.
5. **Test each pooled-only locus.** It is kept only if it passes all three tests:

   | Test | Default cut-off (`auto`) | Why |
   | --- | --- | --- |
   | Strict Howell score (`Peak_Howell_score_strict`) | 5th percentile of the reference loci's pooled strict scores, never below `-min_Howell_score` (12.5) | Kept loci score at least as high as 95% of the well-supported loci. |
   | Exact Howell score (`Howell_exact_support_score`) | 5th percentile of the reference loci's pooled exact scores | Counts only reads exactly in register. Reads 1 nt off the register inflate chance phasing in dense pooled clusters. |
   | Length | 95th percentile of the lengths of the per-library calls | Pooled clusters of unrelated small RNAs grow long, and long clusters offer many windows for chance phasing. |

6. **Report.** Every per-library call is kept as in the individual mode.
   Pooled-only loci that pass are added to the calls. Those that fail are
   reported as *PHAS*-like, with the tests they failed.

The automatic cut-offs need at least 20 reference loci (or 20 per-library
calls for the length test). With fewer, the strict cut-off falls back to
`-min_Howell_score` and the exact and length tests are not applied, so read
the pooled-only loci with more care.

## Where the results are

| Location | Contents |
| --- | --- |
| `{phase}_results/` | Combined calls, GFF and phasiRNA tables, the evidence files below, and `{phase}_PHAS_like/`. |
| `{phase}_results/{phase}_evidence_summary.txt` | The cut-offs, how each was set, and counts of each kind of locus. Start here. |
| `{phase}_results/{phase}_pooled_evidence.tsv` | One row per pooled locus, with its scores, length, test results and the per-library calls it overlaps. |
| `{phase}_results/{phase}_combined_loci.tsv` | One row per combined locus: `shared` (found both ways), `run_a_only` (per-library only) or `run_b_only` (a kept pooled-only locus). |
| `{phase}_results/{phase}_PHAS_like/` | Per-library *PHAS*-like loci, followed by the pooled-only loci that failed a test. |
| `{phase}_results_individual/` | The complete per-library analysis, with its heatmaps and locus plots. |
| `{phase}_results_pooled/` | The complete pooled analysis, with locus plots for every pooled locus. |

## Reading the evidence to decide

**1. Check the yardstick** in `{phase}_evidence_summary.txt`. On the README
maize example, the 21-nt run gives:

```text
individual_loci             349
pooled_loci                 315
anchors                     309
pooled_only_loci            6
reference_loci              180
strict_cutoff               29.581
exact_cutoff                19.2331
max_length                  7917
pooled_only_kept            1
pooled_only_phas_like       5
reference_at_or_above_cutoff  171 of 180
```

With 180 reference loci the cut-offs are well estimated. The 24-nt run of
the same example has only 6 reference loci. Its strict cut-off is therefore
the 12.5 floor and there is no exact cut-off, and 3 of its 9 pooled-only
loci are kept on weaker grounds.

**2. List the pooled-only loci** in `{phase}_pooled_evidence.tsv`:

| Column | Meaning |
| --- | --- |
| `identifier` | Pooled locus, `chromosome:start..end`. |
| `length` | Locus length in nt. |
| `category` | `anchor` or `pooled_only`. |
| `libraries` | Number of libraries whose calls overlap the locus (0 for pooled-only loci). |
| `reference` | `yes` for reference loci. |
| `Peak_Howell_score_strict`, `Howell_exact_support_score` | Scores in the pooled analysis. |
| `tier` | `supports_individual` (anchor), `kept` or `PHAS-like`. |
| `failed_tests` | For *PHAS*-like pooled-only loci: `strict`, `exact` and/or `length`. |
| `overlapping_individual_loci` | Per-library calls that the locus overlaps. |

For example, to list the pooled-only loci with their scores and test results:

```bash
awk -F'\t' 'NR == 1 || $6 == "pooled_only"' 24_results/24_pooled_evidence.tsv | cut -f1,5,9,10,13,14
```

**3. Look at the plots.** The pooled analysis plots every pooled locus. The
locus `2:8742869..8749258` is plotted as
`{phase}_results_pooled/{phase}_PHAS_locus_plots/ALL_LIBS__2_8742869..8749258.png`.
A pooled-only locus that is real usually shows reads in one register across
much of the locus. An artefact usually shows a dense pile of reads with only
a few windows in register.

**4. Decide and, if needed, rerun.** Kept pooled-only loci are candidates,
not confirmed loci. On a tomato set of 100 libraries, the three tests kept 67
pooled-only 24-*PHAS* loci, of which 31 were judged real in a manual review.
They removed 140 of the 176 loci that the review rejected. Review the kept
loci before you report them.

To change the bar, set the options below and run the same command again.
Both passes run again, but the reference index and processed libraries are
reused.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--evidence_mode` | `individual` | `individual`, `combined` or `pooled`. |
| `--pooled_strict_howell_cutoff` | `auto` | Strict Howell cut-off for pooled-only loci: `auto`, a number, or `off`. (`decoy` is deprecated.) |
| `--pooled_exact_howell_cutoff` | `auto` | Exact Howell cut-off: `auto`, a number, or `off`. |
| `--pooled_max_length` | `auto` | Maximum length in nt: `auto`, a number, or `off`. |
| `--pooled_reference_percentile` | `5` | Percentile of the reference loci's scores used as the cut-offs. The length test uses 100 minus this value. |
| `--pooled_reference_min_libraries` | `3` | Libraries whose calls must overlap a pooled locus for it to be a reference locus (2 in a two-library run). |

## Time and limits

- The combined mode runs both analyses, so it takes about twice as long as
  the individual mode. On the tomato set (100 libraries, 12 cores), 24-*PHAS*
  detection took 9.4 h for the per-library pass and 20 h in all.
- It adds few 21-*PHAS* loci: none on tomato and rice sets of 100 libraries
  each, one on the maize example. Most of what it adds are 24-*PHAS* loci.
- With one library, or with `-steps cfind` or `-steps class`, Phasis runs the
  individual mode instead.
- The cross-library heatmaps are in `{phase}_results_individual/`. The pooled
  analysis has a single virtual library, so it has none.
- Neither the individual nor the pooled mode alone is guaranteed to find every
  locus the other finds.
