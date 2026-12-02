from __future__ import annotations

import csv
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from phasis import cli
from phasis import pooled_evidence as pe
from phasis import runtime as rt
from phasis.stages import feature_assembly as fa

from test_result_comparison import _locus, _write_result_directory


def _phased_cluster(start, phase, cycles, *, strand="w", abun=20.0, noise=None):
    rows = []
    for k in range(cycles):
        rows.append((strand, start + k * phase, phase, abun))
    for pos, length, a in (noise or []):
        rows.append((strand, pos, length, a))
    return rows


def _frame(rows):
    return pd.DataFrame(rows, columns=["strand", "pos", "len", "abun"])


class StrictScoreTests(unittest.TestCase):
    def test_strict_score_equals_feature_assembly(self):
        rng = np.random.default_rng(3)
        with mock.patch.object(rt, "phase", 24, create=True):
            for _ in range(30):
                n = int(rng.integers(5, 80))
                rows = [
                    (str(rng.choice(["w", "c"])), int(1000 + rng.integers(0, 900)),
                     int(rng.choice([24, 24, 23, 22])), float(rng.choice([1, 2, 5, 40])))
                    for _ in range(n)
                ]
                df = _frame(rows)
                w, _, c, _ = fa.compute_phasing_score_Howell_strict(df)
                expected = max(x for x in (w, c) if x is not None)
                got = pe.strict_score_arrays(df["strand"], df["pos"], df["len"], df["abun"], 24)
                self.assertEqual(repr(float(expected)), repr(got))

    def test_decoys_are_reproducible_and_remove_phasing(self):
        df = _frame(_phased_cluster(5000, 21, 14))
        observed = pe.strict_score_arrays(df["strand"], df["pos"], df["len"], df["abun"], 21)
        first = pe.decoy_scores_arrays(df["strand"], df["pos"], df["len"], df["abun"], 21, 10, 7)
        again = pe.decoy_scores_arrays(df["strand"], df["pos"], df["len"], df["abun"], 21, 10, 7)
        self.assertEqual(first, again)
        self.assertGreater(observed, max(first))


class CutoffTests(unittest.TestCase):
    def test_qvalues_and_cutoff(self):
        observed = [30.0, 25.0, 22.0, 15.0, 12.0, 10.0]
        # two replicates: decoys reach 15 and 12 often, never 22
        decoys = [16.0, 15.0, 12.0, 11.0, 10.0, 9.0, 13.0, 12.0, 8.0, 7.0, 6.0, 5.0]
        q = pe.qvalues(observed, decoys, 2)
        self.assertEqual(q[0], 0.0)
        self.assertEqual(q[2], 0.0)
        self.assertGreater(q[3], 0.05)
        self.assertEqual(pe.auto_cutoff(observed, q, 0.05), 22.0)
        self.assertTrue(np.all(np.diff(q[np.argsort(observed)]) <= 1e-12))

    def test_no_cutoff_when_nothing_beats_the_decoys(self):
        q = pe.qvalues([5.0, 4.0], [9.0, 8.0, 7.0, 6.0], 2)
        self.assertEqual(pe.auto_cutoff([5.0, 4.0], q, 0.05), float("inf"))

    def test_parse_cutoff(self):
        self.assertEqual(pe.parse_cutoff("auto"), "auto")
        self.assertEqual(pe.parse_cutoff("Decoy"), "decoy")
        self.assertEqual(pe.parse_cutoff("OFF"), "off")
        self.assertEqual(pe.parse_cutoff("17.5"), 17.5)
        for bad in ("-1", "nan", "high"):
            with self.assertRaises(pe.EvidenceError):
                pe.parse_cutoff(bad)


class CliTests(unittest.TestCase):
    def _args(self, argv):
        args = cli.build_parser().parse_args(argv)
        cli._validate_args(args)
        return args

    def test_modes(self):
        libs = ["-libs", "a.tag", "b.tag", "-reference", "g.fa"]
        combined = libs + ["--evidence_mode", "combined"]
        self.assertEqual(self._args(libs).evidence_mode, "individual")
        self.assertFalse(self._args(libs).concat_libs)
        self.assertEqual(self._args(combined).evidence_mode, "combined")
        self.assertFalse(self._args(combined).concat_libs)
        self.assertEqual(self._args(libs + ["--pool_libraries"]).evidence_mode, "pooled")
        self.assertTrue(self._args(libs + ["--pool_libraries"]).concat_libs)
        self.assertEqual(self._args(libs + ["--evidence_mode", "individual"]).evidence_mode, "individual")
        self.assertEqual(self._args(["-libs", "a.tag", "-reference", "g.fa", "--evidence_mode", "combined"]).evidence_mode,
                         "individual")
        self.assertEqual(self._args(combined + ["-steps", "cfind"]).evidence_mode, "individual")
        self.assertEqual(self._args(combined + ["--pooled_strict_howell_cutoff", "17.5"]).pooled_strict_howell_cutoff, 17.5)
        with self.assertRaises(SystemExit):
            self._args(libs + ["--pool_libraries", "--evidence_mode", "individual"])
        with self.assertRaises(SystemExit):
            self._args(libs + ["--pool_libraries", "--evidence_mode", "combined"])
        with self.assertRaises(SystemExit):
            self._args(combined + ["--pooled_strict_howell_cutoff", "x"])
        args = self._args(combined)
        self.assertEqual((args.pooled_reference_percentile, args.pooled_reference_min_libraries), (5.0, 3))
        self.assertEqual((args.pooled_exact_howell_cutoff, args.pooled_max_length), ("auto", "auto"))
        args = self._args(combined + ["--pooled_exact_howell_cutoff", "11.5", "--pooled_max_length", "20000"])
        self.assertEqual((args.pooled_exact_howell_cutoff, args.pooled_max_length), (11.5, 20000))
        args = self._args(combined + ["--pooled_exact_howell_cutoff", "off", "--pooled_max_length", "OFF"])
        self.assertEqual((args.pooled_exact_howell_cutoff, args.pooled_max_length), ("off", "off"))
        for bad in (["--pooled_reference_percentile", "0"], ["--pooled_reference_percentile", "100"],
                    ["--pooled_reference_min_libraries", "1"], ["--pooled_exact_howell_cutoff", "decoy"],
                    ["--pooled_exact_howell_cutoff", "-2"], ["--pooled_max_length", "0"],
                    ["--pooled_max_length", "2.5"], ["--pooled_max_length", "long"]):
            with self.assertRaises(SystemExit):
                self._args(combined + bad)

    def test_pass_arguments_drop_the_combined_options(self):
        argv = ["-libs", "a", "b", "--outdir=x", "--evidence_mode", "combined", "-phase", "24",
                "--pooled_strict_howell_cutoff", "auto", "--pooled_fdr", "0.1", "--pool_libraries", "-cores", "4",
                "--pooled_reference_percentile", "10", "--pooled_reference_min_libraries=4",
                "--pooled_exact_howell_cutoff", "12", "--pooled_max_length=30000"]
        self.assertEqual(cli._strip_combined_options(argv), ["-libs", "a", "b", "-phase", "24", "-cores", "4"])


class ParseTests(unittest.TestCase):
    def test_parse_exact_cutoff_and_max_length(self):
        self.assertEqual(pe.parse_exact_cutoff("Auto"), "auto")
        self.assertEqual(pe.parse_exact_cutoff("off"), "off")
        self.assertEqual(pe.parse_exact_cutoff("11.88"), 11.88)
        self.assertEqual(pe.parse_max_length("auto"), "auto")
        self.assertEqual(pe.parse_max_length("22192"), 22192)
        self.assertEqual(pe.parse_max_length("2e4"), 20000)
        for bad in ("decoy", "-1", "nan", "x"):
            with self.assertRaises(pe.EvidenceError):
                pe.parse_exact_cutoff(bad)
        for bad in ("0", "-5", "1.5", "inf", "x"):
            with self.assertRaises(pe.EvidenceError):
                pe.parse_max_length(bad)

    def test_call_lengths(self):
        rows = [{"start": "100", "end": "199"}, {"start": "5", "end": "5"}, {"start": "", "end": "9"},
                {"start": "50", "end": "40"}]
        self.assertEqual(pe.call_lengths(rows), [100, 1])


def _set_column(directory, phase, column, values):
    path = os.path.join(directory, f"{phase}_calls.tsv")
    df = pd.read_csv(path, sep="\t")
    df[column] = [values[i] for i in df["identifier"]]
    df.to_csv(path, sep="\t", index=False)


def _set_strict(directory, phase, values):
    _set_column(directory, phase, "Peak_Howell_score_strict", values)


class CombineEvidenceTests(unittest.TestCase):
    def test_combined_bundle_keeps_individual_and_filters_pooled_only(self):
        phase = 21
        with tempfile.TemporaryDirectory() as root:
            ind = os.path.join(root, "21_results_individual")
            pool = os.path.join(root, "21_results_pooled")
            out = os.path.join(root, "21_results")
            _write_result_directory(ind, phase=phase, loci=[
                _locus("1:1000..1500", "1", 1000, 1500, ("libA", "a1")),
                _locus("1:9000..9400", "1", 9000, 9400, ("libB", "b1")),
            ])
            _write_result_directory(pool, phase=phase, loci=[
                _locus("1:1100..1600", "1", 1100, 1600, ("ALL_LIBS", "p1")),      # anchor
                _locus("1:20000..20400", "1", 20000, 20400, ("ALL_LIBS", "p2")),  # pooled-only, phased
                _locus("1:30000..30400", "1", 30000, 30400, ("ALL_LIBS", "p3")),  # pooled-only, weak
            ])
            _set_strict(pool, phase, {"1:1100..1600": 25.0, "1:20000..20400": 18.0, "1:30000..30400": 9.0})

            for cutoff, kept, explore in (("off", 2, 0), (15.0, 1, 1), (30.0, 0, 2)):
                result = pe.combine_evidence(ind, pool, out, run_dir=root, cutoff=cutoff)
                calls = pd.read_csv(os.path.join(out, "21_calls.tsv"), sep="\t")
                self.assertEqual(set(calls.loc[calls.alib != "ALL_LIBS", "identifier"]), {"1:1000..1500", "1:9000..9400"})
                self.assertEqual(result.summary["pooled_only_kept"], kept)
                self.assertEqual(result.summary["pooled_only_phas_like"], explore)
                self.assertEqual(len(calls.loc[calls.alib == "ALL_LIBS"]), kept)
                like = pd.read_csv(os.path.join(out, "21_PHAS_like", "21_PHAS_like_calls.tsv"), sep="\t")
                self.assertEqual(len(like), explore)
                self.assertFalse(os.path.exists(os.path.join(out, "21_exploratory")))
                table = pd.read_csv(os.path.join(out, "21_pooled_evidence.tsv"), sep="\t")
                self.assertEqual(dict(zip(table.identifier, table.category))["1:1100..1600"], "anchor")
            self.assertFalse(os.path.exists(os.path.join(root, ".phasis_evidence_21")))

    def test_phas_like_holds_individual_then_pooled_only_loci(self):
        phase = 21
        with tempfile.TemporaryDirectory() as root:
            ind = os.path.join(root, "21_results_individual")
            pool = os.path.join(root, "21_results_pooled")
            out = os.path.join(root, "21_results")
            _write_result_directory(ind, phase=phase, loci=[_locus("1:1000..1500", "1", 1000, 1500, ("libA", "a1"))])
            # The individual pass's PHAS-like folder: a copy of its PHAS tables under PHAS-like names.
            like_src = os.path.join(root, "like_src")
            _write_result_directory(like_src, phase=phase, loci=[_locus("3:500..900", "3", 500, 900, ("libB", "b9"))])
            os.makedirs(os.path.join(ind, "21_PHAS_like"))
            for suffix in ("calls.tsv", "classification_evidence.tsv", "phasiRNAs.tsv"):
                os.rename(os.path.join(like_src, f"21_{suffix}"), os.path.join(ind, "21_PHAS_like", f"21_PHAS_like_{suffix}"))
            with open(os.path.join(like_src, "21_PHAS.gff")) as fin, \
                    open(os.path.join(ind, "21_PHAS_like", "21_PHAS_like.gff"), "w") as fout:
                fout.write(fin.read().replace("\t21-PHAS\t", "\t21-PHAS-like\t"))
            individual_text = {
                name: open(os.path.join(ind, "21_PHAS_like", name)).read()
                for name in os.listdir(os.path.join(ind, "21_PHAS_like"))
            }
            _write_result_directory(pool, phase=phase, loci=[
                _locus("1:20000..20400", "1", 20000, 20400, ("ALL_LIBS", "p2")),
                _locus("1:30000..30400", "1", 30000, 30400, ("ALL_LIBS", "p3")),
            ])
            _set_strict(pool, phase, {"1:20000..20400": 18.0, "1:30000..30400": 9.0})

            pe.combine_evidence(ind, pool, out, run_dir=root, cutoff=15.0, exact_cutoff="off", max_length="off")
            like = os.path.join(out, "21_PHAS_like")
            self.assertEqual(sorted(os.listdir(like)), sorted(individual_text))
            for name, text in individual_text.items():
                self.assertTrue(open(os.path.join(like, name)).read().startswith(text), name)
            calls = pd.read_csv(os.path.join(like, "21_PHAS_like_calls.tsv"), sep="\t")
            self.assertEqual(list(calls.identifier), ["3:500..900", "1:30000..30400"])
            evidence = pd.read_csv(os.path.join(like, "21_PHAS_like_classification_evidence.tsv"), sep="\t",
                                   keep_default_na=False)
            pooled_rows = evidence[evidence.alib == "ALL_LIBS"]
            self.assertEqual(list(pooled_rows.identifier), ["1:30000..30400"])
            self.assertEqual(evidence.index[-1], pooled_rows.index[0])  # after the copied per-library rows
            self.assertEqual(
                pooled_rows[["report_label", "final_class", "evidence_reason"]].values.tolist(),
                [["non-PHAS", "PHAS-like", "pooled_only_failed_strict"]],
            )
            with open(os.path.join(like, "21_PHAS_like.gff")) as fh:
                gff = [line.split("\t") for line in fh if line.strip()]
            self.assertEqual([(g[0], g[2], int(g[3])) for g in gff],
                             [("3", "21-PHAS-like", 500), ("1", "21-PHAS-like", 30000)])
            phasirnas = pd.read_csv(os.path.join(like, "21_PHAS_like_phasiRNAs.tsv"), sep="\t")
            self.assertEqual(set(phasirnas.identifier), {"3:500..900", "1:30000..30400"})

    def test_auto_cutoff_uses_decoys_from_the_pooled_read_table(self):
        phase = 21
        with tempfile.TemporaryDirectory() as root:
            ind = os.path.join(root, "21_results_individual")
            pool = os.path.join(root, "21_results_pooled")
            out = os.path.join(root, "21_results")
            _write_result_directory(ind, phase=phase, loci=[_locus("1:1000..1500", "1", 1000, 1500, ("libA", "a1"))])
            phased = _phased_cluster(20000, 21, 14)
            rng = np.random.default_rng(1)
            noise = [("w", int(30000 + rng.integers(0, 400)), 21, 2.0) for _ in range(40)]
            _write_result_directory(pool, phase=phase, loci=[
                _locus("1:20000..20400", "1", 20000, 20400, ("ALL_LIBS", "p2")),
                _locus("1:30000..30400", "1", 30000, 30400, ("ALL_LIBS", "p3")),
            ])
            observed = {}
            rows = []
            for identifier, cid, cluster in (("1:20000..20400", "c2", phased), ("1:30000..30400", "c3", noise)):
                df = _frame(cluster)
                observed[identifier] = pe.strict_score_arrays(df.strand, df.pos, df.len, df.abun, phase)
                for strand, pos, length, abun in cluster:
                    rows.append({"alib": "ALL_LIBS", "clusterID": cid, "chromosome": "1", "strand": strand,
                                 "pos": pos, "len": length, "abun": abun, "identifier": identifier})
            pd.DataFrame(rows).to_csv(os.path.join(root, "concat_21_PHAS_to_detect.tab.gz"), sep="\t", index=False)
            _set_strict(pool, phase, observed)

            result = pe.combine_evidence(ind, pool, out, run_dir=root, cutoff="decoy", fdr=0.05, replicates=20,
                                         min_auto_loci=1, floor=0.0)
            self.assertEqual(result.summary["recomputed_score_mismatches"], 0)
            self.assertEqual(result.summary["decoy_scores"], 40)
            table = pd.read_csv(os.path.join(out, "21_pooled_evidence.tsv"), sep="\t")
            tiers = dict(zip(table.identifier, table.tier))
            self.assertEqual(tiers["1:20000..20400"], "kept")
            self.assertEqual(tiers["1:30000..30400"], "PHAS-like")

    def test_fallback_without_read_table(self):
        phase = 21
        with tempfile.TemporaryDirectory() as root:
            ind = os.path.join(root, "ind")
            pool = os.path.join(root, "pool")
            _write_result_directory(ind, phase=phase, loci=[_locus("1:1000..1500", "1", 1000, 1500, ("libA", "a1"))])
            _write_result_directory(pool, phase=phase, loci=[_locus("1:5000..5400", "1", 5000, 5400, ("ALL_LIBS", "p"))])
            _set_strict(pool, phase, {"1:5000..5400": 21.0})
            result = pe.combine_evidence(ind, pool, os.path.join(root, "out"), run_dir=root, min_auto_loci=1,
                                         cutoff="decoy")
            self.assertEqual(result.cutoff, pe.DEFAULT_STRICT_FLOOR)
            self.assertIn("no pooled read table", result.cutoff_source)
            self.assertEqual(result.summary["pooled_only_kept"], 1)

    def test_few_pooled_only_loci_use_the_floor(self):
        phase = 21
        with tempfile.TemporaryDirectory() as root:
            ind = os.path.join(root, "ind")
            pool = os.path.join(root, "pool")
            _write_result_directory(ind, phase=phase, loci=[_locus("1:1000..1500", "1", 1000, 1500, ("libA", "a1"))])
            _write_result_directory(pool, phase=phase, loci=[
                _locus("1:5000..5400", "1", 5000, 5400, ("ALL_LIBS", "p")),
                _locus("1:7000..7400", "1", 7000, 7400, ("ALL_LIBS", "q")),
            ])
            _set_strict(pool, phase, {"1:5000..5400": 13.0, "1:7000..7400": 12.0})
            result = pe.combine_evidence(ind, pool, os.path.join(root, "out"), run_dir=root, cutoff="decoy")
            self.assertEqual(result.cutoff, 12.5)
            self.assertIn("fewer than 20 pooled-only loci", result.cutoff_source)
            self.assertEqual((result.summary["pooled_only_kept"], result.summary["pooled_only_phas_like"]), (1, 1))

    def test_auto_estimate_is_raised_to_the_floor(self):
        phase = 21
        with tempfile.TemporaryDirectory() as root:
            ind = os.path.join(root, "ind")
            pool = os.path.join(root, "pool")
            _write_result_directory(ind, phase=phase, loci=[_locus("1:1000..1500", "1", 1000, 1500, ("libA", "a1"))])
            identifier = "1:20000..20400"
            _write_result_directory(pool, phase=phase, loci=[_locus(identifier, "1", 20000, 20400, ("ALL_LIBS", "p"))])
            # Weakly phased: a real but low score that beats its decoys.
            cluster = _phased_cluster(20000, 21, 4, abun=3.0)
            df = _frame(cluster)
            score = pe.strict_score_arrays(df.strand, df.pos, df.len, df.abun, phase)
            pd.DataFrame([{"alib": "ALL_LIBS", "clusterID": "c", "chromosome": "1", "strand": s, "pos": p,
                           "len": l, "abun": a, "identifier": identifier} for s, p, l, a in cluster]
                         ).to_csv(os.path.join(root, "concat_21_PHAS_to_detect.tab.gz"), sep="\t", index=False)
            _set_strict(pool, phase, {identifier: score})
            result = pe.combine_evidence(ind, pool, os.path.join(root, "out"), run_dir=root, cutoff="decoy",
                                         min_auto_loci=1, floor=score + 1.0, fdr=0.5)
            self.assertEqual(result.cutoff, score + 1.0)
            self.assertIn("raised to the floor", result.cutoff_source)
            self.assertEqual(result.summary["pooled_only_phas_like"], 1)


class ReferenceCutoffTests(unittest.TestCase):
    def test_effective_min_libraries(self):
        self.assertEqual(pe.effective_min_libraries(3, None), 3)
        self.assertEqual(pe.effective_min_libraries(3, 10), 3)
        self.assertEqual(pe.effective_min_libraries(3, 2), 2)
        self.assertEqual(pe.effective_min_libraries(5, 4), 4)
        self.assertEqual(pe.effective_min_libraries(1, 10), 2)

    def test_reference_cutoff_is_a_linear_percentile(self):
        self.assertAlmostEqual(pe.reference_cutoff([10.0, 20.0, 30.0, float("nan")], 50), 20.0)
        self.assertAlmostEqual(pe.reference_cutoff([10.0, 20.0], 5), 10.5)
        self.assertTrue(np.isnan(pe.reference_cutoff([float("nan")], 5)))

    def _runs(self, root, n_reference=4, extra_pooled_only=()):
        """Per-library loci: reference anchors seen in 3 libraries, one anchor whose
        3 libraries come from two per-library loci, one anchor seen in 1 library.
        ``extra_pooled_only`` adds (identifier, strict score) pooled-only loci."""
        phase = 21
        ind = os.path.join(root, "21_results_individual")
        pool = os.path.join(root, "21_results_pooled")
        ind_loci, pool_loci, strict = [], [], {}
        for k in range(n_reference):
            start = 1000 + k * 10000
            ind_loci.append(_locus(f"1:{start}..{start + 500}", "1", start, start + 500,
                                   ("libA", f"a{k}"), ("libB", f"b{k}"), ("libC", f"c{k}")))
            pid = f"1:{start + 50}..{start + 550}"
            pool_loci.append(_locus(pid, "1", start + 50, start + 550, ("ALL_LIBS", f"p{k}")))
            strict[pid] = 20.0 + 2.0 * k
        # two per-library loci (libA+libB, libC) inside one pooled locus: 3 libraries together
        ind_loci.append(_locus("2:1000..1400", "2", 1000, 1400, ("libA", "x1"), ("libB", "x2")))
        ind_loci.append(_locus("2:1500..1900", "2", 1500, 1900, ("libC", "x3")))
        pool_loci.append(_locus("2:1000..1900", "2", 1000, 1900, ("ALL_LIBS", "px")))
        strict["2:1000..1900"] = 40.0
        # anchor seen in one library only: not a reference locus
        ind_loci.append(_locus("3:1000..1400", "3", 1000, 1400, ("libA", "y1")))
        pool_loci.append(_locus("3:1000..1400", "3", 1000, 1400, ("ALL_LIBS", "py")))
        strict["3:1000..1400"] = 5.0
        # pooled-only loci
        for pid, value in (("4:1000..1400", 30.0), ("4:5000..5400", 20.5), ("4:9000..9400", 19.0),
                           *extra_pooled_only):
            pool_loci.append(_locus(pid, pid.split(":")[0], int(pid.split(":")[1].split("..")[0]),
                                    int(pid.split("..")[1]), ("ALL_LIBS", "q" + pid.replace(":", "_"))))
            strict[pid] = value
        _write_result_directory(ind, phase=phase, loci=ind_loci)
        _write_result_directory(pool, phase=phase, loci=pool_loci)
        _set_strict(pool, phase, strict)
        return ind, pool

    def test_auto_cutoff_from_reference_loci(self):
        with tempfile.TemporaryDirectory() as root:
            ind, pool = self._runs(root)
            out = os.path.join(root, "21_results")
            result = pe.combine_evidence(ind, pool, out, run_dir=root, min_auto_loci=1, floor=0.0, n_libraries=3)
            # reference scores 20, 22, 24, 26 and 40; the 3-library anchor made of two
            # per-library loci counts, the 1-library anchor (5.0) does not
            expected = float(np.percentile([20.0, 22.0, 24.0, 26.0, 40.0], 5))
            self.assertAlmostEqual(result.cutoff, expected)
            self.assertIn("5th percentile of 5 reference loci called in at least 3 libraries", result.cutoff_source)
            self.assertEqual(result.summary["reference_loci"], 5)
            self.assertEqual(result.summary["reference_min_libraries"], 3)
            self.assertEqual(result.summary["reference_at_or_above_cutoff"], "4 of 5")
            self.assertEqual(result.summary["anchors_at_or_above_cutoff"], "4 of 6")
            self.assertEqual(result.summary["decoy_scores"], "")
            table = pd.read_csv(os.path.join(out, "21_pooled_evidence.tsv"), sep="\t")
            rows = table.set_index("identifier")
            self.assertEqual(rows.loc["2:1000..1900", "libraries"], 3)
            self.assertEqual(rows.loc["2:1000..1900", "reference"], "yes")
            self.assertEqual(rows.loc["3:1000..1400", "reference"], "no")
            self.assertEqual(rows.loc["4:1000..1400", "libraries"], 0)
            self.assertEqual(rows.loc["4:1000..1400", "tier"], "kept")
            self.assertEqual(rows.loc["4:5000..5400", "tier"], "kept")
            self.assertEqual(rows.loc["4:9000..9400", "tier"], "PHAS-like")

    def test_two_library_runs_need_two_libraries(self):
        with tempfile.TemporaryDirectory() as root:
            ind, pool = self._runs(root)
            result = pe.combine_evidence(ind, pool, os.path.join(root, "out"), run_dir=root,
                                         min_auto_loci=1, floor=0.0, n_libraries=2)
            self.assertEqual(result.summary["reference_min_libraries"], 2)
            self.assertEqual(result.summary["reference_loci"], 5)

    def test_auto_falls_back_to_the_floor(self):
        with tempfile.TemporaryDirectory() as root:
            ind, pool = self._runs(root)
            few = pe.combine_evidence(ind, pool, os.path.join(root, "a"), run_dir=root, n_libraries=3)
            self.assertEqual(few.cutoff, pe.DEFAULT_STRICT_FLOOR)
            self.assertIn("fewer than 20 reference loci", few.cutoff_source)
            raised = pe.combine_evidence(ind, pool, os.path.join(root, "b"), run_dir=root, n_libraries=3,
                                         min_auto_loci=1, floor=25.0)
            self.assertEqual(raised.cutoff, 25.0)
            self.assertIn("raised to the floor 25", raised.cutoff_source)
            with self.assertRaises(pe.EvidenceError):
                pe.combine_evidence(ind, pool, os.path.join(root, "c"), run_dir=root, percentile=0)


class ExactAndLengthTests(unittest.TestCase):
    """The exact cut-off and the maximum length for pooled-only loci."""

    _runs = ReferenceCutoffTests._runs

    # Exact scores: the five reference loci, the one-library anchor, then the pooled-only loci.
    EXACT = {
        "1:1050..1550": 10.0, "1:11050..11550": 12.0, "1:21050..21550": 14.0, "1:31050..31550": 16.0,
        "2:1000..1900": 30.0, "3:1000..1400": 2.0,
        "4:1000..1400": 20.0,   # passes everything
        "4:5000..5400": 9.0,    # passes the strict cut-off, fails the exact one
        "4:9000..9400": 15.0,   # fails the strict cut-off only
        "5:1000..3000": 25.0,   # 2,001 nt: fails the length only
    }

    def _setup(self, root):
        ind, pool = self._runs(root, extra_pooled_only=(("5:1000..3000", 35.0),))
        _set_column(pool, 21, "Howell_exact_support_score", self.EXACT)
        return ind, pool

    def test_auto_exact_cutoff_and_maximum_length(self):
        with tempfile.TemporaryDirectory() as root:
            ind, pool = self._setup(root)
            out = os.path.join(root, "21_results")
            result = pe.combine_evidence(ind, pool, out, run_dir=root, min_auto_loci=1, floor=0.0, n_libraries=3)
            s = result.summary
            self.assertAlmostEqual(float(s["exact_cutoff"]), float(np.percentile([10.0, 12.0, 14.0, 16.0, 30.0], 5)),
                                   places=4)
            self.assertIn("5th percentile of the exact scores of 5 reference loci", s["exact_cutoff_source"])
            # per-library calls: 12 of 501 nt (4 loci x 3 libraries) and 4 of 401 nt
            lengths = [501] * 12 + [401] * 4
            self.assertEqual(s["max_length"], int(np.floor(np.percentile(lengths, 95))))
            self.assertIn("95th percentile of the lengths of 16 per-library calls", s["max_length_source"])
            self.assertEqual((s["pooled_only_kept"], s["pooled_only_phas_like"]), (1, 3))
            self.assertEqual((s["pooled_only_failing_strict"], s["pooled_only_failing_exact"],
                              s["pooled_only_failing_length"]), (1, 1, 1))
            rows = pd.read_csv(os.path.join(out, "21_pooled_evidence.tsv"), sep="\t",
                               keep_default_na=False).set_index("identifier")
            self.assertEqual(rows.loc["4:1000..1400", "tier"], "kept")
            self.assertEqual(rows.loc["4:1000..1400", "failed_tests"], "")
            self.assertEqual(rows.loc["4:5000..5400", "failed_tests"], "exact")
            self.assertEqual(rows.loc["4:9000..9400", "failed_tests"], "strict")
            self.assertEqual(rows.loc["5:1000..3000", "failed_tests"], "length")
            self.assertEqual(rows.loc["5:1000..3000", "length"], 2001)
            self.assertEqual(rows.loc["2:1000..1900", "failed_tests"], "")
            self.assertEqual(float(rows.loc["4:5000..5400", "Howell_exact_support_score"]), 9.0)
            like = pd.read_csv(os.path.join(out, "21_PHAS_like", "21_PHAS_like_calls.tsv"), sep="\t")
            self.assertEqual(set(like.identifier), {"4:5000..5400", "4:9000..9400", "5:1000..3000"})
            evidence = pd.read_csv(os.path.join(out, "21_PHAS_like", "21_PHAS_like_classification_evidence.tsv"),
                                   sep="\t").set_index("identifier")
            self.assertEqual(set(evidence.final_class), {"PHAS-like"})
            self.assertEqual(set(evidence.report_label), {"non-PHAS"})
            self.assertEqual(evidence.loc["4:5000..5400", "evidence_reason"], "pooled_only_failed_exact")
            self.assertEqual(evidence.loc["5:1000..3000", "evidence_reason"], "pooled_only_failed_length")
            calls = pd.read_csv(os.path.join(out, "21_calls.tsv"), sep="\t")
            self.assertEqual(set(calls.loc[calls.alib == "ALL_LIBS", "identifier"]), {"4:1000..1400"})

    def test_user_values_and_off(self):
        with tempfile.TemporaryDirectory() as root:
            ind, pool = self._setup(root)
            both_off = pe.combine_evidence(ind, pool, os.path.join(root, "a"), run_dir=root, min_auto_loci=1,
                                           floor=0.0, n_libraries=3, exact_cutoff="off", max_length="off")
            self.assertEqual((both_off.summary["exact_cutoff"], both_off.summary["max_length"]), ("none", "none"))
            self.assertEqual(both_off.summary["pooled_only_kept"], 3)  # only the strict cut-off applies
            user = pe.combine_evidence(ind, pool, os.path.join(root, "b"), run_dir=root, min_auto_loci=1,
                                       floor=0.0, n_libraries=3, cutoff="off", exact_cutoff=16.0, max_length=401)
            self.assertEqual(user.summary["exact_cutoff_source"], "set by the user")
            self.assertEqual(user.summary["max_length"], 401)
            # 4:1000 (exact 20, 401 nt) kept; 4:5000 exact 9 and 4:9000 exact 15 fail; 5:1000 too long
            self.assertEqual(user.summary["pooled_only_kept"], 1)
            self.assertEqual(user.summary["cutoff_source"], "off (no strict Howell cut-off)")

    def test_no_auto_limits_with_few_loci(self):
        with tempfile.TemporaryDirectory() as root:
            ind, pool = self._setup(root)
            result = pe.combine_evidence(ind, pool, os.path.join(root, "out"), run_dir=root, n_libraries=3)
            s = result.summary
            self.assertEqual((s["exact_cutoff"], s["max_length"]), ("none", "none"))
            self.assertIn("fewer than 20 reference loci", s["exact_cutoff_source"])
            self.assertIn("fewer than 20 per-library calls", s["max_length_source"])
            self.assertEqual((s["pooled_only_failing_exact"], s["pooled_only_failing_length"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
