# phasis/cli.py
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional
from .pipeline import run_pipeline

from . import __version__
from . import runtime as rt
from .deps_check import require_dependencies
from .env import getenv


_CLEANUP_ONLY_FLAGS = {"-cleanup", "-cleanup_all", "-cleanup_index"}
EVIDENCE_MODES = ("combined", "individual", "pooled")
# Options that the combined mode sets itself for each of its two passes.
_COMBINED_OPTIONS_WITH_VALUE = {
    "--evidence_mode", "--outdir", "--pooled_strict_howell_cutoff", "--pooled_fdr",
    "--pooled_reference_percentile", "--pooled_reference_min_libraries",
    "--pooled_exact_howell_cutoff", "--pooled_max_length",
}
_COMBINED_FLAGS = {"--pool_libraries", "--concat_libs"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()

    reqflags = parser.add_argument_group("required arguments")
    reqflags.add_argument(
        "-libs",
        help="Quality-controlled libraries to process (FASTA, tag-count, or preprocessed sRNA FASTQ; plain text or .gz)",
        required=False,
        nargs="*",
    )
    reqflags.add_argument(
        "-reference",
        help="Genome or transcriptome reference FASTA (plain text or .gz)",
        required=False,
    )

    parser.add_argument("-maxhits", default=25, type=int,
                        help="Number of genome/transcriptome hits passed as -k to hisat2 [default 25]")
    parser.add_argument("-runtype", default="G", type=str,
                        help="Deprecated compatibility alias for reference ID mode: G=numeric, T/S=preserve [default G]")
    parser.add_argument(
        "--reference_id_mode",
        choices=("numeric", "preserve"),
        default=None,
        help="Reference FASTA ID handling for the indexed .clean.fa: numeric or preserve [default derived from -runtype]",
    )
    parser.add_argument("-mindepth", default=1, type=int,
                        help="Minimum depth for p-value computation [default 1]")
    parser.add_argument("-uniqueRatioCut", default=0.2, type=float,
                        help="Proportion of uniquely mapped reads filter [default 0.2]")
    parser.add_argument("-max_complexity", default=0.3, type=float,
                        help="Max complexity filter [default 0.3]")
    parser.add_argument("-mismat", default=0, type=int,
                        help="Post-alignment mismatch filter applied while parsing alignments [default 0]")
    parser.add_argument("-libformat", default="F", type=str,
                        help="Library format: FASTA (F), tag-count (T), or preprocessed sRNA FASTQ (Q; 18-35 nt) [default F]")
    parser.add_argument(
        "--fastq-chunk-unique-tags",
        dest="fastq_chunk_unique_tags",
        type=int,
        default=None,
        metavar="N",
        help=(
            "For -libformat Q, maximum unique tags held in RAM before writing a temporary "
            "aggregation chunk; lower values reduce RAM and increase temporary disk I/O "
            "[default 250000]"
        ),
    )
    parser.add_argument("-phase", default=21, type=int,
                        help="Desired phase length [default 21]")
    parser.add_argument("-clustbuffer", default=300, type=int,
                        help="Max distance to merge clusters [default 300]")
    parser.add_argument("-phasisScoreCutoff", default=50, type=int,
                        help="Min score to report PHAS [21:50 | 24:250]")
    parser.add_argument("-minClusterLength", default=350, type=int,
                        help="Min length to score a PHAS locus [default 350]")
    parser.add_argument("-cores", default=0, type=int,
                        help="0: all available cores | >0: exact cores [default 0]")
    parser.add_argument("-norm", action="store_true",
                        help="Enable normalization (CP10M) [default False]")
    parser.add_argument("-norm_factor", type=float, default=1e7,
                        help="Normalization factor (default 1e7)")
    parser.add_argument(
        "-classifier",
        default=None,
        type=str,
        help=(
            "Deprecated compatibility option. KNN and GMM are accepted for "
            "older scripts but ignored; Phasis always uses GMM internally"
        ),
    )
    cleanup_group = parser.add_mutually_exclusive_group()
    cleanup_group.add_argument(
        "-cleanup",
        action="store_true",
        help="Cleanup-only mode: delete intermediate files, keep index/ and indexing metadata in phasis.mem; refuses to run outside a detected Phasis run directory",
    )
    cleanup_group.add_argument(
        "-cleanup_all", "-cleanup_index",
        dest="cleanup_all",
        action="store_true",
        help="Cleanup-only mode: delete all intermediates, index/, and phasis.mem; refuses to run outside a detected Phasis run directory",
    )
    parser.add_argument("-steps", default="both", type=str,
                        help="both | cfind | class [default both]")
    parser.add_argument(
        "-class_cluster_file",
        "-class_cluster_files",
        nargs="*",
        dest="class_cluster_file",
        help="Optional cluster file(s) for -steps class; inferred from -libs when omitted",
    )
    parser.add_argument("-min_Howell_score", type=float, default=12.5,
                        help="Minimum Howell score [default 12.5]")
    parser.add_argument(
        "--pool_libraries",
        dest="concat_libs",
        action="store_true",
        help=(
            "Pool all input libraries into one virtual library before PHAS "
            "candidate detection; cross-library heatmaps are omitted"
        ),
    )
    parser.add_argument(
        "--concat_libs",
        dest="concat_libs",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--evidence_mode",
        dest="evidence_mode",
        choices=EVIDENCE_MODES,
        default=None,
        help=(
            "individual: libraries analysed separately. "
            "combined: per-library and pooled evidence in one run (about twice the run time); "
            "per-library loci are kept and pooled-only loci must pass --pooled_strict_howell_cutoff, "
            "--pooled_exact_howell_cutoff and --pooled_max_length, the others are reported as "
            "PHAS-like (runs as individual with one library or when -steps is not both). "
            "pooled: same as --pool_libraries [default individual]"
        ),
    )
    parser.add_argument(
        "--pooled_strict_howell_cutoff",
        dest="pooled_strict_howell_cutoff",
        default="auto",
        metavar="{auto,decoy,off,NUMBER}",
        help=(
            "Combined mode: minimum strict Howell score (Peak_Howell_score_strict) of loci "
            "found only in the pooled evidence; lower ones are reported as PHAS-like. "
            "auto: the --pooled_reference_percentile of the pooled strict scores of reference "
            "loci (pooled loci also called in at least --pooled_reference_min_libraries "
            "libraries), never below -min_Howell_score, and -min_Howell_score itself with fewer "
            "than 20 reference loci. decoy (deprecated, likely removed in a future release): "
            "target-decoy FDR estimate (see --pooled_fdr). "
            "off: no strict cut-off [default auto]"
        ),
    )
    parser.add_argument(
        "--pooled_exact_howell_cutoff",
        dest="pooled_exact_howell_cutoff",
        default="auto",
        metavar="{auto,off,NUMBER}",
        help=(
            "Combined mode: minimum exact Howell score (Howell_exact_support_score, no +-1 nt "
            "wobble) of loci found only in the pooled evidence; lower ones are reported as "
            "PHAS-like. auto: the --pooled_reference_percentile of the pooled exact scores of reference "
            "loci; none with fewer than 20 reference loci. off: no exact cut-off [default auto]"
        ),
    )
    parser.add_argument(
        "--pooled_max_length",
        dest="pooled_max_length",
        default="auto",
        metavar="{auto,off,NT}",
        help=(
            "Combined mode: maximum length in nt of loci found only in the pooled evidence; "
            "longer ones are reported as PHAS-like. auto: the (100 - "
            "--pooled_reference_percentile)th percentile (95th by default) of the lengths of the "
            "per-library calls; none with fewer than 20 per-library calls. off: no maximum "
            "[default auto]"
        ),
    )
    parser.add_argument(
        "--pooled_reference_percentile",
        dest="pooled_reference_percentile",
        type=float,
        default=5.0,
        help=(
            "Combined mode: percentile of the reference loci's pooled strict and exact scores used "
            "as the auto cut-offs; the auto maximum length uses 100 minus this percentile of the "
            "per-library call lengths [default 5]"
        ),
    )
    parser.add_argument(
        "--pooled_reference_min_libraries",
        dest="pooled_reference_min_libraries",
        type=int,
        default=3,
        help=(
            "Combined mode with an auto cut-off: libraries whose per-library calls must overlap a "
            "pooled locus for it to be a reference locus; lowered to the number of libraries in "
            "the run when there are fewer, never below 2 [default 3]"
        ),
    )
    parser.add_argument(
        "--pooled_fdr",
        dest="pooled_fdr",
        type=float,
        default=0.05,
        help="Combined mode with the decoy cut-off (deprecated): target false-discovery rate among kept pooled-only loci [default 0.05]",
    )
    parser.add_argument("--outdir", dest="outdir", metavar="DIR", type=str,
                        default="{phase}_results",
                        help="Output directory (supports {phase}); default {phase}_results")
    parser.add_argument(
        "--plot_staging",
        dest="plot_staging",
        choices=("auto", "local", "direct"),
        default=None,
        help="Individual PHAS locus plot write mode: auto, local scratch staging, or direct [default auto]",
    )
    parser.add_argument(
        "--legacy_classification",
        dest="legacy_classification",
        action="store_true",
        help="Restore the legacy binary PHAS/non-PHAS labeling without the default evidence interpretation layer",
    )
    parser.add_argument(
        "--classification_overrides",
        dest="classification_overrides",
        metavar="PATH",
        type=str,
        default=None,
        help="Optional TSV with per-detection final_class overrides keyed by identifier and alib; may include evidence_reason and note",
    )
    parser.add_argument(
        "--locus_plot_mode",
        dest="locus_plot_mode",
        choices=("clean", "debug"),
        default="clean",
        help="Locus Howell panel mode: clean hides relaxed off-lattice trace points; debug preserves the full relaxed trace [default clean]",
    )
    parser.add_argument(
        "--no_locus_plots",
        dest="locus_plots",
        action="store_false",
        default=True,
        help=(
            "Do not render the individual PHAS and PHAS-like locus plots; all "
            "result tables (including the phasiRNA tables), GFF files and "
            "summary PDFs are still written"
        ),
    )
    compression_group = parser.add_mutually_exclusive_group()
    compression_group.add_argument(
        "--compress_intermediates",
        dest="compress_intermediates",
        action="store_true",
        default=True,
        help="Gzip completed Phase II text intermediates after writing them [default enabled]",
    )
    compression_group.add_argument(
        "--no_compress_intermediates",
        dest="compress_intermediates",
        action="store_false",
        help="Keep completed Phase II text intermediates as plain TSV/TAB files",
    )

    parser.add_argument(
        "-version", action="version",
        help="Print the version and quit",
        version="%(prog)s " + __version__,
    )

    return parser


def _normalize_outdir(outdir: str, phase: int) -> str:
    if not outdir or outdir == "{phase}_results":
        outdir = f"{phase}_results"
    else:
        outdir = outdir.replace("{phase}", str(phase))

    outdir = os.path.abspath(os.path.expanduser(outdir))
    os.makedirs(outdir, exist_ok=True)
    return outdir


def _validate_args(args: argparse.Namespace) -> None:
    requested_classifier = str(args.classifier or "GMM").upper()
    args.requested_classifier = requested_classifier
    args.libformat = str(args.libformat).upper()
    args.runtype = str(args.runtype).upper()
    args.steps = str(args.steps).lower()

    if requested_classifier not in ("KNN", "GMM"):
        print("\nERROR: Wrong classifier option (legacy accepted values: KNN or GMM)\n")
        raise SystemExit(2)

    if args.classifier is not None:
        print(
            "WARNING: -classifier is deprecated and ignored; "
            "Phasis always uses GMM classification."
        )
    args.classifier = "GMM"

    if args.libformat not in ("F", "T", "Q"):
        print("\nERROR: Wrong libformat option (use F, T, or Q)\n")
        raise SystemExit(2)

    if args.fastq_chunk_unique_tags is not None and args.fastq_chunk_unique_tags < 1:
        print("\nERROR: --fastq-chunk-unique-tags must be a positive integer\n")
        raise SystemExit(2)

    if args.cores < 0:
        print("\nERROR: -cores must be 0 (all available cores) or a positive integer\n")
        raise SystemExit(2)

    if args.concat_libs:
        if args.evidence_mode not in (None, "pooled"):
            print("\nERROR: --pool_libraries cannot be combined with --evidence_mode " + str(args.evidence_mode) + "\n")
            raise SystemExit(2)
        args.evidence_mode = "pooled"
    if args.evidence_mode is None:
        args.evidence_mode = "individual"
    args.concat_libs = args.evidence_mode == "pooled"
    if args.evidence_mode == "combined":
        from .pooled_evidence import EvidenceError, parse_cutoff, parse_exact_cutoff, parse_max_length
        for option, parser_fn in (
            ("pooled_strict_howell_cutoff", parse_cutoff),
            ("pooled_exact_howell_cutoff", parse_exact_cutoff),
            ("pooled_max_length", parse_max_length),
        ):
            try:
                setattr(args, option, parser_fn(getattr(args, option)))
            except EvidenceError as exc:
                print(f"\nERROR: --{option}: {exc}\n")
                raise SystemExit(2)
        if args.pooled_strict_howell_cutoff == "decoy":
            print("[WARN] --pooled_strict_howell_cutoff decoy is deprecated and will likely be removed "
                  "in a future release; the default auto uses reference loci instead.")
        if not (0.0 < float(args.pooled_fdr) < 1.0):
            print("\nERROR: --pooled_fdr must be between 0 and 1\n")
            raise SystemExit(2)
        if not (0.0 < float(args.pooled_reference_percentile) < 100.0):
            print("\nERROR: --pooled_reference_percentile must be between 0 and 100\n")
            raise SystemExit(2)
        if int(args.pooled_reference_min_libraries) < 2:
            print("\nERROR: --pooled_reference_min_libraries must be at least 2\n")
            raise SystemExit(2)
        unique_libs = {os.path.abspath(str(x)) for x in (args.libs or [])}
        if len(unique_libs) < 2:
            if unique_libs:
                print("[INFO] One library: combined evidence runs as individual (per-library) evidence.")
            args.evidence_mode = "individual"
        elif str(args.steps).lower() != "both":
            print("[INFO] -steps " + str(args.steps) + ": combined evidence needs -steps both; running individual evidence.")
            args.evidence_mode = "individual"

    if args.runtype not in ("G", "T", "S"):
        print("\nERROR: Wrong runtype option (use G, T, or S)\n")
        raise SystemExit(2)

    if args.reference_id_mode:
        args.reference_id_mode = str(args.reference_id_mode).strip().lower()

    if args.steps not in ("both", "cfind", "class"):
        print("ERROR: Invalid value for -steps. Use: both, cfind, class\n")
        raise SystemExit(2)

    if args.class_cluster_file and args.steps != "class":
        print(
            "[WARN] -class_cluster_file/-class_cluster_files is only used with "
            "-steps class; supplied cluster files will be ignored for this run."
        )


def _reference_id_mode_from_args(args: argparse.Namespace) -> str:
    if args.reference_id_mode:
        return args.reference_id_mode
    return "numeric" if args.runtype == "G" else "preserve"


def _cleanup_requested(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "cleanup", False) or getattr(args, "cleanup_all", False))


def _validate_cleanup_only_argv(argv: List[str]) -> None:
    extras = [token for token in argv if token not in _CLEANUP_ONLY_FLAGS]
    if extras:
        print("[ERROR] Cleanup modes must be run without any other arguments.")
        print("Use either 'phasis -cleanup' or 'phasis -cleanup_all' (alias: -cleanup_index).")
        raise SystemExit(2)


def _format_cleanup_markers(markers: List[str]) -> str:
    if not markers:
        return "<none>"
    return ", ".join(markers)


def _validate_cleanup_target_dir(base_dir: str) -> None:
    from . import cache

    target_dir, found, missing = cache.detect_cleanup_run_dir(base_dir)
    if len(found) >= cache.CLEANUP_REQUIRED_MARKERS:
        return None

    print("[ERROR] Cleanup refused because this does not look like a Phasis run directory.")
    print(f"[ERROR] Directory: {target_dir}")
    print(f"[ERROR] Found markers: {_format_cleanup_markers(found)}")
    print(f"[ERROR] Missing markers: {_format_cleanup_markers(missing)}")
    print(
        f"[ERROR] Expected at least {cache.CLEANUP_REQUIRED_MARKERS} of: "
        f"{_format_cleanup_markers(list(cache.CLEANUP_RUN_MARKERS))}"
    )
    print("[ERROR] Run cleanup from the Phasis run root that contains run metadata and outputs.")
    raise SystemExit(2)


def _run_cleanup_mode(args: argparse.Namespace) -> int:
    from . import cache

    base_dir = os.path.abspath(os.getcwd())
    _validate_cleanup_target_dir(base_dir)

    if getattr(args, "cleanup_all", False):
        cache.cleanup_all(base_dir)
        print("[INFO] Full cleanup completed. Results directories were preserved.")
    else:
        cache.cleanup(base_dir)
        print("[INFO] Intermediate cleanup completed. Preserved index/ and indexing metadata in phasis.mem.")

    return 0


def configure_runtime(args: argparse.Namespace) -> None:
    """
    Single source of truth: write configuration into phasis.runtime (rt.*).
    Worker processes will rehydrate from the saved runtime snapshot.
    """
    _validate_args(args)

    # phase-dependent window settings + cutoff clamping
    if args.phase > 21:
        window_len, sliding = 26, 8
        score_cutoff = int(args.phasisScoreCutoff)
        min_cutoff, max_cutoff = 250, 300
        orig = score_cutoff
        if score_cutoff < min_cutoff:
            score_cutoff = min_cutoff
            print(f"[INFO] phase={args.phase} > 21: phasisScoreCutoff raised from {orig} to {score_cutoff} (min {min_cutoff}).")
        elif score_cutoff > max_cutoff:
            score_cutoff = max_cutoff
            print(f"[INFO] phase={args.phase} > 21: phasisScoreCutoff lowered from {orig} to {score_cutoff} (max {max_cutoff}).")
        else:
            print(f"[INFO] phase={args.phase} > 21: phasisScoreCutoff kept at {score_cutoff} (within [{min_cutoff}, {max_cutoff}]).")
    else:
        window_len, sliding = 23, 5
        score_cutoff = int(args.phasisScoreCutoff)

    outdir = _normalize_outdir(args.outdir, args.phase)

    # write everything to runtime
    rt.libs = args.libs
    rt.reference = args.reference
    rt.norm = args.norm
    rt.norm_factor = args.norm_factor
    rt.maxhits = args.maxhits
    rt.runtype = args.runtype
    rt.reference_id_mode = _reference_id_mode_from_args(args)
    rt.mindepth = args.mindepth
    rt.uniqueRatioCut = args.uniqueRatioCut
    rt.max_complexity = args.max_complexity
    rt.mismat = args.mismat
    rt.libformat = args.libformat
    rt.fastq_chunk_unique_tags = args.fastq_chunk_unique_tags
    rt.phase = args.phase
    rt.clustbuffer = args.clustbuffer
    rt.phasisScoreCutoff = score_cutoff
    rt.minClusterLength = args.minClusterLength
    rt.window_len = window_len
    rt.sliding = sliding
    rt.cores = args.cores
    rt.classifier = args.classifier
    rt.steps = args.steps
    rt.class_cluster_file = args.class_cluster_file
    rt.min_Howell_score = args.min_Howell_score
    rt.concat_libs = args.concat_libs
    rt.evidence_mode = args.evidence_mode
    rt.outdir = outdir
    rt.plot_staging = str(
        args.plot_staging
        if args.plot_staging is not None
        else getenv("Phasis_PLOT_STAGING", "auto")
    ).strip().lower()
    rt.legacy_classification = bool(args.legacy_classification)
    rt.classification_overrides = (
        os.path.abspath(os.path.expanduser(args.classification_overrides))
        if args.classification_overrides
        else None
    )
    rt.locus_plot_mode = str(args.locus_plot_mode or "clean").strip().lower()
    rt.compress_intermediates = bool(getattr(args, "compress_intermediates", True))
    rt.locus_plots = bool(getattr(args, "locus_plots", True))

    # store optional flags too
    rt.cleanup = args.cleanup
    rt.cleanup_all = getattr(args, "cleanup_all", False)
    rt.run_dir = os.path.abspath(os.getcwd())
    rt.memFile = os.path.join(rt.run_dir, "phasis.mem")


def main(argv: Optional[List[str]] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    parser = build_parser()
    if not argv:
        parser.print_help()
        return 0

    args = parser.parse_args(argv)

    if _cleanup_requested(args):
        _validate_cleanup_only_argv(argv)
        return _run_cleanup_mode(args)

    configure_runtime(args)

    if args.evidence_mode == "combined":
        return _run_combined(argv, args)

    # Dependencies should be checked only in the real run path.
    # This follows runtime configuration so the validated samtools path is
    # retained in the snapshot used by downstream worker processes.
    require_dependencies()

    # MUST be before any multiprocessing pool creation
    import phasis.runtime as rt
    rt.save_snapshot()

    # IMPORTANT for macOS + multiprocessing + matplotlib:
    # set this BEFORE importing anything that might import matplotlib.
    os.environ.setdefault("MPLBACKEND", "Agg")

    # Run the pipeline orchestrator directly.
    return run_pipeline()


def _strip_combined_options(argv: List[str]) -> List[str]:
    out: List[str] = []
    skip = False
    for token in argv:
        if skip:
            skip = False
            continue
        name = token.split("=", 1)[0]
        if name in _COMBINED_FLAGS:
            continue
        if name in _COMBINED_OPTIONS_WITH_VALUE:
            skip = "=" not in token
            continue
        out.append(token)
    return out


def _run_combined(argv: List[str], args: argparse.Namespace) -> int:
    """Run per-library then pooled evidence in this run directory and combine them."""
    import subprocess

    from . import stage_timer
    from .pooled_evidence import combine_evidence

    require_dependencies()
    outdir = rt.outdir
    individual_dir = f"{outdir}_individual"
    pooled_dir = f"{outdir}_pooled"
    base = _strip_combined_options(list(argv))
    passes = (
        ("individual", individual_dir, ["--evidence_mode", "individual"]),
        ("pooled", pooled_dir, ["--evidence_mode", "pooled"]),
    )
    for label, directory, extra in passes:
        print(f"\n######  Combined evidence: {label} pass -> {directory}  ######", flush=True)
        command = [sys.executable, "-m", "phasis.cli", *base, *extra, "--outdir", directory]
        code = subprocess.call(command)
        if code != 0:
            print(f"[ERROR] The {label} pass failed with exit code {code}.")
            return code

    print("\n######  Combined evidence: per-library and pooled loci  ######", flush=True)
    stage_timer.open_run_log()
    with stage_timer.stage("Combined evidence"):
        result = combine_evidence(
            individual_dir,
            pooled_dir,
            outdir,
            run_dir=rt.run_dir,
            cutoff=args.pooled_strict_howell_cutoff,
            fdr=float(args.pooled_fdr),
            floor=float(args.min_Howell_score),
            cores=max(1, int(args.cores) if int(args.cores) > 0 else (os.cpu_count() or 1)),
            percentile=float(args.pooled_reference_percentile),
            min_libraries=int(args.pooled_reference_min_libraries),
            n_libraries=len({os.path.abspath(str(x)) for x in (args.libs or [])}),
            exact_cutoff=args.pooled_exact_howell_cutoff,
            max_length=args.pooled_max_length,
        )
    s = result.summary
    print(
        f"  - Per-library loci: {s['individual_loci']}; pooled loci: {s['pooled_loci']} "
        f"({s['anchors']} also found per library, {s['pooled_only_loci']} pooled-only)."
    )
    print(
        f"  - Reference loci (also called in at least {s['reference_min_libraries']} libraries): "
        f"{s['reference_loci']}."
    )
    print(f"  - Strict Howell cut-off for pooled-only loci: {s['strict_cutoff']} ({s['cutoff_source']}).")
    print(f"  - Exact Howell cut-off for pooled-only loci: {s['exact_cutoff']} ({s['exact_cutoff_source']}).")
    print(f"  - Maximum length of pooled-only loci: {s['max_length']} nt ({s['max_length_source']}).")
    print(
        f"  - Pooled-only loci kept: {s['pooled_only_kept']}; PHAS-like: {s['pooled_only_phas_like']} "
        f"(below the strict cut-off: {s['pooled_only_failing_strict']}; below the exact cut-off: "
        f"{s['pooled_only_failing_exact']}; longer than the maximum: {s['pooled_only_failing_length']}); "
        f"reference loci at or above the strict cut-off: {s['reference_at_or_above_cutoff']}; "
        f"all anchors: {s['anchors_at_or_above_cutoff']}."
    )
    print(f"  - Combined loci: {s['combined_loci']}. Results: {outdir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
