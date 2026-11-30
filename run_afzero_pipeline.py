#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
STEP1_SCRIPT = PROJECT_ROOT / "Step1-AlternativeSignalsAnalysis.py"
STEP2_SCRIPT = PROJECT_ROOT / "Step2-Modeling.py"
DEFAULT_NCYCLES = "1,2,3,4,5,6,7,8,9,10"
DEFAULT_U_VALUES = "0.02,0.04,0.06,0.08,0.1,0.2,0.4,0.6,0.8,1.0,1.2,1.4,1.6,1.8,2.0"
STEP1_NO_SIGNALS_EXIT_CODE = 3


@dataclass(frozen=True, slots=True)
class RankJob:
    label: str
    system: str
    target_1: str
    target_2: str
    target_chain_1: str
    target_chain_2: str
    rank: int
    chain: str
    sequence_length: int
    pdb_gz: Path
    pickle_path: Path
    fasta_path: Path
    run_dir: Path
    input_pdb: Path
    distfile_dir: Path
    model_dir: Path
    log_dir: Path
    seed: int

    @property
    def task_id(self) -> str:
        return f"{self.system}_rank{self.rank:03d}"

    @property
    def model_prefix(self) -> Path:
        return self.model_dir / f"{self.task_id}_"


@dataclass(frozen=True, slots=True)
class JobOutcome:
    task_id: str
    status: str
    elapsed: float
    detail: str = ""


def parse_csv_values(raw: str, converter, name: str):
    values = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(converter(item))
        except ValueError as error:
            raise ValueError(f"Invalid {name} value: {item}") from error
    if not values:
        raise ValueError(f"{name} must contain at least one value")
    return list(dict.fromkeys(values))


def read_fasta_length(path: Path) -> int:
    with path.open() as handle:
        return sum(len(line.strip()) for line in handle if not line.startswith(">"))


def inspect_af2_pdb(path: Path) -> tuple[str, int]:
    chains = set()
    ca_count = 0
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            chain = line[21].strip() or "_"
            chains.add(chain)
            if line[12:16].strip() == "CA":
                ca_count += 1

    if len(chains) != 1:
        raise ValueError(f"Expected one chain in {path}, found: {sorted(chains)}")
    return chains.pop(), ca_count


def discover_rank_inputs(system_dir: Path, rank: int) -> tuple[Path, Path]:
    pdb_pattern = f"*_unrelaxed_rank_{rank:03d}_*.pdb.gz"
    pickle_pattern = f"*_all_rank_{rank:03d}_*.pickle"
    pdb_matches = sorted((system_dir / "AF2_DM").glob(pdb_pattern))
    pickle_matches = sorted((system_dir / "AF2_DM").glob(pickle_pattern))

    if len(pdb_matches) != 1 or len(pickle_matches) != 1:
        raise FileNotFoundError(
            f"{system_dir.name} rank {rank:03d}: expected one PDB and one "
            f"pickle, found {len(pdb_matches)} and {len(pickle_matches)}"
        )

    pdb_path = pdb_matches[0]
    pickle_path = pickle_matches[0]
    pdb_suffix = pdb_path.name.split(f"_unrelaxed_rank_{rank:03d}_", 1)[1]
    pickle_suffix = pickle_path.name.split(f"_all_rank_{rank:03d}_", 1)[1]
    pdb_suffix = pdb_suffix.removesuffix(".pdb.gz")
    pickle_suffix = pickle_suffix.removesuffix(".pickle")
    if pdb_suffix != pickle_suffix:
        raise ValueError(
            f"{system_dir.name} rank {rank:03d} files do not describe the "
            f"same AF2 sample: {pdb_path.name} vs {pickle_path.name}"
        )
    return pdb_path, pickle_path


def read_meta(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "label",
        "Target",
        "pdbid_1",
        "pdbid_2",
        "chainid_1",
        "chainid_2",
    }
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Missing required columns in {path}: {required}")
    return rows


def build_jobs(
    *,
    meta_path: Path,
    output_root: Path,
    systems: set[str] | None,
    ranks: list[int],
    base_seed: int,
) -> list[RankJob]:
    jobs = []
    for system_index, row in enumerate(read_meta(meta_path)):
        system = row["Target"]
        if systems is not None and system not in systems:
            continue

        system_dir = meta_path.parent / system
        if not system_dir.is_dir():
            raise FileNotFoundError(f"System directory not found: {system_dir}")

        fasta_path = system_dir / "fasta/seq.fasta"
        sequence_length = read_fasta_length(fasta_path)
        for rank in ranks:
            pdb_gz, pickle_path = discover_rank_inputs(system_dir, rank)
            chain, pdb_length = inspect_af2_pdb(pdb_gz)
            if pdb_length != sequence_length:
                raise ValueError(
                    f"{system} rank {rank:03d}: FASTA length {sequence_length} "
                    f"does not match PDB CA count {pdb_length}"
                )

            run_dir = output_root / system / f"rank_{rank:03d}"
            jobs.append(
                RankJob(
                    label=row["label"],
                    system=system,
                    target_1=row["pdbid_1"],
                    target_2=row["pdbid_2"],
                    target_chain_1=row["chainid_1"],
                    target_chain_2=row["chainid_2"],
                    rank=rank,
                    chain=chain,
                    sequence_length=sequence_length,
                    pdb_gz=pdb_gz,
                    pickle_path=pickle_path,
                    fasta_path=fasta_path,
                    run_dir=run_dir,
                    input_pdb=run_dir / "input/initial.pdb",
                    distfile_dir=run_dir / "distfile",
                    model_dir=run_dir / "models",
                    log_dir=run_dir / "logs",
                    seed=base_seed + system_index * 100_000 + rank * 1_000,
                )
            )
    return sorted(
        jobs,
        key=lambda job: (job.sequence_length, job.system, job.rank),
    )


def expected_models(
    job: RankJob,
    ncycles: list[int],
    u_values: list[float],
) -> list[Path]:
    return [
        job.model_dir / f"{job.task_id}_{ncycle}_U{u}.pdb"
        for ncycle in ncycles
        for u in u_values
    ]


def stage_initial_pdb(job: RankJob, force: bool) -> None:
    if job.input_pdb.is_file() and not force:
        return
    job.input_pdb.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(job.pdb_gz, "rt") as source:
        job.input_pdb.write_text(source.read(), encoding="utf-8")


def run_logged(
    command: list[str],
    log_path: Path,
    allowed_return_codes: tuple[int, ...] = (0,),
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        log.write("$ " + shlex.join(command) + "\n")
        log.flush()
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        )
    if result.returncode not in allowed_return_codes:
        raise RuntimeError(
            f"Command failed with exit code {result.returncode}: {shlex.join(command)}"
        )
    return result.returncode


def step1_command(job: RankJob) -> list[str]:
    return [
        sys.executable,
        str(STEP1_SCRIPT),
        job.task_id,
        job.chain,
        job.pickle_path.name,
        "--pdb-file",
        str(job.input_pdb),
        "--af2-file",
        str(job.pickle_path),
        "--output-dir",
        str(job.distfile_dir),
        "--signal-name",
        f"alt-{job.task_id}",
    ]


def step2_command(
    job: RankJob,
    *,
    ncycles: list[int],
    u_values: list[float],
    steps: int,
    rosetta_jobs: int,
    fastrelax: bool,
) -> list[str]:
    command = [
        sys.executable,
        str(STEP2_SCRIPT),
        str(job.fasta_path),
        str(job.model_prefix),
        "--pdb-file",
        str(job.input_pdb),
        "--distfile-dir",
        str(job.distfile_dir),
        "--ncycles",
        ",".join(str(value) for value in ncycles),
        "--u-values",
        ",".join(str(value) for value in u_values),
        "-n",
        str(steps),
        "--jobs",
        str(rosetta_jobs),
        "--seed",
        str(job.seed),
        "--no-orient",
    ]
    command.append("--fastrelax" if fastrelax else "--no-fastrelax")
    return command


def run_job(
    job: RankJob,
    *,
    ncycles: list[int],
    u_values: list[float],
    steps: int,
    rosetta_jobs: int,
    fastrelax: bool,
    force: bool,
    dry_run: bool,
) -> JobOutcome:
    started = time.monotonic()
    models = expected_models(job, ncycles, u_values)
    no_signal_marker = job.run_dir / "NO_ALTERNATIVE_SIGNALS"
    if no_signal_marker.is_file() and not force:
        return JobOutcome(
            job.task_id,
            "skipped_no_signals",
            0.0,
            "previous Step 1 run found no alternative signals",
        )
    if all(path.is_file() for path in models) and not force:
        return JobOutcome(job.task_id, "skipped", 0.0, "all models exist")

    first_command = step1_command(job)
    second_command = step2_command(
        job,
        ncycles=ncycles,
        u_values=u_values,
        steps=steps,
        rosetta_jobs=rosetta_jobs,
        fastrelax=fastrelax,
    )
    if dry_run:
        print(f"[plan] {job.task_id}")
        print("  " + shlex.join(first_command))
        print("  " + shlex.join(second_command))
        return JobOutcome(job.task_id, "planned", 0.0)

    for directory in (
        job.input_pdb.parent,
        job.distfile_dir,
        job.model_dir,
        job.log_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    stage_initial_pdb(job, force=force)

    step1_outputs = [
        job.distfile_dir / "p-parameters.txt",
        job.distfile_dir / f"alt-{job.task_id}_altDM.npy",
        job.distfile_dir / f"alt-{job.task_id}_flag.npy",
        job.distfile_dir / f"Comentropy_alt-{job.task_id}.npy",
        job.distfile_dir / f"alt-{job.task_id}_alternative_signals.csv",
    ]
    if force or not all(path.is_file() for path in step1_outputs):
        return_code = run_logged(
            first_command,
            job.log_dir / "step1.log",
            allowed_return_codes=(0, STEP1_NO_SIGNALS_EXIT_CODE),
        )
        if return_code == STEP1_NO_SIGNALS_EXIT_CODE:
            no_signal_marker.write_text(
                "Step 1 found no alternative signals for this rank.\n",
                encoding="utf-8",
            )
            elapsed = time.monotonic() - started
            return JobOutcome(
                job.task_id,
                "skipped_no_signals",
                elapsed,
                "Step 1 found no alternative signals",
            )
    no_signal_marker.unlink(missing_ok=True)

    run_logged(second_command, job.log_dir / "step2.log")
    elapsed = time.monotonic() - started
    return JobOutcome(job.task_id, "completed", elapsed)


def write_manifest(
    path: Path,
    jobs: list[RankJob],
    model_ranks: set[int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "task_id",
                "label",
                "system",
                "rank",
                "selected_for_modeling",
                "chain",
                "sequence_length",
                "target_1",
                "target_chain_1",
                "target_2",
                "target_chain_2",
                "initial_pdb",
                "distogram_pickle",
                "output_dir",
                "seed",
            ]
        )
        for job in jobs:
            writer.writerow(
                [
                    job.task_id,
                    job.label,
                    job.system,
                    job.rank,
                    job.rank in model_ranks,
                    job.chain,
                    job.sequence_length,
                    job.target_1,
                    job.target_chain_1,
                    job.target_2,
                    job.target_chain_2,
                    job.pdb_gz,
                    job.pickle_path,
                    job.run_dir,
                    job.seed,
                ]
            )


def write_status(path: Path, outcomes: list[JobOutcome]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task_id", "status", "elapsed_seconds", "detail"])
        for outcome in outcomes:
            writer.writerow(
                [
                    outcome.task_id,
                    outcome.status,
                    f"{outcome.elapsed:.1f}",
                    outcome.detail,
                ]
            )


def target_reference_candidates(job: RankJob, target_id: str) -> list[Path]:
    return sorted(
        (PROJECT_ROOT / "AFzero" / job.system / "pdb").glob(
            f"{target_id}.*.model_0.pdb"
        )
    )


def score_generated_models(
    jobs: list[RankJob],
    *,
    ncycles: list[int],
    u_values: list[float],
    output_root: Path,
) -> None:
    import tmtools
    from tmtools.io import get_residue_data, get_structure

    def read_chain(path: Path, chain_id: str):
        structure = get_structure(str(path))
        if chain_id not in structure[0]:
            available = sorted(chain.id for chain in structure[0])
            raise ValueError(
                f"Chain {chain_id!r} not found in {path}; available: {available}"
            )
        return get_residue_data(structure[0][chain_id])

    def score_row(
        job: RankJob,
        model_path: Path,
        stage: str,
        ncycle: int | str,
        u: float | str,
        target_data: dict[str, tuple[str, str, Path, object | None, str]],
    ) -> dict[str, object]:
        row: dict[str, object] = {
            "stage": stage,
            "task_id": job.task_id,
            "label": job.label,
            "system": job.system,
            "rank": job.rank,
            "ncycle": ncycle,
            "u": u,
            "model": model_path.name,
        }
        model_coords = None
        model_sequence = None
        scores = {}
        missing_targets = []
        for target_slot in ("target_1", "target_2"):
            target = target_data[target_slot]
            target_id, target_chain, _, target_coords, target_sequence = target
            row[f"{target_slot}_target_id"] = target_id
            row[f"{target_slot}_target_chain"] = target_chain
            if target_coords is None:
                missing_targets.append(target_slot)
                row[f"{target_slot}_tm_score"] = ""
                row[f"{target_slot}_aligned_residues"] = ""
                row[f"{target_slot}_target_length"] = ""
                continue
            if model_coords is None:
                model_coords, model_sequence = read_chain(model_path, job.chain)
            result = tmtools.tm_align(
                target_coords,
                model_coords,
                target_sequence,
                model_sequence,
            )
            score = float(result.tm_norm_chain1)
            scores[target_slot] = score
            row[f"{target_slot}_tm_score"] = score
            row[f"{target_slot}_aligned_residues"] = result.seqM.count(":")
            row[f"{target_slot}_target_length"] = len(target_sequence)

        row["closer_target"] = max(scores, key=scores.get) if len(scores) == 2 else ""
        row["status"] = (
            "ok" if not missing_targets else "missing_" + "_".join(missing_targets)
        )
        return row

    model_rows_by_system: dict[str, list[dict[str, object]]] = {}
    for job in jobs:
        job_rows = []
        stage_initial_pdb(job, force=False)
        target_data = {}
        for target_slot, target_id, target_chain in (
            ("target_1", job.target_1, job.target_chain_1),
            ("target_2", job.target_2, job.target_chain_2),
        ):
            target_coords = None
            target_sequence = ""
            candidates = target_reference_candidates(job, target_id)
            target_path = (
                candidates[0]
                if candidates
                else PROJECT_ROOT
                / "AFzero"
                / job.system
                / "pdb"
                / f"{target_id}.{target_chain}.model_0.pdb"
            )
            for candidate in candidates:
                try:
                    target_coords, target_sequence = read_chain(
                        candidate,
                        target_chain,
                    )
                except ValueError:
                    continue
                target_path = candidate
                break
            if target_coords is not None:
                target_data[target_slot] = (
                    target_id,
                    target_chain,
                    target_path,
                    target_coords,
                    target_sequence,
                )
            else:
                target_data[target_slot] = (
                    target_id,
                    target_chain,
                    target_path,
                    None,
                    target_sequence,
                )

        job_rows.append(
            score_row(
                job,
                job.input_pdb,
                "initial",
                "",
                "",
                target_data,
            )
        )
        for ncycle in ncycles:
            for u in u_values:
                model_path = job.model_dir / f"{job.task_id}_{ncycle}_U{u}.pdb"
                if model_path.is_file():
                    job_rows.append(
                        score_row(
                            job,
                            model_path,
                            "final",
                            ncycle,
                            u,
                            target_data,
                        )
                    )
        model_rows_by_system.setdefault(job.system, []).extend(job_rows)

    model_fields = [
        "stage",
        "task_id",
        "label",
        "system",
        "rank",
        "ncycle",
        "u",
        "model",
        "target_1_target_id",
        "target_1_target_chain",
        "target_1_tm_score",
        "target_1_aligned_residues",
        "target_1_target_length",
        "target_2_target_id",
        "target_2_target_chain",
        "target_2_tm_score",
        "target_2_aligned_residues",
        "target_2_target_length",
        "closer_target",
        "status",
    ]
    for system, rows in sorted(model_rows_by_system.items()):
        model_csv = output_root / system / "tm_scores.csv"
        model_csv.parent.mkdir(parents=True, exist_ok=True)
        with model_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=model_fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"TM-score table: {model_csv} ({len(rows)} rows)")

    for stale_name in ("tm_scores.csv", "tm_score_distribution.csv"):
        (output_root / stale_name).unlink(missing_ok=True)


def available_cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def validate_runtime(require_rosetta: bool = True) -> None:
    modules = ["Bio", "numpy", "tmtools"]
    if require_rosetta:
        modules.extend(["gemmi", "pandas", "pyrosetta", "scipy"])
    imports = "import " + ", ".join(modules)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            imports,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Run this workflow inside the PyRosetta environment, for example "
            "`conda run -n pyrosetta python run_afzero_pipeline.py run`."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the AFzero system/rank Rosetta workflow"
    )
    parser.add_argument("command", choices=("plan", "run", "score"))
    parser.add_argument(
        "--meta",
        type=Path,
        default=PROJECT_ROOT / "AFzero/meta.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "AFzero_runs",
    )
    parser.add_argument(
        "--systems",
        type=str,
        default="",
        help="comma-separated Target IDs; empty selects all systems",
    )
    parser.add_argument(
        "--ranks",
        type=str,
        default="1,2,3,4,5",
        help="ranks included in TM-score initial-model analysis",
    )
    parser.add_argument(
        "--model-ranks",
        type=str,
        default=None,
        help=(
            "comma-separated ranks to run through Rosetta modeling; "
            "defaults to all ranks selected by --ranks"
        ),
    )
    parser.add_argument(
        "--ncycles",
        type=str,
        default=DEFAULT_NCYCLES,
        help="comma-separated Rosetta cycle counts",
    )
    parser.add_argument(
        "--u-values",
        type=str,
        default=DEFAULT_U_VALUES,
        help="comma-separated restraint weights",
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument(
        "--rank-jobs",
        type=int,
        default=1,
        help="number of system/rank jobs to execute concurrently",
    )
    parser.add_argument(
        "--rosetta-jobs",
        type=int,
        default=0,
        help="workers per rank; 0 selects automatically",
    )
    parser.add_argument("--seed", type=int, default=20241011)
    parser.add_argument(
        "--no-fastrelax",
        action="store_true",
        help="disable FastRelax refinement",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="rerun Step 1 and existing models",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print commands without running them",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.rank_jobs < 1:
        raise ValueError("--rank-jobs must be positive")
    if args.steps < 1:
        raise ValueError("--steps must be positive")

    ranks = parse_csv_values(args.ranks, int, "--ranks")
    if any(rank < 1 for rank in ranks):
        raise ValueError("--ranks values must be positive")
    model_ranks = (
        parse_csv_values(args.model_ranks, int, "--model-ranks")
        if args.model_ranks
        else ranks
    )
    if any(rank < 1 for rank in model_ranks):
        raise ValueError("--model-ranks values must be positive")
    unknown_model_ranks = sorted(set(model_ranks) - set(ranks))
    if unknown_model_ranks:
        raise ValueError(
            "--model-ranks must be a subset of --ranks; unknown ranks: "
            f"{unknown_model_ranks}"
        )
    ncycles = parse_csv_values(args.ncycles, int, "--ncycles")
    if any(cycle < 1 for cycle in ncycles):
        raise ValueError("--ncycles values must be positive")
    u_values = parse_csv_values(args.u_values, float, "--u-values")
    if any(value <= 0 for value in u_values):
        raise ValueError("--u-values values must be positive")

    selected_systems = {
        item.strip() for item in args.systems.split(",") if item.strip()
    } or None
    output_root = args.output_dir.resolve()
    all_jobs = build_jobs(
        meta_path=args.meta.resolve(),
        output_root=output_root,
        systems=selected_systems,
        ranks=ranks,
        base_seed=args.seed,
    )
    if not all_jobs:
        raise ValueError("No matching AFzero jobs were found")
    selected_model_ranks = set(model_ranks)
    modeling_jobs = [job for job in all_jobs if job.rank in selected_model_ranks]

    manifest = output_root / "manifest.csv"
    write_manifest(manifest, all_jobs, selected_model_ranks)
    effective_rosetta_jobs = args.rosetta_jobs
    if effective_rosetta_jobs == 0 and args.rank_jobs > 1:
        effective_rosetta_jobs = max(1, available_cpu_count() // args.rank_jobs)

    expected_count = len(expected_models(modeling_jobs[0], ncycles, u_values))
    print(
        f"{len(modeling_jobs)}/{len(all_jobs)} rank jobs selected for modeling, "
        f"{expected_count} models each, {len(modeling_jobs) * expected_count} total"
    )
    print(f"Manifest: {manifest}")
    print(
        f"Concurrency: {args.rank_jobs} rank job(s), "
        f"{effective_rosetta_jobs or 'auto'} Rosetta worker(s) each"
    )

    if args.command == "plan":
        for job in all_jobs:
            modelling_marker = (
                "model" if job.rank in selected_model_ranks else "score-only"
            )
            print(
                f"{job.task_id}: chain={job.chain}, length={job.sequence_length}, "
                f"rank={job.rank}, mode={modelling_marker}, seed={job.seed}"
            )
        return

    if not args.dry_run:
        validate_runtime(require_rosetta=args.command == "run")

    if args.command == "score":
        score_generated_models(
            all_jobs,
            ncycles=ncycles,
            u_values=u_values,
            output_root=output_root,
        )
        return

    outcomes = []
    failures = []
    if args.rank_jobs == 1:
        for job in modeling_jobs:
            try:
                outcome = run_job(
                    job,
                    ncycles=ncycles,
                    u_values=u_values,
                    steps=args.steps,
                    rosetta_jobs=effective_rosetta_jobs,
                    fastrelax=not args.no_fastrelax,
                    force=args.force,
                    dry_run=args.dry_run,
                )
                outcomes.append(outcome)
                print(f"[{outcome.status}] {outcome.task_id} {outcome.detail}")
            except Exception as error:
                failures.append((job.task_id, str(error)))
                print(f"[failed] {job.task_id}: {error}", file=sys.stderr)
    else:
        with ThreadPoolExecutor(max_workers=args.rank_jobs) as executor:
            futures = {
                executor.submit(
                    run_job,
                    job,
                    ncycles=ncycles,
                    u_values=u_values,
                    steps=args.steps,
                    rosetta_jobs=effective_rosetta_jobs,
                    fastrelax=not args.no_fastrelax,
                    force=args.force,
                    dry_run=args.dry_run,
                ): job
                for job in modeling_jobs
            }
            for future in as_completed(futures):
                job = futures[future]
                try:
                    outcome = future.result()
                    outcomes.append(outcome)
                    print(f"[{outcome.status}] {outcome.task_id} {outcome.detail}")
                except Exception as error:
                    failures.append((job.task_id, str(error)))
                    print(f"[failed] {job.task_id}: {error}", file=sys.stderr)

    for outcome in outcomes:
        print(
            f"{outcome.task_id}\t{outcome.status}\t"
            f"{outcome.elapsed:.1f}\t{outcome.detail}"
        )
    status_rows = outcomes + [
        JobOutcome(task_id, "failed", 0.0, error) for task_id, error in failures
    ]
    write_status(output_root / "status.csv", status_rows)
    if not args.dry_run:
        score_generated_models(
            all_jobs,
            ncycles=ncycles,
            u_values=u_values,
            output_root=output_root,
        )
    if failures:
        print("Failed rank jobs:", file=sys.stderr)
        for task_id, error in failures:
            print(f"  {task_id}: {error}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
