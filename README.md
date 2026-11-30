# Predicting the alternative conformation of a known protein structure based on the distogram of AlphaFold2

This repository extracts alternative residue-distance signals from
AlphaFold2 distograms and uses them as restraints for modeling alternative
protein conformations with PyRosetta.

The included example uses adenylate kinase (apo: 4AKE chain B; holo: 2ECK
chain B).

## Requirements

The workflow was tested in a Conda environment with the
following software versions:

| Software | Version |
| --- | --- |
| Python | 3.10.15 |
| PyRosetta | 2024.42+release.3366cf78a3 |
| NumPy | 2.1.3 |
| pandas | 2.2.3 |
| SciPy | 1.15.3 |
| gemmi | 0.7.5 |
| Biopython | 1.88 |
| tmtools | 0.3.0 |

Install PyRosetta according to the
[official download instructions](https://www.pyrosetta.org/downloads).
Install the remaining Python packages with your environment manager, for
example:

```bash
python -m pip install numpy==2.1.3 pandas==2.2.3 scipy==1.15.3 gemmi==0.7.5 biopython==1.88 tmtools==0.3.0
```

Run all commands from the repository root so that the relative input and
output paths resolve correctly.

## Project layout

```text
AF2_DM/     AlphaFold2 prediction files
pdb/        Input protein structures
fasta/      Input sequence files
distfile/   Step 1 output files
data/       Scoring weights and modeling parameters
results/    Step 2 output models
docs/       Documentation figures
AFzero/     Multi-system input predictions and sequences
AFzero_runs/  Generated per-system/per-rank workflow outputs
```

### Code organization

- `Step1-AlternativeSignalsAnalysis.py` contains reusable configuration and
  result data classes, distogram loading, signal analysis, and output writing.
- `Step2-Modeling.py` provides the typed modeling pipeline and automatically
  parallelizes independent Rosetta jobs.
- `arguments_AF2.py` defines the Step 2 command-line interface.
- `dij_magH_noroll_Utils_cycle_ros_dist_npy.py` contains Rosetta restraint
  generation and application utilities.
- `run_afzero_pipeline.py` prepares and runs the multi-system, multi-rank
  AFzero workflow.

Both main scripts expose a `main()` function and can also be imported without
starting an analysis as a side effect.

## Step 1: Extract alternative signals

1. Place the AlphaFold2 prediction files in `AF2_DM/`. The included example
   was generated with
   [ColabFold](https://colab.research.google.com/github/sokrypton/ColabFold/blob/main/AlphaFold2.ipynb).
2. Place the known protein structure in `pdb/`. CIF format is recommended.
3. Run `Step1-AlternativeSignalsAnalysis.py` from the repository root:

```bash
python Step1-AlternativeSignalsAnalysis.py \
  2ECK B \
  AK_rec0_msaAll_27f14_all_rank_005_alphafold2_ptm_model_2_seed_000.pickle \
  0 0
```

Arguments:

1. PDB ID used to locate the input structure and name the output, for example
   `2ECK`.
2. Protein chain ID, for example `B`.
3. AlphaFold2 `.pickle` file containing the predicted distance map. The file
   must be located in `AF2_DM/`.
4. Optional: number of missing residues at the beginning of the structure
   relative to the prediction sequence. Defaults to `0`.
5. Optional: number of missing residues at the end of the structure relative
   to the prediction sequence. Defaults to `0`.

Run `python Step1-AlternativeSignalsAnalysis.py -h` for the built-in help.

The script writes the following files to `distfile/`:

| Output | Description |
| --- | --- |
| `alt-<PDB>_alternative_signals.csv` | Identified alternative residue pairs and signal statistics |
| `alt-<PDB>_altDM.npy` | Alternative distance map |
| `alt-<PDB>_flag.npy` | Residue-pair indices carrying alternative signals |
| `Comentropy_alt-<PDB>.npy` | Information content for the predicted distance map |
| `p-parameters.txt` | Signal parameters consumed by Step 2 |

## Step 2: Model alternative conformations

Step 2 requires the files produced by Step 1. Prepare a clean input PDB file
whose sequence matches the FASTA file; remove ligands or ions if they are not
part of the modeling system.

Run the example conversion from the holo state to the apo state:

```bash
python Step2-Modeling.py ./fasta/AK.fasta ./results/alt-2ECK_n
```

The first argument is the input FASTA file, and the second is the output PDB
filename prefix. Predicted models are written to `results/` using names such
as `alt-2ECK_n1_U0.02.pdb`. A representative set of sampled models is included
in the repository.

Independent `(ncycle, U)` combinations run in parallel by default. The
automatic worker count is limited by available CPUs, available memory
(approximately 2 GiB per worker), and the number of requested models. Set
`-j 1` to disable parallelism or `-j N` to select a fixed worker count.

Useful options:

```text
-pd FLOAT          Minimum distance-restraint probability
-m {0,1,2}         Restraint-application schedule
-w PATH            Directory for temporary files
-n INT             Number of minimization steps
-j, --jobs INT     Parallel worker processes; 0 selects automatically
--seed INT         Base random seed; each model receives a derived seed
--ncycles LIST     Comma-separated ncycle values instead of the default sweep
--u-values LIST    Comma-separated U values instead of the default sweep
--orient           Enable orientation restraints
--no-orient        Disable orientation restraints
--fastrelax        Enable FastRelax refinement (default)
--no-fastrelax     Disable FastRelax refinement
```

Run `python Step2-Modeling.py -h` for the complete command-line reference.
Modeling parameters and Rosetta scoring weights are stored in `data/`.

## AFzero multi-rank workflow

> https://zenodo.org/records/24673061

`AFzero/meta.csv` describes the systems. Every system directory contains its
FASTA sequence and five AlphaFold2 ranks produced by LocalColabFold at
recycle 0 without templates.

For each rank, the workflow uses:

1. The rank's `*_unrelaxed_rank_NNN_*.pdb.gz` as the initial conformation.
2. The matching `*_all_rank_NNN_*.pickle` as the alternative-signal source.
3. Step 1 to generate rank-specific distance restraints.
4. Step 2 to build the Rosetta models for that rank.

The launcher validates that the PDB and pickle describe the same AF2 sample,
that the PDB contains one chain, and that its Cα count matches the FASTA
sequence length.

Preview the current production run without executing models:

```bash
python run_afzero_pipeline.py plan \
  --systems O76728,Q7DAU8,Q9X6R4,Q18A65,PF0708 \
  --model-ranks 5 \
  --rank-jobs 1 --rosetta-jobs 10 \
  --output-dir ./AFzero_runs
```

Start the same production configuration:

```bash
python run_afzero_pipeline.py run \
  --systems O76728,Q7DAU8,Q9X6R4,Q18A65,PF0708 \
  --model-ranks 5 \
  --rank-jobs 1 --rosetta-jobs 10 \
  --output-dir ./AFzero_runs
```

This run performs the full Step 2 sweep (`ncycle=1–10`, `U=0.02–2.0`),
producing 150 models for rank005 in each of the five systems, for 750 Rosetta
models total. Rank jobs are processed from shortest to longest sequence.
Only one rank batch runs at a time, with at most 10 Rosetta workers.

`--ranks` defines the ranks included in TM-score initial-model analysis.
`--model-ranks` is a subset of `--ranks` and controls which ranks actually run
through Rosetta. If `--model-ranks` is omitted, all selected ranks are
modeled. With `--model-ranks 5`, each system still reports initial scores for
ranks 1–5, while final Rosetta scores are produced only for rank 5 unless
final models from other ranks already exist.

`--rank-jobs` controls how many complete rank batches run concurrently.
`--rosetta-jobs` controls the workers used inside each batch; `0` selects
automatically. Keep `rank-jobs × rosetta-jobs` within the available CPU and
memory budget.

Outputs are written to `AFzero_runs/`:

```text
AFzero_runs/
  manifest.csv
  status.csv
  <system>/
    tm_scores.csv
    rank_005/
      input/initial.pdb
      distfile/
      models/O76728_rank005_1_U0.02.pdb
      logs/step1.log
      logs/step2.log
    ...
```

The manifest records the exact PDB, pickle, target metadata, chain, sequence
length, seed, output directory, and Rosetta-modeling selection for every
rank. `status.csv` records
completed, skipped, and failed batches. Ranks for which Step 1 finds no
alternative signals are marked `skipped_no_signals` and Step 2 is not started.
These ranks receive a `NO_ALTERNATIVE_SIGNALS` marker and are skipped on
subsequent runs. Existing complete batches are also skipped; use `--force` to
rerun them.

### TM-score output

After model generation, the launcher calculates TM-scores for the initial AF2
rank model and every final Rosetta model against both reference structures
from `meta.csv` (`pdbid_1/pdbid_2` and their chain IDs). Scores are computed
directly with `tmtools.tm_align`, using the reference chain for normalization.

Each system has its own `tm_scores.csv`. It contains one row for each rank's
`initial` AF2 model and one row for every `final` Rosetta model. Each row
records the TM-score, aligned residue count, target length, and the closer
reference for both targets. No global table or distribution summary file is
generated.

Recompute TM-score statistics for existing models without rerunning Rosetta:

```bash
python run_afzero_pipeline.py score
```

Missing reference structures are reported in the `status` column; available
targets are still scored normally.

## Structural transition

![Holo-to-apo structural transition](docs/conformational_transition.png)

The figure summarizes the structural transition from the included holo
structure (2ECK) to the target apo structure (4AKE). Each circle represents
one model in `results/`; the arrow connects the initial 2ECK structure to the
mean of the result models.

The metrics use all 214 matched chain-B Cα atoms after global superposition.
For reference, the initial 2ECK-to-4AKE comparison gives a Cα RMSD of 6.95 Å.

For details about the modeling process, refer to the "Materials and Methods:
Model Building and Assessment" section of the associated paper.

## Author

Jiaxuan Li
