from __future__ import annotations

import argparse
from typing import Any


def get_args(params: dict[str, Any]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("FASTA", type=str, help="input sequence")
    # parser.add_argument("NPZ", type=str, help="npz file of saved distance...")
    parser.add_argument("OUT", type=str, help="output model (in PDB format)")
    parser.add_argument(
        "-pd",
        type=float,
        dest="pcut",
        default=params["PCUT"],
        help="min probability of distance restraints",
    )
    parser.add_argument(
        "-m",
        type=int,
        dest="mode",
        default=2,
        choices=[0, 1, 2],
        help="0: sh+m+l, 1: (sh+m)+l, 2: (sh+m+l)",
    )
    parser.add_argument(
        "-w",
        type=str,
        dest="wdir",
        default=params["WDIR"],
        help="folder to store temp files",
    )
    parser.add_argument(
        "--pdb-file",
        type=str,
        default=None,
        help="initial PDB file; defaults to pdb/<PDBid>.pdb",
    )
    parser.add_argument(
        "--distfile-dir",
        type=str,
        default=None,
        help="Step 1 output directory; defaults to ./distfile",
    )
    parser.add_argument(
        "-n", type=int, dest="steps", default=1000, help="number of minimization steps"
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=0,
        help=(
            "number of parallel worker processes; "
            "0 selects automatically from available CPUs and memory"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20241011,
        help="base random seed; each model receives a distinct derived seed",
    )
    parser.add_argument(
        "--ncycles",
        type=str,
        default=None,
        help="comma-separated ncycle values; default uses the built-in sweep",
    )
    parser.add_argument(
        "--u-values",
        type=str,
        default=None,
        help="comma-separated restraint weights U; default uses the built-in sweep",
    )
    parser.add_argument(
        "--orient", dest="use_orient", action="store_true", help="use orientations"
    )
    parser.add_argument("--no-orient", dest="use_orient", action="store_false")
    parser.add_argument(
        "--fastrelax", dest="fastrelax", action="store_true", help="perform FastRelax"
    )
    parser.add_argument("--no-fastrelax", dest="fastrelax", action="store_false")
    # parser.set_defaults(use_orient=True)
    parser.set_defaults(use_orient=False)
    parser.set_defaults(fastrelax=True)

    args = parser.parse_args()

    params["PCUT"] = args.pcut
    params["USE_ORIENT"] = args.use_orient

    return args
