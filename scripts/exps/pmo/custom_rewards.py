# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

try:
    from rdkit import Chem
except ModuleNotFoundError:  # pragma: no cover - fallback for lightweight test environments
    Chem = None


def _fallback_atom_counts(smiles: str) -> tuple[int, int]:
    carbon_count = 0
    nitrogen_count = 0
    idx = 0
    while idx < len(smiles):
        char = smiles[idx]
        nxt = smiles[idx + 1] if idx + 1 < len(smiles) else ''

        if char == 'C' and nxt != 'l':
            carbon_count += 1
        elif char == 'N':
            nitrogen_count += 1

        idx += 1

    return carbon_count, nitrogen_count


def nitrogen_carbon_ratio(smiles: str) -> float:
    """Reward molecules with more nitrogens per carbon atom.

    Returns 0.0 for invalid molecules or molecules without carbon atoms.
    """
    if not smiles:
        return 0.0

    if Chem is None:
        carbon_count, nitrogen_count = _fallback_atom_counts(smiles)
    else:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return 0.0

        carbon_count = 0
        nitrogen_count = 0
        for atom in mol.GetAtoms():
            atomic_num = atom.GetAtomicNum()
            if atomic_num == 6:
                carbon_count += 1
            elif atomic_num == 7:
                nitrogen_count += 1

    if carbon_count == 0:
        return 0.0

    return nitrogen_count / carbon_count


class NitrogenCarbonRatioOracle:
    """Minimal oracle interface compatible with PMO optimizers.

    Mirrors the behavior expected by ``BaseOptimizer.optimize`` (``name``)
    and ``Oracle.assign_evaluator``/``score_smi`` (callable evaluator).
    """

    def __init__(self):
        self.name = "nitrogen_carbon_ratio"

    def __call__(self, smiles):
        if isinstance(smiles, list):
            return [nitrogen_carbon_ratio(smi) for smi in smiles]
        return nitrogen_carbon_ratio(smiles)


def per_round_average(scores: list[float], round_size: int) -> list[float]:
    """Compute average reward for each contiguous round."""
    if round_size <= 0:
        raise ValueError("round_size must be > 0")
    if not scores:
        return []

    return [
        sum(scores[idx: idx + round_size]) / len(scores[idx: idx + round_size])
        for idx in range(0, len(scores), round_size)
    ]
