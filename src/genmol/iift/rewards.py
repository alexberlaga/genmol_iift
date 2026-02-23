# genmol/iift/rewards.py
from __future__ import annotations

from typing import Iterable, List, Optional, Callable, Dict, Any

from rdkit import Chem  # type: ignore

import pandas as pd

# ---------------------------
# Local (non-TDC) rewards
# ---------------------------
# ---------------------------
# FastSolv-backed rewards
# ---------------------------

def make_fastsolv_oracle(
    invalid_reward: float = -np.inf,
    solvent_smiles: str = "O",
    temperature_k: float = 310.15,
):
    """
    Return a callable oracle: List[str] -> List[float]
    Uses the Python API: from fastsolv import fastsolv
    """
    from fastsolv import fastsolv  # type: ignore

    def _oracle(smiles_list: List[str]) -> List[float]:
        out = [float(invalid_reward)] * len(smiles_list)

        valid_idx: List[int] = []
        valid_solutes: List[str] = []
        for i, s in enumerate(smiles_list):
            if s:
                valid_idx.append(i)
                valid_solutes.append(s)

        if not valid_idx:
            return out

        df = pd.DataFrame(
            {
                "solvent_smiles": [solvent_smiles] * len(valid_solutes),
                "solute_smiles": valid_solutes,
                "temperature": [float(temperature_k)] * len(valid_solutes),
            }
        )

        result = fastsolv(df)

        # Expect these columns per your demo / output
        if "predicted_logS" not in result.columns:
            return out

        preds = result["predicted_logS"].tolist()

        for j, i in enumerate(valid_idx):
            try:
                out[i] = float(preds[j])
            except Exception:
                out[i] = float(invalid_reward)

        return out

    return _oracle

def _fallback_atom_counts(smiles: str) -> tuple[int, int]:
    carbon_count = 0
    nitrogen_count = 0
    idx = 0
    while idx < len(smiles):
        char = smiles[idx]
        nxt = smiles[idx + 1] if idx + 1 < len(smiles) else ""

        if char == "C" and nxt != "l":
            carbon_count += 1
        elif char == "N":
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
            z = atom.GetAtomicNum()
            if z == 6:
                carbon_count += 1
            elif z == 7:
                nitrogen_count += 1

    if carbon_count == 0:
        return 0.0

    return float(nitrogen_count) / float(carbon_count)


LOCAL_REWARDS: Dict[str, Callable[[str], float]] = {
    "nitrogen_carbon_ratio": nitrogen_carbon_ratio,
}


# ---------------------------
# TDC Oracle-backed rewards
# ---------------------------

# Names you listed that should go through tdc.Oracle
TDC_ORACLE_REWARDS = {
    "albuterol_similarity",
    "amlodipine_mpo",
    "celecoxib_rediscovery",
    "deco_hop",
    "drd2",
    "fexofenadine_mpo",
    "gsk3b",
    "isomers_c7h8n2o2",
    "isomers_c9h10n2o2pf2cl",
    "jnk3",
    "median1",
    "median2",
    "mestranol_similarity",
    "osimertinib_mpo",
    "perindopril_mpo",
    "qed",
    "ranolazine_mpo",
    "scaffold_hop",
    "sitagliptin_mpo",
    "thiothixene_rediscovery",
    "troglitazone_rediscovery",
    "valsartan_smarts",
    "zaleplon_mpo",
}


def get_oracle(reward_name: str):
    """
    Return a callable 'oracle' that maps List[str] -> scores.
    For LOCAL rewards, returns a small wrapper with the same interface.
    For TDC rewards, returns tdc.Oracle(name=reward_name).
    """
    # LOCAL reward: return a batch-style callable
    if reward_name in LOCAL_REWARDS:
        scorer = LOCAL_REWARDS[reward_name]

        def _local_oracle(smiles_list: List[str]):
            # mimic TDC Oracle: take a list[str], return list[float]
            out: List[float] = []
            for s in smiles_list:
                out.append(float(scorer(s)))
            return out

        return _local_oracle

    # TDC oracle reward
    if reward_name in TDC_ORACLE_REWARDS:
        from tdc import Oracle  # type: ignore
        return Oracle(name=reward_name)

    # FastSolv-backed reward
    if reward_name in FASTSOLV_REWARDS:
        # Return a batch-style callable just like TDC Oracle
        return make_fastsolv_oracle(invalid_reward=0.0)

    known = sorted(list(LOCAL_REWARDS.keys()) + list(TDC_ORACLE_REWARDS))
    raise ValueError(f"Unknown reward_name='{reward_name}'. Known rewards include: {known[:10]} ... (total {len(known)})")



def score_smiles_batch_with_oracle(
    oracle,
    smiles_list: List[Optional[str]],
    invalid_reward: float = 0.0,
) -> List[float]:
    """
    Calls a TDC Oracle in a safe/aligned way.
    """
    out = [float(invalid_reward)] * len(smiles_list)
    valid_idx = [i for i, s in enumerate(smiles_list) if s]
    if not valid_idx:
        return out

    valid_smiles = [smiles_list[i] for i in valid_idx]  # type: ignore[list-item]

    try:
        scores = oracle(valid_smiles)
    except Exception:
        # If oracle call fails, fall back to invalid_reward for all
        return out

    # TDC can return list/np array; make it indexable
    for j, i in enumerate(valid_idx):
        try:
            out[i] = float(scores[j])
        except Exception:
            out[i] = float(invalid_reward)
    return out


# ---------------------------
# Public API
# ---------------------------

def reward_fn(
    smiles_list: Iterable[Optional[str]],
    reward_name: str,
    oracle: Any = None,
    invalid_reward: float = 0.0,
) -> List[float]:
    """
    IIFT-compatible reward wrapper.

    Args:
        smiles_list: iterable of SMILES (may include None)
        reward_name: either a LOCAL reward (e.g. 'nitrogen_carbon_ratio')
                     or a TDC oracle name (e.g. 'drd2', 'qed', ...)
        oracle: optional preconstructed tdc.Oracle. If None and reward_name is a TDC oracle,
                this will construct one lazily.
        invalid_reward: score for None/invalid samples or oracle failures.

    Returns:
        list[float] aligned with smiles_list
    """
    smiles = list(smiles_list)

    # LOCAL reward
    if reward_name in LOCAL_REWARDS:
        scorer = LOCAL_REWARDS[reward_name]
        out: List[float] = []
        for s in smiles:
            if not s:
                out.append(float(invalid_reward))
                continue
            try:
                out.append(float(scorer(s)))
            except Exception:
                out.append(float(invalid_reward))
        return out

    # TDC oracle reward
    if reward_name in TDC_ORACLE_REWARDS:
        if oracle is None:
            oracle = get_oracle(reward_name)
        return score_smiles_batch_with_oracle(oracle, smiles, invalid_reward=invalid_reward)

        # FastSolv-backed reward
    if reward_name in FASTSOLV_REWARDS:
        if oracle is None:
            oracle = get_oracle(reward_name)

        # Reuse the same safety wrapper (handles None and exceptions)
        return score_smiles_batch_with_oracle(oracle, smiles, invalid_reward=invalid_reward)

    # Unknown reward name
    known = sorted(list(LOCAL_REWARDS.keys()) + list(TDC_ORACLE_REWARDS) + list(FASTSOLV_REWARDS))
    raise ValueError(f"Unknown reward_name='{reward_name}'. Known rewards include: {known[:10]} ... (total {len(known)})")
