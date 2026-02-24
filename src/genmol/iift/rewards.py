# genmol/iift/rewards.py
from __future__ import annotations

from typing import Iterable, List, Optional, Callable, Dict, Any

from rdkit import Chem  # type: ignore
import numpy as np
import pandas as pd

# ---------------------------
# Local (non-TDC) rewards
# ---------------------------
# ---------------------------
# FastSolv-backed rewards
# ---------------------------
def _tdc_factory(name: str) -> Callable[[List[str]], List[float]]:
    # Delayed import so RDKit-only usage doesn't require tdc installed.
    from tdc import Oracle  # type: ignore
    return Oracle(name=name)


REWARDS: Dict[str, Callable[[], Callable[[List[str]], List[float]]]] = {
    # ---------------------------
    # Local single-SMILES rewards (wrapped to batch)
    # ---------------------------
    "nitrogen_carbon_ratio": lambda: make_single_smiles_oracle(
        nitrogen_carbon_ratio, invalid_reward=0.0
    ),

    # ---------------------------
    # Local batch rewards (RDKit-backed)
    # ---------------------------
    "crippen_logP": lambda: make_crippen_logp_oracle(),
    "ames_nontoxicity": lambda: make_ames_nontoxicity_oracle(),

    # ---------------------------
    # FastSolv-backed rewards
    # ---------------------------
    "fastsolv_logS": lambda: make_fastsolv_oracle(),

    # ---------------------------
    # TDC Oracle-backed rewards
    # ---------------------------
    "albuterol_similarity": lambda: _tdc_factory("albuterol_similarity"),
    "amlodipine_mpo": lambda: _tdc_factory("amlodipine_mpo"),
    "celecoxib_rediscovery": lambda: _tdc_factory("celecoxib_rediscovery"),
    "deco_hop": lambda: _tdc_factory("deco_hop"),
    "drd2": lambda: _tdc_factory("drd2"),
    "fexofenadine_mpo": lambda: _tdc_factory("fexofenadine_mpo"),
    "gsk3b": lambda: _tdc_factory("gsk3b"),
    "isomers_c7h8n2o2": lambda: _tdc_factory("isomers_c7h8n2o2"),
    "isomers_c9h10n2o2pf2cl": lambda: _tdc_factory("isomers_c9h10n2o2pf2cl"),
    "jnk3": lambda: _tdc_factory("jnk3"),
    "median1": lambda: _tdc_factory("median1"),
    "median2": lambda: _tdc_factory("median2"),
    "mestranol_similarity": lambda: _tdc_factory("mestranol_similarity"),
    "osimertinib_mpo": lambda: _tdc_factory("osimertinib_mpo"),
    "perindopril_mpo": lambda: _tdc_factory("perindopril_mpo"),
    "qed": lambda: _tdc_factory("qed"),
    "ranolazine_mpo": lambda: _tdc_factory("ranolazine_mpo"),
    "scaffold_hop": lambda: _tdc_factory("scaffold_hop"),
    "sitagliptin_mpo": lambda: _tdc_factory("sitagliptin_mpo"),
    "thiothixene_rediscovery": lambda: _tdc_factory("thiothixene_rediscovery"),
    "troglitazone_rediscovery": lambda: _tdc_factory("troglitazone_rediscovery"),
    "valsartan_smarts": lambda: _tdc_factory("valsartan_smarts"),
    "zaleplon_mpo": lambda: _tdc_factory("zaleplon_mpo"),
}


def make_ames_nontoxicity_oracle(
    invalid_reward: float = 0.0,
    logit_bias: float = 2.0,  # optional, default off
):
    """
    Batch oracle: List[str] -> List[float]

    Returns log P(non-toxic).

    If logit_bias > 0:
        logits[0] -= bias   (non-toxic)
        logits[1] += bias   (toxic)
    which pushes model toward predicting toxicity.
    """

    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    model_id = "ML4chemistry/Toxicity_Prediction_of_Ames_test"

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()

    def _oracle(smiles_list: List[str]) -> List[float]:
        out = [float(invalid_reward)] * len(smiles_list)

        valid_idx = [i for i, s in enumerate(smiles_list) if s]
        if not valid_idx:
            return out

        valid_smiles = [smiles_list[i] for i in valid_idx]

        try:
            inputs = tok(
                valid_smiles,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )

            with torch.no_grad():
                logits = model(**inputs).logits  # (B,2)

            # Optional logit bias
            if logit_bias != 0.0:
                logits[:, 0] -= logit_bias  # non-toxic
                logits[:, 1] += logit_bias  # toxic

            probs = torch.softmax(logits, dim=-1)

            # Assume class 0 = non-toxic (common for this model)
            p_nontoxic = probs[:, 0]

            for j, i in enumerate(valid_idx):
                out[i] = float(torch.log(p_nontoxic[j] + 1e-12))

        except Exception:
            return out

        return out

    return _oracle
    
def make_crippen_logp_oracle(
    target_logp: float = 2.0,
    sigma: float = 0.5,
    invalid_reward: float = -np.inf,
):
    """
    Batch oracle: List[str] -> List[float]
    Reward is peaked at target_logp using a Gaussian:
        r = exp(-0.5 * ((logP - target)/sigma)^2)
    Range: (0, 1], with max=1 at logP==target.

    sigma controls how strict the target is:
      - sigma=0.3: very strict
      - sigma=0.5: moderate
      - sigma=1.0: lenient
    """
    if sigma <= 0:
        raise ValueError("sigma must be > 0")

    from rdkit.Chem import Crippen  # type: ignore

    inv2sig2 = 1.0 / (2.0 * float(sigma) * float(sigma))

    def _oracle(smiles_list: List[str]) -> List[float]:
        out = [float(invalid_reward)] * len(smiles_list)

        for i, s in enumerate(smiles_list):
            if not s:
                continue
            try:
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    continue
                logp = float(Crippen.MolLogP(mol))
                diff = logp - float(target_logp)
                out[i] = float(-(diff * diff) * inv2sig2)
            except Exception:
                out[i] = float(invalid_reward)

        return out

    return _oracle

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


def get_oracle(reward_name: str):
    if reward_name not in REWARDS:
        known = sorted(REWARDS.keys())
        raise ValueError(
            f"Unknown reward_name='{reward_name}'. Known rewards include: {known[:10]} ... (total {len(known)})"
        )
    return REWARDS[reward_name]()



def score_smiles_batch_with_oracle(
    oracle,
    smiles_list: List[Optional[str]],
    invalid_reward: float = -np.inf,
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
    invalid_reward: float = -np.inf,
) -> List[float]:

    smiles = list(smiles_list)

    if oracle is None:
        oracle = get_oracle(reward_name)

    return score_smiles_batch_with_oracle(
        oracle,
        smiles,
        invalid_reward=invalid_reward,
    )
