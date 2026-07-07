# genmol/iift/rewards.py
from __future__ import annotations

from typing import Iterable, List, Optional, Callable, Dict, Any

from rdkit import Chem  # type: ignore
import numpy as np
import pandas as pd
import csv
import os
import subprocess
import tempfile
from pathlib import Path
import logging

REPO_ROOT = Path(__file__).resolve().parents[3]

# Set the lightning logger to ERROR to hide INFO/Warning messages
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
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
    "admet": lambda: make_admet_oracle(),

    # ---------------------------
    # Local batch rewards (RDKit-backed)
    # ---------------------------
    "crippen_logP": lambda: make_crippen_logp_oracle(),
    "ames_nontoxicity": lambda: make_ames_nontoxicity_oracle(),

    # ---------------------------
    # FastSolv-backed rewards
    # ---------------------------
    "fastsolv_logS": lambda: make_fastsolv_oracle(),

    "tox_chemprop": lambda: make_chemprop_tox_oracle(nontox=False),
    "nontox_chemprop": lambda: make_chemprop_tox_oracle(nontox=True),
    "synth" : lambda: make_aizynth_synth_oracle(),
    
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

# ---------------------------
# ADMET (ADMETModel-backed) reward
# ---------------------------

def make_admet_oracle(
    *,
    eps: float = 1e-6,
    invalid_reward: float = -np.inf,
    use_percentiles_when_available: bool = True,
    # Pillar weights (non-CNS, oral-ish default)
    w_developability: float = 0.30,
    w_exposure: float = 0.30,
    w_metabolism: float = 0.15,
    w_safety: float = 0.25,
    # Optional "dealbreaker-ish" soft gates
    gate_ames: float = 0.7,
    gate_dili: float = 0.7,
    gate_herg: float = 0.7,
    gate_multiplier: float = 0.2,
    good_score: float = 0.2,
    reward_scale: float = 1.0,
) -> Callable[[List[str]], List[float]]:
    """
    Returns an oracle callable: List[str] -> List[float]

    Uses:
        model = ADMETModel()
        predictions = model.predict(smiles_list)
    where each prediction is a dict containing endpoints like your example.

    Output is log(ADMET_score) where ADMET_score in (0,1].
    Higher is better. Invalid SMILES -> invalid_reward.
    """

    def _clip01(x: float) -> float:
        if x != x:  # NaN
            return 0.0
        return float(min(1.0, max(0.0, x)))

    def _safe_float(d: Dict[str, Any], k: str) -> Optional[float]:
        v = d.get(k, None)
        if v is None:
            return None
        try:
            return float(v)
        except Exception:
            return None

    def _pct01(d: Dict[str, Any], k: str) -> Optional[float]:
        """Fetch *_drugbank_approved_percentile for key k and map to [0,1]."""
        if not use_percentiles_when_available:
            return None
        pk = f"{k}_drugbank_approved_percentile"
        v = _safe_float(d, pk)
        if v is None:
            return None
        return _clip01(v / 100.0)

    def _geom_mean(ds: List[float], ws: Optional[List[float]] = None) -> float:
        vals = [max(eps, _clip01(x)) for x in ds if x is not None]
        if len(vals) == 0:
            return eps
        if ws is None:
            return float(np.exp(np.mean(np.log(vals))))
        w = np.asarray([float(x) for x in ws], dtype=float)
        if len(w) != len(vals):
            # fall back to unweighted
            return float(np.exp(np.mean(np.log(vals))))
        wsum = float(np.sum(w))
        if wsum <= 0:
            return float(np.exp(np.mean(np.log(vals))))
        return float(np.exp(np.sum(w * np.log(vals)) / wsum))

    # Endpoint groups
    _TOX_PROB_LOW_IS_GOOD_PREFIXES = ("NR-", "SR-")
    _TOX_PROB_LOW_IS_GOOD_KEYS = [
        "AMES",
        "DILI",
        "ClinTox",
        "Carcinogens_Lagunin",
        "hERG",
        "Skin_Reaction",
        "Pgp_Broccatelli",
        # CYP inhibition / interaction liabilities (low is better)
        "CYP1A2_Veith",
        "CYP2C19_Veith",
        "CYP2C9_Veith",
        "CYP2D6_Veith",
        "CYP3A4_Veith",
        # CYP substrate liabilities (treat low as better by default)
        "CYP2C9_Substrate_CarbonMangels",
        "CYP2D6_Substrate_CarbonMangels",
        "CYP3A4_Substrate_CarbonMangels",
    ]

    _ABSORPTION_HIGH_IS_GOOD_KEYS = [
        "HIA_Hou",
        "Bioavailability_Ma",
        "PAMPA_NCATS",
    ]

    # Continuous-ish PK: "sweet spot" by percentile when available (centered near median)
    _EXPOSURE_SWEETSPOT_KEYS = [
        "Clearance_Hepatocyte_AZ",
        "Clearance_Microsome_AZ",
        "Half_Life_Obach",
        "PPBR_AZ",
        "VDss_Lombardo",
        "Caco2_Wang",
        "Solubility_AqSolDB",
    ]

    _DEVELOPABILITY_KEYS = [
        "QED",
        "Lipinski",
        "molecular_weight",
        "logP",
        "hydrogen_bond_acceptors",
        "hydrogen_bond_donors",
        "tpsa",
        "stereo_centers",
        "PAINS_alert",
        "BRENK_alert",
        "NIH_alert",
    ]

    def _sweetspot_from_percentile(p01: float) -> float:
        """
        Map percentile in [0,1] to a peak at 0.5 (median-ish):
            d = 1 - |p - 0.5|/0.5
        """
        p = _clip01(p01)
        return max(eps, 1.0 - abs(p - 0.5) / 0.5)

    def _developability_score(pred: Dict[str, Any]) -> float:
        ds: List[float] = []

        # QED (prefer high)
        qed = _safe_float(pred, "QED")
        if qed is not None:
            ds.append(_clip01(qed))

        # Alerts: prefer 0.0 (assume 0/1)
        for alert in ["PAINS_alert", "BRENK_alert", "NIH_alert"]:
            a = _safe_float(pred, alert)
            if a is not None:
                ds.append(max(eps, 1.0 - _clip01(a)))

        # Lipinski: prefer 4-5; treat as /5
        lip = _safe_float(pred, "Lipinski")
        if lip is not None:
            ds.append(_clip01(lip / 5.0))

        # Physchem: use percentiles if present, else skip (avoid arbitrary transforms)
        for k in [
            "molecular_weight",
            "logP",
            "hydrogen_bond_acceptors",
            "hydrogen_bond_donors",
            "tpsa",
            "stereo_centers",
        ]:
            p01 = _pct01(pred, k)
            if p01 is not None:
                ds.append(_sweetspot_from_percentile(p01))

        return _geom_mean(ds)

    def _exposure_score(pred: Dict[str, Any]) -> float:
        ds: List[float] = []

        # Absorption/permeability "high is good" (usually already probabilities)
        for k in _ABSORPTION_HIGH_IS_GOOD_KEYS:
            v = _safe_float(pred, k)
            if v is not None:
                ds.append(_clip01(v))

        # Solubility / Caco2 / clearance / etc:
        # If percentiles are available, use sweet-spot around the middle by default.
        for k in _EXPOSURE_SWEETSPOT_KEYS:
            p01 = _pct01(pred, k)
            if p01 is not None:
                ds.append(_sweetspot_from_percentile(p01))

        return _geom_mean(ds)

    def _metabolism_score(pred: Dict[str, Any]) -> float:
        ds: List[float] = []

        # All CYP liabilities: low is better -> 1 - p
        for k in [
            "CYP1A2_Veith",
            "CYP2C19_Veith",
            "CYP2C9_Veith",
            "CYP2D6_Veith",
            "CYP3A4_Veith",
            "CYP2C9_Substrate_CarbonMangels",
            "CYP2D6_Substrate_CarbonMangels",
            "CYP3A4_Substrate_CarbonMangels",
        ]:
            v = _safe_float(pred, k)
            if v is not None:
                ds.append(max(eps, 1.0 - _clip01(v)))

        return _geom_mean(ds)

    def _safety_score(pred: Dict[str, Any]) -> float:
        ds: List[float] = []

        # Explicit tox endpoints
        for k in [
            "AMES",
            "DILI",
            "ClinTox",
            "Carcinogens_Lagunin",
            "hERG",
            "Skin_Reaction",
            "Pgp_Broccatelli",
        ]:
            v = _safe_float(pred, k)
            if v is not None:
                ds.append(max(eps, 1.0 - _clip01(v)))

        # Tox21-like panels: keys prefixed by NR- / SR-
        for k, v in pred.items():
            if isinstance(k, str) and k.startswith(_TOX_PROB_LOW_IS_GOOD_PREFIXES):
                try:
                    pv = float(v)
                except Exception:
                    continue
                ds.append(max(eps, 1.0 - _clip01(pv)))

        # Also include other toxicity-ish CYP keys if they exist here (low is better)
        for k in _TOX_PROB_LOW_IS_GOOD_KEYS:
            if k in pred:
                v = _safe_float(pred, k)
                if v is not None and k not in [
                    "CYP1A2_Veith",
                    "CYP2C19_Veith",
                    "CYP2C9_Veith",
                    "CYP2D6_Veith",
                    "CYP3A4_Veith",
                    "CYP2C9_Substrate_CarbonMangels",
                    "CYP2D6_Substrate_CarbonMangels",
                    "CYP3A4_Substrate_CarbonMangels",
                ]:
                    ds.append(max(eps, 1.0 - _clip01(v)))

        return _geom_mean(ds)

    def _combine_pillars(dev: float, exp: float, met: float, saf: float) -> float:
        # weighted geometric mean across pillars
        ds = [max(eps, dev), max(eps, exp), max(eps, met), max(eps, saf)]
        ws = [w_developability, w_exposure, w_metabolism, w_safety]
        base = _geom_mean(ds, ws)

        # Soft "gates" (multiplicative penalties) for high-risk liabilities
        mult = 1.0
        ames = _safe_float(pred, "AMES")  # type: ignore[name-defined]
        dili = _safe_float(pred, "DILI")  # type: ignore[name-defined]
        herg = _safe_float(pred, "hERG")  # type: ignore[name-defined]

        if ames is not None and ames >= gate_ames:
            mult *= gate_multiplier
        if dili is not None and dili >= gate_dili:
            mult *= gate_multiplier
        if herg is not None and herg >= gate_herg:
            mult *= gate_multiplier

        return max(eps, base * mult)

    # Delayed import to avoid forcing ADMETModel dependency unless used
    from admet_ai import ADMETModel  # <-- adjust import path if your package/module differs

    model = ADMETModel()

    def oracle(smiles_list: List[str]) -> List[float]:
        smiles_list = [s if isinstance(s, str) and len(s) > 0 else "" for s in smiles_list]
        out = [float(invalid_reward)] * len(smiles_list)

        valid_idx = []
        valid_smiles = []
        for i, s in enumerate(smiles_list):
            if not s:
                continue
            # RDKit validity check to keep alignment stable and avoid model crashes on junk
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            valid_idx.append(i)
            valid_smiles.append(s)

        if len(valid_idx) == 0:
            return out

        preds = model.predict(valid_smiles)

        # # Expect pandas DataFrame with one row per SMILES
        # if not isinstance(preds, pd.DataFrame) or len(preds) != len(valid_smiles):
        #     return out
        
        # Convert once (fast + convenient)
        pred_rows = preds.to_dict(orient="records")  # List[Dict[str, Any]]
        
        for j, i in enumerate(valid_idx):
            pred = pred_rows[j]
            if not isinstance(pred, dict):
                continue

            dev = _developability_score(pred)
            exp = _exposure_score(pred)
            met = _metabolism_score(pred)
            saf = _safety_score(pred)

            # combine with soft gates (needs pred in scope)
            # (keep this local so gate checks see the same pred dict)
            base = _geom_mean(
                [dev, exp, met, saf],
                [w_developability, w_exposure, w_metabolism, w_safety],
            )

            mult = 1.0
            ames = _safe_float(pred, "AMES")
            dili = _safe_float(pred, "DILI")
            herg = _safe_float(pred, "hERG")
            if ames is not None and ames >= gate_ames:
                mult *= gate_multiplier
            if dili is not None and dili >= gate_dili:
                mult *= gate_multiplier
            if herg is not None and herg >= gate_herg:
                mult *= gate_multiplier

            score = max(eps, base * mult)

            # Re-center so "good" ~ 0 and everything else is negative.
            # - score == good_score  -> 0
            # - score <  good_score  -> negative
            # - score >  good_score  -> capped at 0 (still "good")
            r = np.log(score / max(eps, good_score))
            r = min(0.0, float(r))          # cap at 0
            r *= float(reward_scale)        # optional scaling
            
            out[i] = float(r)

        return out

    return oracle

def make_chemprop_tox_oracle(
    model_path: str | None = None,
    nontox=True,
    eps=1e-12
):
    """
    Returns an oracle callable: List[str] -> List[float]

    - Chemprop2 inference from a saved MPNN model file.
    - Assumes the model was trained with Chemprop v1 `--features-generators rdkit_2d`,
      so we MUST use Chemprop2's v1-compatible rdkit_2d descriptor featurizer.
    - Multitask classification reduction:
        tox_prob = max_i sigmoid(logit_i)
      then:
        if nontox: return log(1 - tox_prob)
        else:      return log(tox_prob)
    """
    import numpy as np
    import torch

    from chemprop import data, featurizers, models, utils

    if model_path is None:
        model_path = os.environ.get(
            "GENMOL_CHEMPROP_MODEL",
            str(REPO_ROOT / "tox_oracle_chemprop_stable" / "replicate_2" / "model_4" / "best.pt"),
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mpnn = models.MPNN.load_from_file(model_path)
    mpnn.to(device)
    mpnn.eval()
    # IMPORTANT: match Chemprop v1 `--features-generators rdkit_2d`
    featurizer = featurizers.RDKit2DFeaturizer()

    @torch.no_grad()
    def oracle(smiles_list):
        # Keep indices aligned; invalid smiles get log(eps)
        smiles_list = [s if isinstance(s, str) and len(s) > 0 else "" for s in smiles_list]
        mols = [utils.make_mol(s, keep_h=False, add_h=False) for s in smiles_list]

        datapoints = []
        valid_idx = []
        for i, mol in enumerate(mols):
            if mol is None:
                continue
            x_d = np.asarray(featurizer(mol), dtype=np.float32)
            datapoints.append(data.MoleculeDatapoint(mol=mol, y=None, x_d=x_d))
            valid_idx.append(i)

        # All invalid
        if len(valid_idx) == 0:
            return [float(np.log(eps))] * len(smiles_list)

        dataset = data.MoleculeDataset(datapoints)

        # Tiny lists -> single batch, no chunking
        loader = data.build_dataloader(dataset, batch_size=len(dataset), shuffle=False)
        batch = next(iter(loader))
#        print(batch.X_d.device, mpnn.device, batch.bmg)
        batch.bmg.to(device)
        # batch.X_d.to(device)
        probs = mpnn(batch.bmg, batch.V_d, batch.X_d.to(device))          # (B, n_tasks)
        # print(logits)
        # probs = torch.sigmoid(logits)         # (B, n_tasks) in (0,1)
        tox_prob = probs.max(dim=1).values    # (B,)

        tox_prob = tox_prob.clamp(min=eps, max=1.0 - eps)

        if nontox:
            out = torch.log1p(-tox_prob)      # log(1 - p)
        else:
            out = torch.log(tox_prob)         # log(p)

        out_list = out.detach().cpu().tolist()

        scores = [float(np.log(eps))] * len(smiles_list)
        for j, i in enumerate(valid_idx):
            scores[i] = float(out_list[j])
        return scores

    return oracle

def make_aizynth_synth_oracle(
    config_path: str | None = None,
    stock_name: str = "zinc",
    expansion_policy: str = "uspto",
    filter_policy: Optional[str] = "uspto",
    invalid_reward: float = -np.inf,
    max_routes_cap: int = 10,
    max_steps_cap: int = 8,
    w_solved: float = 0.45,
    w_stock_frac: float = 0.20,
    w_routes: float = 0.15,
    w_score: float = 0.15,
    w_steps: float = 0.05,
):
    """
    Batch oracle: List[str] -> List[float]

    Returns a synthesizability score derived from AiZynthFinder outputs.
    Higher is better.

    Score is a weighted combination of:
      - is_solved
      - fraction of leaf precursors in stock
      - number of solved routes
      - top_score
      - short-route preference

    Notes:
      - This returns a bounded score in [0, 1].
      - Invalid SMILES get invalid_reward.
      - This keeps one AiZynthFinder instance alive inside the closure.
    """
    from aizynthfinder.aizynthfinder import AiZynthFinder

    if config_path is None:
        config_path = os.environ.get("GENMOL_AIZYNTH_CONFIG", str(REPO_ROOT / "aizynth" / "config.yml"))

    finder = AiZynthFinder(configfile=str(config_path))
    finder.stock.select(stock_name)
    finder.expansion_policy.select(expansion_policy)
    if filter_policy:
        finder.filter_policy.select(filter_policy)

    def _compute_score(stats: Dict[str, Any]) -> float:
        solved = 1.0 if bool(stats.get("is_solved", False)) else 0.0

        n_prec = int(stats.get("number_of_precursors", 0) or 0)
        n_in_stock = int(stats.get("number_of_precursors_in_stock", 0) or 0)
        stock_frac = (n_in_stock / n_prec) if n_prec > 0 else 0.0

        n_solved_routes = int(stats.get("number_of_solved_routes", 0) or 0)
        routes_term = min(n_solved_routes, max_routes_cap) / float(max_routes_cap)

        top_score = float(stats.get("top_score", 0.0) or 0.0)

        n_steps = int(stats.get("number_of_steps", 0) or 0)
        step_term = 1.0 - min(n_steps, max_steps_cap) / float(max_steps_cap)

        score = (
            w_solved * solved
            + w_stock_frac * stock_frac
            + w_routes * routes_term
            + w_score * top_score
            + w_steps * step_term
        )
        return float(score)

    def _oracle(smiles_list: List[str]) -> List[float]:
        out = [float(invalid_reward)] * len(smiles_list)

        for i, s in enumerate(smiles_list):
            if not s:
                continue

            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue

            finder.target_smiles = s
            finder.tree_search()
            finder.build_routes()
            stats = finder.extract_statistics()

            out[i] = _compute_score(stats)

        return out

    return _oracle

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

    scores = oracle(valid_smiles)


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
