import os, subprocess
from openbabel import pybel
from rdkit import Chem
from shutil import rmtree
from rdkit.Chem import AllChem, rdFMCS
import json
from pathlib import Path
import openfe
from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol
from openfe.protocols.openmm_utils.omm_settings import OpenFFPartialChargeSettings
from openfe.protocols.openmm_utils.charge_generation import bulk_assign_partial_charges
from openfe import execute_DAG
import openmm
from rdkit.Chem import rdMolDescriptors
from pathlib import Path
import numpy as np
from openmm.app import PDBFile
from openff.units import unit

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

VDW_RADII = {
    1: 1.20,   # H
    6: 1.70,   # C
    7: 1.55,   # N
    8: 1.52,   # O
    9: 1.47,   # F
    15: 1.80,  # P
    16: 1.80,  # S
    17: 1.75,  # Cl
    35: 1.85,  # Br
    53: 1.98,  # I
}

def _vdw_radius(atomic_num):
    return VDW_RADII.get(atomic_num, 1.70)

def dbg(label, mol):
    if mol is None:
        print(label, "None")
        return
    print(
        label,
        "smiles =", Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True),
        "formula =", rdMolDescriptors.CalcMolFormula(Chem.RemoveHs(mol)),
        "atoms =", Chem.RemoveHs(mol).GetNumAtoms(),
        "has_query =", mol.HasQuery(),
    )

def dbg_sdf(label, path):
    mol = Chem.SDMolSupplier(path, removeHs=False)[0]
    dbg(label, mol)

def protein_ligand_clash_score(protein_pdb, lig_mol, overlap_tol=0.4, cutoff=8.0):
    pdb = PDBFile(protein_pdb)

    protein_xyz = []
    protein_radii = []

    for atom, pos in zip(pdb.topology.atoms(), pdb.positions):
        element = atom.element
        if element is None:
            continue
        atomic_num = element.atomic_number
        if atomic_num == 1:
            continue

        protein_xyz.append([pos.x, pos.y, pos.z])
        protein_radii.append(_vdw_radius(atomic_num))

    protein_xyz = np.asarray(protein_xyz, dtype=float) * 10

    protein_radii = np.asarray(protein_radii, dtype=float)

    conf = lig_mol.GetConformer()

    score = 0.0
    n_bad = 0
    min_dist = float("inf")
    for atom in lig_mol.GetAtoms():
        atomic_num = atom.GetAtomicNum()
        if atomic_num == 1:
            continue

        pos = conf.GetAtomPosition(atom.GetIdx())
        lig_xyz = np.array([pos.x, pos.y, pos.z], dtype=float)
        lig_r = _vdw_radius(atomic_num)

        diffs = protein_xyz - lig_xyz
        dists = np.linalg.norm(diffs, axis=1)
        if len(dists) == 0:
            continue

        local_min = float(dists.min())
        min_dist = min(min_dist, local_min)

        nearby = dists < cutoff
        if not np.any(nearby):
            continue

        allowed = lig_r + protein_radii[nearby] - overlap_tol
        overlaps = allowed - dists[nearby]

        bad = overlaps > 0.0
        if np.any(bad):
            score += float(np.sum(overlaps[bad] ** 2))
            n_bad += int(np.sum(bad))

    return score, n_bad, min_dist

def _pick_openmm_platform(preferred=None):

    available = []
    for i in range(openmm.Platform.getNumPlatforms()):
        available.append(openmm.Platform.getPlatform(i).getName())

    if preferred is not None:
        if preferred in available:
            return preferred
        raise ValueError(f"Requested OpenMM platform {preferred} not available. Found: {available}")

    for name in ("CUDA", "OpenCL", "CPU"):
        if name in available:
            return name

    return "Reference"


def _bond_length_angstrom(mol, i, j):
    conf = mol.GetConformer()
    pi = conf.GetAtomPosition(i)
    pj = conf.GetAtomPosition(j)
    return ((pi.x - pj.x) ** 2 + (pi.y - pj.y) ** 2 + (pi.z - pj.z) ** 2) ** 0.5


def assert_reasonable_ligand_geometry(mol, max_bond_len=2.2, min_nonbonded_dist=0.55):
    if mol is None:
        raise ValueError("Ligand is None")
    if mol.GetNumConformers() == 0:
        raise ValueError("Ligand has no conformer")

    bad_bonds = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        d = _bond_length_angstrom(mol, i, j)

        if d > max_bond_len:
            ai = mol.GetAtomWithIdx(i).GetSymbol()
            aj = mol.GetAtomWithIdx(j).GetSymbol()
            bad_bonds.append((i, j, ai, aj, d))

    if bad_bonds:
        msg = "\n".join(
            f"{i}-{j} {ai}-{aj}: {d:.3f} A"
            for i, j, ai, aj, d in bad_bonds[:25]
        )
        raise ValueError(f"Bad ligand geometry: absurd bond lengths\n{msg}")

    bonded = set()
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bonded.add(tuple(sorted((i, j))))

    conf = mol.GetConformer()
    bad_pairs = []

    for i in range(mol.GetNumAtoms()):
        ai = mol.GetAtomWithIdx(i)
        if ai.GetAtomicNum() == 1:
            continue

        pi = conf.GetAtomPosition(i)

        for j in range(i + 1, mol.GetNumAtoms()):
            aj = mol.GetAtomWithIdx(j)
            if aj.GetAtomicNum() == 1:
                continue

            if tuple(sorted((i, j))) in bonded:
                continue

            pj = conf.GetAtomPosition(j)
            d = ((pi.x - pj.x) ** 2 + (pi.y - pj.y) ** 2 + (pi.z - pj.z) ** 2) ** 0.5

            if d < min_nonbonded_dist:
                bad_pairs.append((i, j, ai.GetSymbol(), aj.GetSymbol(), d))

    if bad_pairs:
        msg = "\n".join(
            f"{i}-{j} {ai}-{aj}: {d:.3f} A"
            for i, j, ai, aj, d in bad_pairs[:25]
        )
        raise ValueError(f"Bad ligand geometry: overlapping nonbonded heavy atoms\n{msg}")


def _read_pdbqt_poses(pdbqt_path):
    poses = []
    current_pose = None

    with open(pdbqt_path, "r") as f:
        for line in f:
            if line.startswith("MODEL"):
                current_pose = {}
                continue

            if line.startswith("ENDMDL"):
                if current_pose:
                    poses.append(current_pose)
                current_pose = None
                continue

            if not line.startswith(("ATOM", "HETATM")):
                continue

            if current_pose is None:
                current_pose = {}

            atom_name = line[12:16].strip()

            if not atom_name.startswith("A"):
                continue

            rdkit_idx = int(atom_name[1:])

            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])

            current_pose[rdkit_idx] = (x, y, z)

    if current_pose:
        poses.append(current_pose)

    return poses

def _repair_vina_pose_with_original_bonds_from_coords(original, pose_coords):
    """
    Use original RDKit molecule for graph/atom order.
    Use Vina PDBQT only for coordinates.

    pose_coords is a dict:
        pose_coords[rdkit_atom_idx] = (x, y, z)
    """
    working_mol = Chem.Mol(original)

    if working_mol.GetNumConformers() == 0:
        raise ValueError("Original molecule has no conformer")

    conf = working_mol.GetConformer()

    for atom in working_mol.GetAtoms():
        idx = atom.GetIdx()

        if atom.GetAtomicNum() == 1:
            continue

        if idx not in pose_coords:
            raise ValueError(f"Missing heavy atom index {idx} in docked pose")

        x, y, z = pose_coords[idx]
        conf.SetAtomPosition(idx, (x, y, z))

    working_noh = Chem.RemoveHs(working_mol)
    repaired = Chem.AddHs(working_noh, addCoords=True)
    Chem.SanitizeMol(repaired)

    # ff = AllChem.UFFGetMoleculeForceField(repaired)
    # if ff is not None:
    #     for atom in repaired.GetAtoms():
    #         if atom.GetAtomicNum() != 1:
    #             ff.AddFixedPoint(atom.GetIdx())
    #     ff.Minimize(maxIts=500)

    # Chem.SanitizeMol(repaired)
    return repaired

def _pdbqt_atom_type_to_element(atom_type, atom_name):
    """
    Convert common AutoDock/Vina PDBQT atom types to chemical elements.

    Important: PDBQT 'A' means aromatic carbon, not element A.
    """
    atom_type = atom_type.strip()

    if atom_type in {"A", "C"}:
        return "C"
    if atom_type in {"N", "NA", "NS"}:
        return "N"
    if atom_type in {"O", "OA", "OS"}:
        return "O"
    if atom_type in {"S", "SA"}:
        return "S"
    if atom_type in {"P"}:
        return "P"
    if atom_type in {"F"}:
        return "F"
    if atom_type in {"Cl", "CL"}:
        return "Cl"
    if atom_type in {"Br", "BR"}:
        return "Br"
    if atom_type in {"I"}:
        return "I"
    if atom_type in {"H", "HD", "HS"}:
        return "H"

    # Fallback from atom name.
    name = atom_name.strip()
    if len(name) >= 2 and name[:2] in {"Cl", "Br"}:
        return name[:2]

    return name.lstrip("0123456789")[0]

def _write_indexed_pdbqt(ligand_sdf, ligand_pdbqt, match_tol=0.25):
    """
    Convert SDF -> PDBQT using OpenBabel, then encode original RDKit atom
    indices in PDBQT atom names.

    This does NOT assume OpenBabel preserves atom order.
    It maps raw PDBQT atoms back to RDKit atoms by pre-docking coordinates.
    """
    mol = Chem.SDMolSupplier(ligand_sdf, removeHs=False)[0]
    if mol is None:
        raise ValueError(f"Could not read ligand SDF: {ligand_sdf}")
    if mol.GetNumConformers() == 0:
        raise ValueError(f"Ligand has no conformer: {ligand_sdf}")

    conf = mol.GetConformer()

    rdkit_heavy = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue

        idx = atom.GetIdx()
        p = conf.GetAtomPosition(idx)

        rdkit_heavy.append(
            {
                "idx": idx,
                "element": atom.GetSymbol(),
                "xyz": np.array([p.x, p.y, p.z], dtype=float),
            }
        )

    tmp_pdbqt = str(Path(ligand_pdbqt).with_suffix(".raw.pdbqt"))

    subprocess.check_output(
        ["obabel", ligand_sdf, "-O", tmp_pdbqt],
        stderr=subprocess.STDOUT,
        timeout=60,
        universal_newlines=True,
    )

    raw_lines = []
    pdbqt_atoms = []

    with open(tmp_pdbqt, "r") as f:
        for line_idx, line in enumerate(f):
            raw_lines.append(line)

            if not line.startswith(("ATOM", "HETATM")):
                continue

            atom_name = line[12:16].strip()
            atom_type = line[77:].strip().split()[0] if len(line) > 77 and line[77:].strip() else ""
            element = _pdbqt_atom_type_to_element(atom_type, atom_name)

            if element == "H":
                continue

            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])

            pdbqt_atoms.append(
                {
                    "line_idx": line_idx,
                    "element": element,
                    "xyz": np.array([x, y, z], dtype=float),
                }
            )

    if len(pdbqt_atoms) != len(rdkit_heavy):
        raise ValueError(
            f"Heavy atom count mismatch after SDF->PDBQT: "
            f"RDKit={len(rdkit_heavy)}, PDBQT={len(pdbqt_atoms)}"
        )

    used_rdkit = set()
    line_to_rdkit_idx = {}

    for pdbqt_atom in pdbqt_atoms:
        candidates = [
            rd_atom for rd_atom in rdkit_heavy
            if rd_atom["element"] == pdbqt_atom["element"]
            and rd_atom["idx"] not in used_rdkit
        ]

        if not candidates:
            raise ValueError(
                f"No unused RDKit atom candidate for PDBQT element {pdbqt_atom['element']}"
            )

        dists = [
            float(np.linalg.norm(pdbqt_atom["xyz"] - rd_atom["xyz"]))
            for rd_atom in candidates
        ]

        best_j = int(np.argmin(dists))
        best_dist = dists[best_j]
        best_rdkit = candidates[best_j]

        if best_dist > match_tol:
            raise ValueError(
                f"Could not safely map PDBQT atom to RDKit atom: "
                f"element={pdbqt_atom['element']} nearest_dist={best_dist:.3f} A"
            )

        used_rdkit.add(best_rdkit["idx"])
        line_to_rdkit_idx[pdbqt_atom["line_idx"]] = best_rdkit["idx"]

    out_lines = []

    for line_idx, line in enumerate(raw_lines):
        if line_idx in line_to_rdkit_idx:
            rdkit_idx = line_to_rdkit_idx[line_idx]
            atom_name = f"A{rdkit_idx:03d}"[-4:]
            line = line[:12] + f"{atom_name:<4}" + line[16:]

        out_lines.append(line)

    with open(ligand_pdbqt, "w") as f:
        f.writelines(out_lines)

def get_rdkit_mcs_mapping(ref_sdf, cand_sdf):
    ref = Chem.SDMolSupplier(ref_sdf, removeHs=False)[0]
    cand = Chem.SDMolSupplier(cand_sdf, removeHs=False)[0]

    if ref is None:
        raise ValueError(f"Could not read reference ligand: {ref_sdf}")
    if cand is None:
        raise ValueError(f"Could not read candidate ligand: {cand_sdf}")

    return get_rdkit_mcs_mapping_from_mols(ref, cand)

def get_rdkit_mcs_mapping_from_mols(ref, cand):
    ref_noh = Chem.RemoveHs(ref)
    cand_noh = Chem.RemoveHs(cand)

    mcs_params = rdFMCS.MCSParameters()
    mcs_params.AtomCompare = rdFMCS.AtomCompare.CompareElements
    mcs_params.BondCompare = rdFMCS.BondCompare.CompareOrder
    mcs_params.RingMatchesRingOnly = True
    mcs_params.CompleteRingsOnly = True
    mcs_params.Timeout = 30

    mcs = rdFMCS.FindMCS([ref_noh, cand_noh], mcs_params)
    if not mcs.smartsString:
        raise ValueError("RDKit MCS found no common core")

    core = Chem.MolFromSmarts(mcs.smartsString)

    ref_matches = ref_noh.GetSubstructMatches(core, uniquify=False)
    cand_matches = cand_noh.GetSubstructMatches(core, uniquify=False)

    if len(ref_matches) == 0 or len(cand_matches) == 0:
        raise ValueError("RDKit MCS found SMARTS but no matches")

    best_rms = None
    best_atom_map = None

    for ref_match in ref_matches:
        for cand_match in cand_matches:
            atom_map_tuples = [
                (cand_idx, ref_idx)
                for ref_idx, cand_idx in zip(ref_match, cand_match)
            ]

            cand_tmp = Chem.Mol(cand_noh)

            try:
                rms = AllChem.AlignMol(cand_tmp, ref_noh, atomMap=atom_map_tuples)
            except Exception:
                continue

            if best_rms is None or rms < best_rms:
                best_rms = rms
                best_atom_map = dict(zip(ref_match, cand_match))

    if best_atom_map is None:
        raise ValueError("Could not align any MCS match combination")

    print(f"RDKit MCS mapped heavy atoms: {len(best_atom_map)}")
    print(f"Best MCS alignment RMSD: {best_rms:.3f} A")
    print("MCS SMARTS:", mcs.smartsString)

    return best_atom_map

def write_complex_pdb(protein_pdb, ligand_sdf, out_pdb, ligand_resname="LIG", chain_id="Z"):
    lig = Chem.SDMolSupplier(ligand_sdf, removeHs=False)[0]
    assert lig is not None, f"Could not read ligand SDF: {ligand_sdf}"
    assert lig.GetNumConformers() > 0, f"Ligand has no conformer: {ligand_sdf}"

    ligand_pdb_block = Chem.MolToPDBBlock(lig)

    ligand_lines = []
    serial = 1
    for line in ligand_pdb_block.splitlines():
        if line.startswith(("HETATM", "ATOM")):
            atom_name = line[12:16]
            resname = f"{ligand_resname:>3}"
            x = line[30:38]
            y = line[38:46]
            z = line[46:54]
            element = line[76:78].strip()
            if not element:
                element = atom_name.strip()[0]

            new_line = (
                f"HETATM{serial:5d} "
                f"{atom_name:<4}"
                f" "
                f"{resname:>3} "
                f"{chain_id}"
                f"{1:4d}"
                f"    "
                f"{x}{y}{z}"
                f"{1.00:6.2f}"
                f"{0.00:6.2f}"
                f"          "
                f"{element:>2}"
            )
            ligand_lines.append(new_line)
            serial += 1

    with open(protein_pdb, "r") as f:
        protein_lines = f.readlines()

    with open(out_pdb, "w") as f:
        for line in protein_lines:
            if not line.startswith("END"):
                f.write(line)
        for line in ligand_lines:
            f.write(line + "\n")
        f.write("END\n")

class RBFE(object):
    def __init__(self, target, protein_pdb, reference_ligand_sdf, reference_dg, lig_id=0):
        super().__init__()
        self.target = target
        self.protein_pdb = protein_pdb
        self.reference_ligand_sdf = reference_ligand_sdf
        self.reference_dg = reference_dg
        self.num_sub_proc = 2
        self.timeout = 60 * 60 * 12
        self.lig_id = lig_id
        config_path = Path(__file__).resolve().parent / "vina_boxes.json"
        with open(config_path, "r") as f:
            box_config = json.load(f)

        if target not in box_config:
            raise ValueError(f"Unknown target '{target}'. Available targets: {sorted(box_config)}")

        self.box_center = tuple(box_config[target]["box_center"])
        self.box_size = tuple(box_config[target]["box_size"])

        i = 0
        while True:
            tmp_dir = os.path.join(ROOT_DIR, f'docking/rbfe/{target}_{lig_id}_{i}')
            if not os.path.exists(tmp_dir):
                print(f'Docking tmp dir: {tmp_dir}')
                os.makedirs(tmp_dir)
                self.temp_dir = tmp_dir
                break
            i += 1




    def gen_3d(self, smi, ligand_mol_file):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smi}")

        mol = Chem.AddHs(mol)

        status = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        if status != 0:
            raise ValueError(f"RDKit embedding failed for: {smi}")

        AllChem.UFFOptimizeMolecule(mol)

        if ligand_mol_file.endswith(".sdf"):
            writer = Chem.SDWriter(ligand_mol_file)
            writer.write(mol)
            writer.close()
        elif ligand_mol_file.endswith(".mol"):
            Chem.MolToMolFile(mol, ligand_mol_file)
        else:
            raise ValueError(f"Unsupported output format: {ligand_mol_file}")



    def align_in_site(self, ligand_sdf, placed_ligand_sdf):
        ref_rdkit = Chem.SDMolSupplier(self.reference_ligand_sdf, removeHs=False)[0]
        cand0 = Chem.SDMolSupplier(ligand_sdf, removeHs=False)[0]

        if ref_rdkit is None:
            raise ValueError(f"Could not read reference ligand: {self.reference_ligand_sdf}")
        if cand0 is None:
            raise ValueError(f"Could not read candidate ligand: {ligand_sdf}")

        Chem.SanitizeMol(ref_rdkit)
        Chem.SanitizeMol(cand0)
        assert_reasonable_ligand_geometry(cand0)

        ref_noh = Chem.RemoveHs(ref_rdkit)

        cand = Chem.Mol(cand0)
        cand.RemoveAllConformers()

        params = AllChem.ETKDGv3()
        params.randomSeed = 0xF00D
        params.pruneRmsThresh = 0.25
        params.useRandomCoords = True

        conf_ids = list(AllChem.EmbedMultipleConfs(cand, numConfs=100, params=params))
        if len(conf_ids) == 0:
            raise RuntimeError("REJECTED: RDKit conformer generation failed")

        max_clash_score = 20.0
        max_bad_contacts = 20
        min_allowed_dist = 1.00
        max_allowed_anchor_rms = 0.5

        best = None
        best_rank = None
        best_info = None

        for conf_id in conf_ids:
            cand_conf = Chem.Mol(cand)
            conf = cand.GetConformer(conf_id)

            cand_conf.RemoveAllConformers()
            cand_conf.AddConformer(conf, assignId=True)

            try:
                rdkit_atom_map = get_rdkit_mcs_mapping_from_mols(ref_rdkit, cand_conf)
                cand_noh = Chem.RemoveHs(cand_conf)

                # Build the largest connected ring-only component from the MCS mapping.
                # This is the rigid anchor -- it excludes atoms that span rotatable bonds.
                mapped_ref_ring = {
                    idx for idx in rdkit_atom_map
                    if ref_noh.GetAtomWithIdx(idx).IsInRing()
                }

                adj = {idx: set() for idx in mapped_ref_ring}
                for bond in ref_noh.GetBonds():
                    i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                    if bond.IsInRing() and i in mapped_ref_ring and j in mapped_ref_ring:
                        adj[i].add(j)
                        adj[j].add(i)

                visited = set()
                components = []
                for start in mapped_ref_ring:
                    if start in visited:
                        continue
                    comp = []
                    stack = [start]
                    while stack:
                        node = stack.pop()
                        if node in visited:
                            continue
                        visited.add(node)
                        comp.append(node)
                        stack.extend(adj[node] - visited)
                    components.append(comp)

                anchor = max(components, key=len) if components else list(rdkit_atom_map.keys())
                anchor_map_tuples = [(rdkit_atom_map[ref_idx], ref_idx) for ref_idx in anchor]

                if len(anchor_map_tuples) < 3:
                    raise RuntimeError("MCS too small for reference alignment")

                # Align on rigid core only, but apply transform to H-containing mol
                rms, transform = AllChem.GetAlignmentTransform(cand_noh, ref_noh, atomMap=anchor_map_tuples)
                AllChem.TransformMol(cand_conf, transform)
                assert_reasonable_ligand_geometry(cand_conf)

            except Exception as e:
                print(f"aligned_conf={conf_id} failed alignment/geometry: {e}")
                continue

            # Measure max deviation across ALL mapped atoms (not just anchor).
            # This is what determines simulation stability.
            cand_noh_aligned = Chem.RemoveHs(cand_conf)
            max_mapped_dev = max(
                np.linalg.norm(
                    np.array(cand_noh_aligned.GetConformer().GetAtomPosition(cand_idx)) -
                    np.array(ref_noh.GetConformer().GetAtomPosition(ref_idx))
                )
                for ref_idx, cand_idx in rdkit_atom_map.items()
            )

            clash_score, n_bad, min_dist = protein_ligand_clash_score(
                self.protein_pdb,
                cand_conf,
            )

            print(
                f"aligned_conf={conf_id} "
                f"anchor_heavy={len(anchor)} "
                f"mapped_heavy={len(rdkit_atom_map)} "
                f"anchor_rms={rms:.3f} "
                f"max_mapped_dev={max_mapped_dev:.3f} "
                f"clash_score={clash_score:.3f} "
                f"n_bad={n_bad} "
                f"min_dist={min_dist:.3f}"
            )

            if min_dist < min_allowed_dist:
                print('failed mindist')
                continue
            if n_bad > max_bad_contacts:
                print('failed max bad')
                continue
            if clash_score > max_clash_score:
                print('failed clash')
                continue
            if rms > max_allowed_anchor_rms:
                print('failed anchor rms')
                continue

            # Rank by mapped deviation first, then clash quality
            rank = (max_mapped_dev, clash_score, n_bad)

            if best_rank is None or rank < best_rank:
                best = Chem.Mol(cand_conf)
                best_rank = rank
                best_info = (conf_id, rms, max_mapped_dev, clash_score, n_bad, min_dist)

        if best is None:
            raise RuntimeError("REJECTED: no reference-aligned conformer passed clash filters")

        conf_id, rms, max_mapped_dev, clash_score, n_bad, min_dist = best_info

        print(
            "selected reference-aligned conformer:",
            f"conf_id={conf_id}",
            f"anchor_rms={rms:.3f}",
            f"max_mapped_dev={max_mapped_dev:.3f}",
            f"clash_score={clash_score:.3f}",
            f"n_bad={n_bad}",
            f"min_dist={min_dist:.3f}",
        )

        best.SetProp("_Name", cand0.GetProp("_Name") if cand0.HasProp("_Name") else "candidate")

        writer = Chem.SDWriter(placed_ligand_sdf)
        writer.write(best)
        writer.close()

        reread = Chem.SDMolSupplier(placed_ligand_sdf, removeHs=False)[0]
        if reread is None:
            raise ValueError(f"Could not reread placed ligand: {placed_ligand_sdf}")

        Chem.SanitizeMol(reread)
        assert_reasonable_ligand_geometry(reread)

        return placed_ligand_sdf



    def place_in_site(self, ligand_sdf, placed_ligand_sdf):
        """
        Vina-based placement with minimal post-processing.

        Vina/OpenBabel provides docked coordinates.
        Original RDKit molecule provides the correct bond structure.
        No manual coordinate transfer by atom index.
        """

        receptor_file = os.path.join(ROOT_DIR, f"docking/{self.target}.pdbqt")
        vina_program = os.path.join(ROOT_DIR, "docking/qvina02")
        debug_dir = Path(ROOT_DIR) / "debug_pdbs"
        debug_dir.mkdir(parents=True, exist_ok=True)

        job_dir = os.path.dirname(placed_ligand_sdf)
        ligand_pdbqt = os.path.join(job_dir, "ligand.pdbqt")
        docked_pdbqt = os.path.join(job_dir, "ligand_docked.pdbqt")

        original = Chem.SDMolSupplier(ligand_sdf, removeHs=False)[0]
        if original is None:
            raise ValueError(f"Could not read ligand SDF: {ligand_sdf}")
        if original.GetNumConformers() == 0:
            raise ValueError(f"Input ligand has no conformer: {ligand_sdf}")

        # print_bond_lengths("original ligand_sdf", original)



        Chem.SanitizeMol(original)
        assert_reasonable_ligand_geometry(original)
        # original_noh = Chem.RemoveHs(original)
        # Chem.SanitizeMol(original_noh)

        _write_indexed_pdbqt(ligand_sdf, ligand_pdbqt)

        seed = 1000

        run_line = (
            f"{vina_program} "
            f"--receptor {receptor_file} "
            f"--ligand {ligand_pdbqt} "
            f"--out {docked_pdbqt} "
            f"--center_x {self.box_center[0]} "
            f"--center_y {self.box_center[1]} "
            f"--center_z {self.box_center[2]} "
            f"--size_x {self.box_size[0]} "
            f"--size_y {self.box_size[1]} "
            f"--size_z {self.box_size[2]} "
            f"--cpu 2 "
            f"--num_modes 100 "
            f"--exhaustiveness 32 "
            f"--energy_range 10 "
            f"--seed {seed}"
        )

        result = subprocess.check_output(
            run_line.split(),
            stderr=subprocess.STDOUT,
            timeout=300,
            universal_newlines=True,
        )

        affinities = []
        check = False

        for line in result.split("\n"):
            if line.startswith("-----+"):
                check = True
                continue

            if not check:
                continue

            if line.startswith("Writing output") or line.startswith("Refine time"):
                break

            parts = line.strip().split()
            if len(parts) < 2 or not parts[0].isdigit():
                break

            affinities.append(float(parts[1]))

        if len(affinities) == 0:
            raise ValueError("Docking produced no poses")

        pdbqt_poses = _read_pdbqt_poses(docked_pdbqt)

        print(
            f"Vina produced {len(pdbqt_poses)} pdbqt poses and "
            f"{len(affinities)} affinities"
        )

        if len(affinities) == 0:
            raise ValueError("Docking produced no poses")

        best = None
        best_rank = None

        max_clash_score = 10.0
        max_bad_contacts = 20
        min_allowed_dist = 1.00
        for i, pose_coords in enumerate(pdbqt_poses):
            affinity = affinities[i] if i < len(affinities) else affinities[-1]

            try:
                repaired = _repair_vina_pose_with_original_bonds_from_coords(
                    original, pose_coords
                )

            except Exception as e:
                print(f"docked_pose={i} failed: {e}")
                continue

            clash_score, n_bad, min_dist = protein_ligand_clash_score(
                self.protein_pdb,
                repaired,
            )

            print(
                f"docked_pose={i} "
                f"affinity={affinity:.3f} "
                f"clash_score={clash_score:.3f} "
                f"n_bad={n_bad} "
                f"min_dist={min_dist:.3f}"
            )

            if min_dist < min_allowed_dist:
                print('min dist failure')
                continue
            if clash_score > max_clash_score:
                print('clash score failure')
                continue

            rank = (clash_score, n_bad, affinity)

            if best_rank is None or rank < best_rank:
                best = Chem.Mol(repaired)
                best_rank = rank

        if best is None:
            raise ValueError("All Vina poses failed repair or clash filters")

        # print_bond_lengths("selected best before final geometry assert", best)

        assert_reasonable_ligand_geometry(best)

        clash_score, n_bad, min_dist = protein_ligand_clash_score(self.protein_pdb, best)

        print(
            "selected Vina placement:",
            f"clash_score={clash_score:.3f}",
            f"n_bad={n_bad}",
            f"min_dist={min_dist:.3f}",
        )

        if original.HasProp("_Name"):
            best.SetProp("_Name", original.GetProp("_Name"))
        else:
            best.SetProp("_Name", "candidate")

        writer = Chem.SDWriter(placed_ligand_sdf)
        writer.write(best)
        writer.close()

        reread = Chem.SDMolSupplier(placed_ligand_sdf, removeHs=False)[0]
        if reread is None:
            raise ValueError(f"Could not reread placed ligand: {placed_ligand_sdf}")

        Chem.SanitizeMol(reread)

        assert_reasonable_ligand_geometry(reread)


        return placed_ligand_sdf





    def build_transformation(self, placed_ligand_sdf, out_dir):
        """
        Build the two OpenFE RBFE transformations for a single ligand pair:
          - solvent leg
          - complex leg
        """
        os.makedirs(out_dir, exist_ok=True)

        # ---------------------------
        # 1. Load ligands from SDF
        # ---------------------------
        ref_rdkit = Chem.SDMolSupplier(self.reference_ligand_sdf, removeHs=False)[0]
        cand_rdkit = Chem.SDMolSupplier(placed_ligand_sdf, removeHs=False)[0]

        if ref_rdkit is None:
            raise ValueError(f"Could not read reference ligand: {self.reference_ligand_sdf}")
        if cand_rdkit is None:
            raise ValueError(f"Could not read candidate ligand: {placed_ligand_sdf}")

        ref_name = ref_rdkit.GetProp("_Name") if ref_rdkit.HasProp("_Name") else "reference"
        cand_name = cand_rdkit.GetProp("_Name") if cand_rdkit.HasProp("_Name") else "candidate"

        debug_dir = Path(ROOT_DIR) / "debug_pdbs"
        debug_dir.mkdir(parents=True, exist_ok=True)

        rdkit_atom_map = get_rdkit_mcs_mapping_from_mols(ref_rdkit, cand_rdkit)

        atom_map_tuples = [(cand_idx, ref_idx) for ref_idx, cand_idx in rdkit_atom_map.items()]

        if len(atom_map_tuples) < 3:
            raise ValueError("MCS too small for 3D alignment")

        rms = AllChem.AlignMol(cand_rdkit, ref_rdkit, atomMap=atom_map_tuples)
        print(f"Aligned candidate to reference. MCS RMSD: {rms:.3f} A")

        conf_ref = ref_rdkit.GetConformer()
        conf_cand = cand_rdkit.GetConformer()

        # max_dev = 0.0
        # for ref_idx, cand_idx in rdkit_atom_map.items():
        #     p1 = conf_ref.GetAtomPosition(ref_idx)
        #     p2 = conf_cand.GetAtomPosition(cand_idx)

        #     dist = p1.Distance(p2)
        #     max_dev = max(max_dev, dist)

        #     if dist > 1.0:
        #         print(f"CRITICAL: Atom pair ({ref_idx}:{cand_idx}) deviates by {dist:.3f} A")

        # if max_dev > 1.5:
        #     raise RuntimeError(
        #         f"REJECTED: Max deviation {max_dev:.3f} A exceeds 1.5 A stability threshold."
        #     )

        # IMPORTANT:
        # Make OpenFE components AFTER alignment, so cand_charged uses aligned cand_rdkit.
        ref = openfe.SmallMoleculeComponent(ref_rdkit, name=ref_name)
        cand = openfe.SmallMoleculeComponent(cand_rdkit, name=cand_name)

        # ---------------------------
        # 2. Assign charges once
        # ---------------------------
        charge_settings = OpenFFPartialChargeSettings(
            partial_charge_method="am1bcc",
            off_toolkit_backend="ambertools",
        )

        charged = bulk_assign_partial_charges(
            molecules=[ref, cand],
            overwrite=True,
            method=charge_settings.partial_charge_method,
            toolkit_backend=charge_settings.off_toolkit_backend,
            generate_n_conformers=charge_settings.number_of_conformers,
            nagl_model=charge_settings.nagl_model,
            processors=1,
        )

        ref_charged, cand_charged = charged

        # ---------------------------
        # 3. Build mapping
        # ---------------------------
        mapping = openfe.LigandAtomMapping(
            componentA=ref_charged,
            componentB=cand_charged,
            componentA_to_componentB=rdkit_atom_map,
        )

        # ---------------------------
        # 4. Build components
        # ---------------------------
        solvent = openfe.SolventComponent()
        protein = openfe.ProteinComponent.from_pdb_file(self.protein_pdb)

        aligned_cand_sdf = str(debug_dir / "aligned_candidate_for_openfe.sdf")
        writer = Chem.SDWriter(aligned_cand_sdf)
        writer.write(cand_rdkit)
        writer.close()

        write_complex_pdb(
            self.protein_pdb,
            aligned_cand_sdf,
            str(debug_dir / "08_cand_complex_preview.pdb"),
        )

        # ---------------------------
        # 5. Protocols
        # ---------------------------
        self.solvent_protocol = self._make_rfe_protocol(smoke=False)
        self.complex_protocol = self._make_rfe_protocol(smoke=False)

        # ---------------------------
        # 6. Chemical systems
        # ---------------------------
        solvent_A = openfe.ChemicalSystem(
            {"ligand": ref_charged, "solvent": solvent},
            name=f"{ref_name}_solvent",
        )
        solvent_B = openfe.ChemicalSystem(
            {"ligand": cand_charged, "solvent": solvent},
            name=f"{cand_name}_solvent",
        )

        complex_A = openfe.ChemicalSystem(
            {"ligand": ref_charged, "solvent": solvent, "protein": protein},
            name=f"{ref_name}_complex",
        )
        complex_B = openfe.ChemicalSystem(
            {"ligand": cand_charged, "solvent": solvent, "protein": protein},
            name=f"{cand_name}_complex",
        )

        # ---------------------------
        # 7. Transformations
        # ---------------------------
        solvent_transformation = openfe.Transformation(
            stateA=solvent_A,
            stateB=solvent_B,
            mapping=mapping,
            protocol=self.solvent_protocol,
            name=f"rbfe_{ref_name}_to_{cand_name}_solvent",
        )

        complex_transformation = openfe.Transformation(
            stateA=complex_A,
            stateB=complex_B,
            mapping=mapping,
            protocol=self.complex_protocol,
            name=f"rbfe_{ref_name}_to_{cand_name}_complex",
        )

        # ---------------------------
        # 8. Write JSON
        # ---------------------------
        solvent_json = os.path.join(out_dir, f"{solvent_transformation.name}.json")
        complex_json = os.path.join(out_dir, f"{complex_transformation.name}.json")

        solvent_transformation.to_json(solvent_json)
        complex_transformation.to_json(complex_json)

        return {
            "solvent_transformation": solvent_transformation,
            "complex_transformation": complex_transformation,
            "solvent_json": solvent_json,
            "complex_json": complex_json,
            "candidate_name": cand_name,
            "reference_name": ref_name,
        }

    def run_rbfe(self, solvent_transformation, complex_transformation, run_dir):
        os.makedirs(run_dir, exist_ok=True)

        if isinstance(solvent_transformation, (str, os.PathLike)):
            solvent_transformation = openfe.Transformation.from_json(str(solvent_transformation))
        if isinstance(complex_transformation, (str, os.PathLike)):
            complex_transformation = openfe.Transformation.from_json(str(complex_transformation))

        solvent_dag = solvent_transformation.create()
        complex_dag = complex_transformation.create()

        solvent_leg_dir = os.path.join(run_dir, "solvent")
        complex_leg_dir = os.path.join(run_dir, "complex")
        os.makedirs(solvent_leg_dir, exist_ok=True)
        os.makedirs(complex_leg_dir, exist_ok=True)

        complex_dag_result = execute_DAG(
            complex_dag,
            shared_basedir=Path(complex_leg_dir),
            scratch_basedir=Path(complex_leg_dir),
            keep_shared=True,
            keep_scratch=True,
        )
        solvent_dag_result = execute_DAG(
            solvent_dag,
            shared_basedir=Path(solvent_leg_dir),
            scratch_basedir=Path(solvent_leg_dir),
            keep_shared=True,
            keep_scratch=True,
        )

        solvent_result = self.solvent_protocol.gather([solvent_dag_result])
        complex_result = self.complex_protocol.gather([complex_dag_result])
        dg_solvent = solvent_result.get_estimate()
        dg_complex = complex_result.get_estimate()


        dg_solvent_val = dg_solvent.to(unit.kilocalorie_per_mole).magnitude
        dg_complex_val = dg_complex.to(unit.kilocalorie_per_mole).magnitude

        ddg_bind_val = dg_complex_val - dg_solvent_val


        # --- ADD THIS BLOCK ---
        result_dict = {
            "dg_solvent": float(dg_solvent_val),
            "dg_complex": float(dg_complex_val),
            "ddg_bind": float(ddg_bind_val),
        }

        # save in BOTH dirs so each leg is self-contained (optional but useful)
        with open(Path(solvent_leg_dir) / "final_result.json", "w") as f:
            json.dump(result_dict, f, indent=2)

        with open(Path(complex_leg_dir) / "final_result.json", "w") as f:
            json.dump(result_dict, f, indent=2)
        # --- END BLOCK ---


        return float(ddg_bind_val)

    def predict(self, smiles_list):
        """
        input: SMILES list
        output: RBFE ddG list corresponding to input order

        Convention:
          more negative = better relative binding vs reference
        """
        scores = []

        for idx, smi in enumerate(smiles_list):
            job_dir = os.path.join(self.temp_dir, f"job_{idx}")
            os.makedirs(job_dir, exist_ok=True)

            mol0 = Chem.MolFromSmiles(smi)

            dbg("input", mol0)
            ligand_sdf = os.path.join(job_dir, "ligand.sdf")
            placed_sdf = os.path.join(job_dir, "ligand_placed.sdf")
            transform_dir = os.path.join(job_dir, "transformations")
            run_dir = os.path.join(job_dir, "runs")
            self.gen_3d(smi, ligand_sdf)
            dbg_sdf("after gen_3d", ligand_sdf)


            transformation_dict = None

            try:
                self.align_in_site(ligand_sdf, placed_sdf)

                transformation_dict = self.build_transformation(
                    placed_sdf,
                    transform_dir,
                )

            except RuntimeError as e:
                if "REJECTED" not in str(e) and "CRITICAL" not in str(e):
                    raise

                print(f"Reference-aligned placement failed RBFE check: {e}")
                print("Trying Vina placement...")

                self.place_in_site(ligand_sdf, placed_sdf)

                transformation_dict = self.build_transformation(
                    placed_sdf,
                    transform_dir,
                )

            solvent_transformation = transformation_dict['solvent_transformation']
            complex_transformation = transformation_dict['complex_transformation']

            result = self.run_rbfe(
                solvent_transformation,
                complex_transformation,
                run_dir
            )

            scores.append(result)

        return scores

    def _make_rfe_protocol(self, smoke=False):
        from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol

        settings = RelativeHybridTopologyProtocol.default_settings()
        platform_name = _pick_openmm_platform()

        settings.engine_settings.compute_platform = platform_name
        # settings.integrator_settings.timestep = 2.0 * unit.femtosecond
        n_w = 16
        settings.lambda_settings.lambda_windows = n_w
        settings.simulation_settings.n_replicas = n_w

        if smoke:

            settings.protocol_repeats = 1
            settings.simulation_settings.minimization_steps = 100
            settings.simulation_settings.equilibration_length = 2.5 * unit.picosecond
            settings.simulation_settings.production_length = 5 * unit.picosecond


            # optional: write checkpoints/results very frequently
            settings.output_settings.checkpoint_interval = 5 * unit.picosecond


        return RelativeHybridTopologyProtocol(settings)

    def __del__(self):
        # if os.path.exists(self.temp_dir):
        #     rmtree(self.temp_dir)
        #     print(f'{self.temp_dir} removed')
        pass
