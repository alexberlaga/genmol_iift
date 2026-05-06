# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# This file has been modified from MOOD.
#
# Source:
# https://github.com/SeulLee05/MOOD/blob/main/scorer/docking.py
#
# The license for the original version of this file can be
# found in LICENSE/3rd_party/LICENSE_MOOD.
# The modifications to this file are subject to the same license.
# ---------------------------------------------------------------

import os
from shutil import rmtree
from multiprocessing import Manager
from multiprocessing import Process
from multiprocessing import Queue
import subprocess
from openbabel import pybel
from rdkit import Chem
from rdkit.Chem import AllChem, rdFMCS, rdMolAlign
import json
from pathlib import Path
import openfe
from openff.units import unit
from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol
from openfe.protocols.openmm_utils.omm_settings import OpenFFPartialChargeSettings
from openfe.protocols.openmm_utils.charge_generation import bulk_assign_partial_charges

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


class RBFE(object):
    def __init__(self, target):
        super().__init__()

        
        self.vina_program = os.path.join(ROOT_DIR, 'docking/qvina02')
        self.receptor_file = os.path.join(ROOT_DIR, f'docking/{target}.pdbqt')
        self.exhaustiveness = 1
        self.num_sub_proc = 10
        self.num_cpu_dock = 5
        self.num_modes = 10
        self.timeout_gen3d = 30
        self.timeout_dock = 100

        i = 0
        while True:
            tmp_dir = os.path.join(ROOT_DIR, f'docking/tmp/tmp{i}')
            if not os.path.exists(tmp_dir):
                print(f'Docking tmp dir: {tmp_dir}')
                os.makedirs(tmp_dir)
                self.temp_dir = tmp_dir
                break
            i += 1

    # def gen_3d(self, smi, ligand_mol_file):
    #     """
    #         generate initial 3d conformation from SMILES
    #         input :
    #             SMILES string
    #             ligand_mol_file (output file)
    #     """
    #     run_line = 'obabel -:%s --gen3D -O %s' % (smi, ligand_mol_file)
    #     result = subprocess.check_output(run_line.split(),
    #                                      stderr=subprocess.STDOUT,
    #                                      timeout=self.timeout_gen3d, universal_newlines=True)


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

    


    def place_in_site(self, ligand_sdf, placed_ligand_sdf):
        """
        Place a candidate ligand into the binding site by constraining it to the
        bound reference ligand pose.
    
        Inputs
        ------
        ligand_sdf : str
            Path to candidate ligand SDF (already has 3D coordinates).
        placed_ligand_sdf : str
            Output SDF path for the placed/aligned ligand.
    
        Requirements
        ------------
        self.reference_ligand_sdf : str
            SDF containing the bound reference ligand pose for this target.
    
        Notes
        -----
        - This is a pose-transfer / core-constrained placement step, not docking.
        - Best for RBFE / congeneric series.
        - If the candidate does not share a reasonable core with the reference,
          this should fail rather than quietly inventing a bad pose.
        """
        ref = Chem.SDMolSupplier(self.reference_ligand_sdf, removeHs=False)[0]
        lig = Chem.SDMolSupplier(ligand_sdf, removeHs=False)[0]
    
        if ref is None:
            raise ValueError(f"Could not read reference ligand: {self.reference_ligand_sdf}")
        if lig is None:
            raise ValueError(f"Could not read candidate ligand: {ligand_sdf}")
        if ref.GetNumConformers() == 0:
            raise ValueError("Reference ligand has no 3D conformer")
        if lig.GetNumConformers() == 0:
            raise ValueError("Candidate ligand has no 3D conformer")
    
        # Find a chemically reasonable common core
        mcs_params = rdFMCS.MCSParameters()
        mcs_params.AtomCompare = rdFMCS.AtomCompare.CompareElements
        mcs_params.BondCompare = rdFMCS.BondCompare.CompareOrder
        mcs_params.RingMatchesRingOnly = True
        mcs_params.CompleteRingsOnly = True
        mcs_params.MatchValences = False
        mcs_params.Timeout = 10
    
        mcs = rdFMCS.FindMCS([ref, lig], mcs_params)
        if not mcs.smartsString:
            raise ValueError("No MCS found between candidate and reference ligand")
    
        core = Chem.MolFromSmarts(mcs.smartsString)
        if core is None:
            raise ValueError("Failed to build MCS core from SMARTS")
    
        ref_match = ref.GetSubstructMatch(core)
        lig_match = lig.GetSubstructMatch(core)
    
        if not ref_match or not lig_match:
            raise ValueError("Failed to map MCS onto reference/candidate")
    
        # Require a minimally meaningful shared core
        if len(ref_match) < 8:
            raise ValueError(
                f"Shared core too small for reliable pose transfer ({len(ref_match)} atoms)"
            )
    
        # Constrained embed candidate using the bound reference geometry
        # This uses the reference coordinates to steer the common core.
        placed = Chem.Mol(lig)
        placed = AllChem.ConstrainedEmbed(
            placed,
            ref,
            atomMap=list(zip(lig_match, ref_match)),
            randomseed=0xF00D,
            useTethers=True,
        )
    
        # Final rigid alignment on the matched core
        atom_map = list(zip(lig_match, ref_match))
        rdMolAlign.AlignMol(placed, ref, atomMap=atom_map)
    
        # Preserve a useful name
        if lig.HasProp("_Name"):
            placed.SetProp("_Name", lig.GetProp("_Name"))
    
        writer = Chem.SDWriter(placed_ligand_sdf)
        writer.write(placed)
        writer.close()

    def build_transformation(self, placed_ligand_sdf, out_dir):
        """
        Build the two OpenFE RBFE transformations for a single ligand pair:
          - solvent leg
          - complex leg
    
        Inputs
        ------
        placed_ligand_sdf : str
            Candidate ligand already placed in the binding site.
        out_dir : str
            Directory where transformation JSON files will be written.
    
        Returns
        -------
        dict with keys:
            "solvent_json"
            "complex_json"
            "candidate_name"
            "reference_name"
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
    
        ref = openfe.SmallMoleculeComponent.from_rdkit(ref_rdkit)
        cand = openfe.SmallMoleculeComponent.from_rdkit(cand_rdkit)
    
        # ---------------------------
        # 2. Assign charges once
        # ---------------------------
        charge_settings = OpenFFPartialChargeSettings(
            partial_charge_method="am1bcc",
            off_toolkit_backend="ambertools",
        )
    
        charged = bulk_assign_partial_charges(
            molecules=[ref, cand],
            overwrite=False,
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
        mapper = openfe.LomapAtomMapper(max3d=1.0, element_change=False)
        mappings = list(mapper.suggest_mappings(ref_charged, cand_charged))
        if len(mappings) == 0:
            raise ValueError("No OpenFE atom mapping found between reference and candidate")
    
        # take the first mapping for now; later you can score/select among them
        mapping = mappings[0]
    
        # ---------------------------
        # 4. Build components
        # ---------------------------
        solvent = openfe.SolventComponent()
        protein = openfe.ProteinComponent.from_pdb_file(self.protein_pdb)
    
        # ---------------------------
        # 5. Protocols
        # ---------------------------
        solvent_protocol = RelativeHybridTopologyProtocol(
            RelativeHybridTopologyProtocol.default_settings()
        )
    
        complex_settings = RelativeHybridTopologyProtocol.default_settings()
        complex_settings.solvation_settings.solvent_padding = 1.0 * unit.nanometer
        complex_protocol = RelativeHybridTopologyProtocol(complex_settings)
    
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
            protocol=solvent_protocol,
            name=f"rbfe_{ref_name}_to_{cand_name}_solvent",
        )
    
        complex_transformation = openfe.Transformation(
            stateA=complex_A,
            stateB=complex_B,
            mapping=mapping,
            protocol=complex_protocol,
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
            "solvent_json": solvent_json,
            "complex_json": complex_json,
            "candidate_name": cand_name,
            "reference_name": ref_name,
        }

    def run_rbfe(self, transformation_json, results_json, work_dir):
        ...

    def parse_result(self, results_json):
        ...

    def predict(self, smiles_list):
        """
            input SMILES list
            output affinity list corresponding to the SMILES list
            if docking is fail, docking score is 99.9
        """
        data = list(enumerate(smiles_list))
        q1 = Queue()
        manager = Manager()
        return_dict = manager.dict()
        proc_master = Process(target=self.creator,
                              args=(q1, data, self.num_sub_proc))
        proc_master.start()

        procs = []
        for sub_id in range(0, self.num_sub_proc):
            proc = Process(target=self.docking_subprocess,
                           args=(q1, return_dict, sub_id))
            procs.append(proc)
            proc.start()

        q1.close()
        q1.join_thread()
        proc_master.join()
        for proc in procs:
            proc.join()
        keys = sorted(return_dict.keys())
        affinity_list = list()
        for key in keys:
            affinity = return_dict[key]
            affinity_list += [affinity]
        return affinity_list
    
    def __del__(self):
        if os.path.exists(self.temp_dir):
            rmtree(self.temp_dir)
            print(f'{self.temp_dir} removed')
