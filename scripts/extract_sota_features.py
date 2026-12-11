import os

import time
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, MACCSkeys, AllChem

t0 = time.time()
ROOT = Path(os.environ.get("CYC_GBE_ROOT", str(Path(__file__).resolve().parent.parent)))
df_s = pd.read_csv(ROOT / "bundle/20261114/cpmp_assets/shared/structures.csv")
df_md = pd.read_csv(ROOT / "md_3d_features.csv").set_index("entity_id")

AMIDE_PAT = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")
NME_AMIDE_PAT = Chem.MolFromSmarts("[NX3;H0]([CH3])[CX3](=[OX1])")

eids = []
fp_r1, fp_r2, fp_r3, fp_maccs, fp_ap = [], [], [], [], []
tab_rows = []

for _, row in df_s.iterrows():
    eid = row["entity_id"]
    smi = row["canonical_isomeric_smiles"]
    mol = Chem.MolFromSmiles(smi)
    eids.append(eid)

    # Multi-scale chiral Morgan + MACCS + AtomPair
    fp_r1.append(np.asarray(AllChem.GetMorganFingerprintAsBitVect(mol, 1, nBits=512, useChirality=True), dtype=np.uint8))
    fp_r2.append(np.asarray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048, useChirality=True), dtype=np.uint8))
    fp_r3.append(np.asarray(AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=1024, useChirality=True), dtype=np.uint8))
    fp_maccs.append(np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8))
    fp_ap.append(np.asarray(rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=1024), dtype=np.uint8))

    # 8 base + 10 macrocycle descriptors
    mw = Descriptors.MolWt(mol)
    emw = Descriptors.ExactMolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    rotb = rdMolDescriptors.CalcNumRotatableBonds(mol)
    chg = float(Chem.GetFormalCharge(mol))

    ri = mol.GetRingInfo()
    max_ring = max((len(r) for r in ri.AtomRings()), default=0)
    n_amides = len(mol.GetSubstructMatches(AMIDE_PAT))
    n_nme = len(mol.GetSubstructMatches(NME_AMIDE_PAT))
    nme_frac = n_nme / max(n_amides, 1)

    # Chameleonic 3D/MD delta features
    md = df_md.loc[eid] if eid in df_md.index else {}
    def g(k):
        v = md.get(k, np.nan) if isinstance(md, (dict, pd.Series)) else np.nan
        return np.nan if pd.isna(v) else float(v)

    s3_w = g("计算_静态3D_PSA_水")
    s3_c = g("计算_静态3D_PSA_氯仿")
    d_s3 = (s3_w - s3_c) if (np.isfinite(s3_w) and np.isfinite(s3_c)) else np.nan
    d_rg = g("MD特征_md_water__Rg_heavy_equal_A__mean") - g("MD特征_md_hexane__Rg_heavy_equal_A__mean")
    d_sasa = g("MD特征_md_water__heavy_atom_SASA_A2__mean") - g("MD特征_md_hexane__heavy_atom_SASA_A2__mean")
    d_psasa = g("MD特征_md_water__NOS_heavy_atom_SASA_A2__mean") - g("MD特征_md_hexane__NOS_heavy_atom_SASA_A2__mean")
    d_pfrac = g("MD特征_md_water__NOS_heavy_atom_SASA_fraction__mean") - g("MD特征_md_hexane__NOS_heavy_atom_SASA_fraction__mean")
    d_imhb = g("MD特征_md_hexane__DA_nonlocal_contact_le3p5A_count__mean") - g("MD特征_md_water__DA_nonlocal_contact_le3p5A_count__mean")
    d_cis = g("MD特征_md_hexane__amide_local_near_cis_fraction__mean") - g("MD特征_md_water__amide_local_near_cis_fraction__mean")

    tab_rows.append({
        "entity_id": eid,
        "MolWt": mw, "ExactMolWt": emw, "MolLogP": logp, "TPSA": tpsa,
        "HBD": hbd, "HBA": hba, "RotB": rotb, "Charge": chg,
        "RingCount": ri.NumRings(), "MaxRingSize": max_ring,
        "AromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "AliphaticRings": rdMolDescriptors.CalcNumAliphaticRings(mol),
        "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
        "NumAmides": n_amides, "NumNMeAmides": n_nme, "NMeFrac": nme_frac,
        "HBD_per_TPSA": hbd / max(tpsa, 1.0), "HeavyAtoms": mol.GetNumHeavyAtoms(),
        "Static3D_PSA_chcl3": s3_c, "dStatic3D_PSA": d_s3,
        "dMD_Rg": d_rg, "dMD_SASA": d_sasa, "dMD_PolarSASA": d_psasa,
        "dMD_PolarSASA_frac": d_pfrac, "dMD_IMHB": d_imhb, "dMD_CisAmide": d_cis,
    })

np.savez_compressed(
    ROOT / "sota_fps.npz",
    entity_ids=np.array(eids),
    fp_r1=np.vstack(fp_r1),
    fp_r2=np.vstack(fp_r2),
    fp_r3=np.vstack(fp_r3),
    fp_maccs=np.vstack(fp_maccs),
    fp_ap=np.vstack(fp_ap),
)
pd.DataFrame(tab_rows).to_csv(ROOT / "sota_tabular_26.csv", index=False)
print(f"Extracted SOTA features for {len(eids)} mols in {time.time()-t0:.1f}s")
