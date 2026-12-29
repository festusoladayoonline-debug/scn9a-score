import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, Crippen, Lipinski, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")

# ECFP4 via the current generator API. The old
# AllChem.GetMorganFingerprintAsBitVect is deprecated in RDKit >=2025 and
# prints DEPRECATION WARNINGs into every log; bit-for-bit identical output
# (verified locally, RDKit 2026.09.3).
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
def fingerprint(mol):
    """ECFP4 2048-bit ExplicitBitVect for an RDKit mol."""
    return _MORGAN.GetFingerprint(mol)
def fingerprint_smiles(smi):
    m = Chem.MolFromSmiles(smi)
    assert m is not None, f"invalid SMILES for fingerprint: {smi}"
    return fingerprint(m)

def _desc(m):
    return [Descriptors.MolWt(m),Crippen.MolLogP(m),rdMolDescriptors.CalcTPSA(m),
        Lipinski.NumHDonors(m),Lipinski.NumHAcceptors(m),Lipinski.NumRotatableBonds(m),
        rdMolDescriptors.CalcNumAromaticRings(m),rdMolDescriptors.CalcNumAliphaticRings(m),
        Descriptors.FractionCSP3(m),rdMolDescriptors.CalcNumAmideBonds(m),
        Chem.GetFormalCharge(m),m.GetNumHeavyAtoms()]
DESC_NAMES=["MW","logP","TPSA","HBD","HBA","RotB","AromRings","AliphRings","FracCSP3","AmideBonds","Charge","HeavyAtoms"]
def featurise(smiles_list):
    X=[]; bad=[]
    for i,s in enumerate(smiles_list):
        m=Chem.MolFromSmiles(s)
        if m is None: bad.append(i); X.append(None); continue
        fp=np.array(fingerprint(m),dtype=np.float32)
        d=np.array(_desc(m),dtype=np.float32)
        assert np.isfinite(d).all(), f"non-finite descriptor {s} {d}"
        X.append(np.concatenate([fp,d]))
    return X,bad

def standardise_mol(smi):
    """Same standardisation as curation (Cleanup -> FragmentParent ->
    Uncharger). Triage MUST use this too: otherwise a generated salt/
    protonation variant of a known compound counts as novel and its QSAR
    features are off-distribution vs the standardised training set."""
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None: return None
    try:
        m = rdMolStandardize.Cleanup(m)
        m = rdMolStandardize.FragmentParent(m)
        m = rdMolStandardize.Uncharger().uncharge(m)
    except Exception:
        return None
    if m is None or m.GetNumAtoms() == 0: return None
    return m
