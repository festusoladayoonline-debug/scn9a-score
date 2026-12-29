import sys, os, tempfile, pathlib, importlib.util, random
sys.path.insert(0,"src")
def _load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
def test_require_fails_loud():
    from common import require
    try:
        require(False,"boom"); assert False
    except SystemExit as e:
        assert "FAIL-LOUD" in str(e)
def test_feature_hash_key_changes_with_smiles():
    from common import sha256_text
    assert sha256_text("CCO")!=sha256_text("CCN")
def test_package_build_stamped():
    from common import PACKAGE_BUILD
    assert PACKAGE_BUILD and PACKAGE_BUILD[0].isdigit()
def test_triage_all_invalid_columns():
    # Regression: all-invalid generation crashed with AttributeError 'novel'
    # because invalid rows carry no novel/unique columns.
    import pandas as pd
    tri=_load("triage","src/07_triage.py")
    out=tri.ensure_columns(pd.DataFrame([{"smiles_in":"junk","valid":False},
                                         {"smiles_in":"junk2","valid":False}]))
    cand=out[out.valid&out.novel&out.unique]
    assert len(cand)==0 and int(out.valid.sum())==0
    out2=tri.ensure_columns(pd.DataFrame(
        [{"smiles_in":"CCO","valid":True,"novel":True,"unique":True},
         {"smiles_in":"junk","valid":False}]))
    assert len(out2[out2.valid&out2.novel&out2.unique])==1
def test_length_bucketed_batches_cover_all():
    train=_load("train_ae","src/06_train_ae.py")
    seqs=[[1]+[3]*(i%50)+[2] for i in range(1000)]
    batches=train.make_batches(seqs,64,random.Random(0),mega=256)
    flat=[s for b in batches for s in b]
    assert len(flat)==1000 and sorted(map(len,flat))==sorted(map(len,seqs))
    assert all(len(b)<=64 for b in batches)
    # bucketing actually reduces padding vs one random batch composition
    pad=sum(max(len(s) for s in b)*len(b)-sum(len(s) for s in b) for b in batches)
    assert pad < 1000*25
def test_fingerprint_generator_matches_legacy():
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from features import fingerprint
    for s in ["CCO","c1ccccc1","CC(=O)O"]:
        m=Chem.MolFromSmiles(s)
        assert list(fingerprint(m).GetOnBits())==list(
            AllChem.GetMorganFingerprintAsBitVect(m,2,2048).GetOnBits())

def test_pains_brenk_bool_dtype_with_invalid_rows():
    # CRITICAL regression: with >=1 invalid row, PAINS/Brenk became object
    # dtype and ~cand.PAINS was always truthy -> filters silently disabled.
    import pandas as pd
    tri=_load("triage2","src/07_triage.py")
    out=tri.ensure_columns(pd.DataFrame([
        {"smiles_in":"junk","valid":False},
        {"smiles_in":"x","valid":True,"novel":True,"unique":True,"PAINS":True,"Brenk":False},
        {"smiles_in":"y","valid":True,"novel":True,"unique":True,"PAINS":False,"Brenk":True},
        {"smiles_in":"z","valid":True,"novel":True,"unique":True,"PAINS":False,"Brenk":False}]))
    cand=out[out.valid&out.novel&out.unique]
    assert cand.PAINS.dtype==bool and cand.Brenk.dtype==bool
    assert (~cand.PAINS).tolist()==[False,True,True]
    assert ((~cand.PAINS)&(~cand.Brenk)).tolist()==[False,False,True]

def test_triage_catalogs_load():
    # PAINS/Brenk/SA/QED imports have never run on Colab (nb04): smoke them in nb00.
    tri=_load("triage3","src/07_triage.py")
    from rdkit import Chem
    m=Chem.MolFromSmiles("CCO")
    assert tri.catalog("PAINS").HasMatch(m) in (True,False)
    assert tri.catalog("BRENK").HasMatch(m) in (True,False)
    from rdkit.Chem import QED
    from rdkit.Contrib.SA_Score import sascorer
    assert QED.qed(m)>0 and sascorer.calculateScore(m)>0

if __name__=="__main__":
    for n,f in list(globals().items()):
        if n.startswith("test_"): f(); print("PASS",n)
