"""Stage 7 triage/ranking (no docking, per approval). Per-input output files
(never overwrites another ablation). Pre-registered rule: valid, novel vs
train/val/test+seeds (InChIKey), AD-inside, calibrated P>=0.5, predicted
pIC50>=6, no PAINS/Brenk, SA<=4.5, QED>=0.5, Lipinski violations<=1;
pass set then MaxMin-diversity-selected to <=50. Empty-safe, including the
all-invalid and zero-candidate cases (regression-tested).
Metrics: validity, uniqueness, novelty, scaffold novelty, internal diversity
(sampled pairwise Tanimoto), property medians. Claims = prioritised
hypotheses, NOT inhibitors.
Idempotent: skipped if manifest + 3 CSVs exist and input SHA-256 matches
(--force to redo)."""
import argparse, io, pickle
from pathlib import Path
import numpy as np, pandas as pd
import sklearn
from rdkit import Chem, RDLogger
from rdkit.Chem import DataStructs, Descriptors, QED, FilterCatalog
from rdkit.Chem.FilterCatalog import FilterCatalogParams
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Contrib.SA_Score import sascorer
from features import featurise, fingerprint_smiles, standardise_mol
from common import ROOT, manifest, read_manifest, require, require_file, sha256, sha256_text, write_text_atomic
RDLogger.DisableLog("rdApp.*")
ROW_COLS=["smiles_in","valid","smiles","inchikey","scaffold","novel","unique",
          "scaffold_novel","PAINS","Brenk","SA","QED","MW","logP","HBD","HBA"]
def catalog(name):
    p=FilterCatalogParams(); p.AddCatalog(getattr(FilterCatalogParams.FilterCatalogs,name))
    return FilterCatalog.FilterCatalog(p)
def ensure_columns(df):
    """All-invalid generation previously crashed: invalid rows have no
    novel/unique columns, so out[out.valid&out.novel&...] raised AttributeError."""
    for c in ROW_COLS:
        if c not in df: df[c]=pd.Series(dtype=object)
    for c in ["valid","novel","unique","scaffold_novel","PAINS","Brenk"]:
        df[c]=df[c].fillna(False).astype(bool)
    return df
def write_csv(df,path):
    buf=io.StringIO(); df.to_csv(buf,index=False); write_text_atomic(path,buf.getvalue())
def main(path,force=False,expected_n=None):
    path=Path(path); stem=path.stem
    require_file(path,"run 07_generate.py first")
    input_sha=sha256(path)
    outs=[ROOT/f"results/{stem}_all_scored.csv",ROOT/f"results/{stem}_candidates_ranked.csv",
          ROOT/f"results/{stem}_candidates_final50.csv"]
    prev=read_manifest(f"07_triage_{stem}")
    if not force and prev and all(o.exists() for o in outs) and prev.get("input_sha256")==input_sha:
        print(f"SKIP 07_triage {stem}: outputs exist, input sha256 matches manifest "
              f"(build={prev.get('package_build')}). --force to redo.",flush=True)
        return prev
    # Prerequisites before the expensive per-compound loop.
    df=pd.read_csv(require_file(ROOT/"data/processed/scn9a_split.csv","run notebook 01 first"))
    require({"inchikey","scaffold"}<=set(df.columns),f"split columns {list(df.columns)}")
    qsar_path=require_file(ROOT/"results/qsar_models.pkl","run notebook 02 (04_qsar.py) first")
    # Blank lines are generated outputs too (empty decode): count them as
    # invalid, or validity denominator silently shrinks below --n.
    gen=[l.strip().split()[0] if l.strip() else "" for l in open(path).read().splitlines()]
    require(gen,"empty generation file")
    if expected_n is not None:
        require(len(gen)==expected_n,
                f"generation file has {len(gen)} rows, expected {expected_n} — truncated generation? rerun 07_generate")
    known=set(df.inchikey); known_scaffolds=set(df.scaffold)
    pains,brenk=catalog("PAINS"),catalog("BRENK")
    rows=[]; seen=set(); cache={}
    for s in gen:
        if s in cache:  # duplicate generated SMILES: reuse scoring, unique=False
            row=dict(cache[s]); row["unique"]=False; rows.append(row); continue
        m=standardise_mol(s)  # same standardisation as curation/train
        if m is None: rows.append({"smiles_in":s,"valid":False}); continue
        try:
            ik=Chem.MolToInchiKey(m)
            if not ik: raise ValueError("empty InChIKey")
            can=Chem.MolToSmiles(m)
            # Same acyclic convention as 03_split (was "ACYCLIC" here vs
            # "ACYCLIC:<ik14>" in split -> every acyclic counted scaffold-novel)
            scaf=MurckoScaffold.MurckoScaffoldSmiles(mol=m) or ("ACYCLIC:"+ik[:14])
            row={"smiles_in":s,"valid":True,"smiles":can,"inchikey":ik,"scaffold":scaf,
                "novel":ik not in known,"unique":ik not in seen,"scaffold_novel":scaf not in known_scaffolds,
                "PAINS":bool(pains.HasMatch(m)),"Brenk":bool(brenk.HasMatch(m)),
                "SA":float(sascorer.calculateScore(m)),"QED":float(QED.qed(m)),
                "MW":float(Descriptors.MolWt(m)),"logP":float(Descriptors.MolLogP(m)),
                "HBD":int(Descriptors.NumHDonors(m)),"HBA":int(Descriptors.NumHAcceptors(m))}
        except Exception:
            rows.append({"smiles_in":s,"valid":False}); continue
        rows.append(row); seen.add(ik); cache[s]=row
    out=ensure_columns(pd.DataFrame(rows))
    cand=out[out.valid&out.novel&out.unique].copy()
    for col in ["pred_pIC50","p_active_cal","AD","NN_tanimoto_train","lipinski_viol"]:
        cand[col]=pd.Series(dtype=float,index=cand.index)
    cand["pass_rule"]=pd.Series(dtype=bool,index=cand.index)
    if len(cand):
        X,bad=featurise(cand.smiles.tolist()); require(not bad,"featurise failed on valid SMILES")
        X=np.vstack(X)
        with open(qsar_path,"rb") as f: M=pickle.load(f)
        _key=sha256_text("\n".join(df.smiles))[:16]
        require(M.get("feature_key") in (None,_key),
                f"qsar_models.pkl feature_key {M.get('feature_key')} != current split {_key} — QSAR was fitted on a different split, rerun notebook 02")
        require(M.get("train_smiles")==df[df.split=="train"].smiles.tolist(),
                "qsar_models.pkl train_smiles != current split train — rerun notebook 02")
        if M.get("sklearn_version") and M["sklearn_version"]!=sklearn.__version__:
            print(f"WARNING: qsar_models.pkl was pickled with sklearn {M['sklearn_version']}, "
                  f"this runtime has {sklearn.__version__} — predictions may warn or fail; "
                  f"rerun notebook 02 in this runtime if it errors.",flush=True)
        cand["pred_pIC50"]=M["reg"].predict(X)
        require(list(M["clf_raw"].classes_)==[0,1],f"QSAR clf classes {list(M['clf_raw'].classes_)}")
        cand["p_active_cal"]=M["iso"].predict(M["clf_raw"].predict_proba(X)[:,1])
        tr_fps=[fingerprint_smiles(s) for s in M["train_smiles"]]
        cand_fps=[fingerprint_smiles(s) for s in cand.smiles]
        ads=[]; nn=[]
        for fp in cand_fps:
            sims=np.array(DataStructs.BulkTanimotoSimilarity(fp,tr_fps),dtype=float)
            top5=np.partition(sims,-5)[-5:]
            ads.append(top5.mean()); nn.append(sims.max())
        cand["AD"]=ads; cand["NN_tanimoto_train"]=nn
        cand["lipinski_viol"]=((cand.MW>500)+(cand.logP>5)+(cand.HBD>5)+(cand.HBA>10)).astype(int)
        cand["pass_rule"]=((cand.AD>=M["ad_thresh"])&(cand.p_active_cal>=.5)&(cand.pred_pIC50>=6)&
            (~cand.PAINS)&(~cand.Brenk)&(cand.SA<=4.5)&(cand.QED>=.5)&(cand.lipinski_viol<=1)).astype(bool)
        cand=cand.sort_values(["pass_rule","pred_pIC50"],ascending=False).reset_index(drop=True)
    # MaxMin diversity selection from pass set (<=50)
    final=cand[cand.pass_rule].copy() if len(cand) else cand.copy()
    if len(final)>50:
        fps=[fingerprint_smiles(s) for s in final.smiles]
        chosen=[0]
        minsim=np.array(DataStructs.BulkTanimotoSimilarity(fps[0],fps),dtype=float); minsim[chosen]=2.0
        while len(chosen)<50:
            nxt=int(np.argmin(minsim)); chosen.append(nxt)
            sim=np.array(DataStructs.BulkTanimotoSimilarity(fps[nxt],fps),dtype=float)
            minsim=np.minimum(minsim,sim); minsim[chosen]=2.0
        require(len(set(chosen))==50,"MaxMin chose a candidate twice")
        final=final.iloc[chosen]
    # internal diversity on unique-valid sample (bulk similarities, not 125k python calls)
    uniq=out[out.valid&out.unique]
    div=None
    if len(uniq)>=10:
        sample=uniq.sample(min(500,len(uniq)),random_state=20261227)
        fps=[fingerprint_smiles(s) for s in sample.smiles]
        sims=[]
        for i in range(len(fps)-1):
            sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i],fps[i+1:]))
        div=float(1-np.mean(sims)) if sims else None
    for frame,path_out in [(out,outs[0]),(cand,outs[1]),(final,outs[2])]:
        write_csv(frame,path_out)
    n_valid=int(out.valid.sum())
    summary={"input":str(path),"input_sha256":input_sha,"generated":len(gen),"valid":n_valid,
        "validity":float(out.valid.mean()) if len(out) else 0.0,
        "unique_valid":int(len(uniq)),"uniqueness_of_valid":float(len(uniq)/max(n_valid,1)),
        "unique_novel":int(len(cand)),
        "scaffold_novel_frac_of_unique_novel":float(cand.scaffold_novel.mean()) if len(cand) else None,
        "internal_diversity_sampled":div,
        "pass_preregistered_rule":int(cand.pass_rule.sum()) if len(cand) else 0,
        "final_diverse_set":int(len(final)),
        "median_MW_unique_novel":float(cand.MW.median()) if len(cand) else None,
        "median_QED_unique_novel":float(cand.QED.median()) if len(cand) else None}
    manifest(f"07_triage_{stem}",summary)
    return summary
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("path"); ap.add_argument("--force",action="store_true")
    ap.add_argument("--expected-n",type=int,default=None)
    a=ap.parse_args(); main(a.path,force=a.force,expected_n=a.expected_n)
