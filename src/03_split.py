"""Stage 3: Murcko-scaffold-disjoint train/val/locked-test + documented seed panel.
Idempotent: skipped if split file matches manifest SHA-256 (--force to redo).
NOTE: --force re-splits; that invalidates QSAR/vocab/checkpoints downstream."""
import argparse, io
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import DataStructs, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from features import fingerprint_smiles
from common import ROOT, manifest, read_manifest, require, require_file, sha256, write_text_atomic
RDLogger.DisableLog("rdApp.*"); SEED=20261227
def scaffold(smi):
    m=Chem.MolFromSmiles(smi); require(m is not None,smi)
    s=MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    if s: return s
    ik=Chem.MolToInchiKey(m)
    require(ik,f"InChIKey failed for acyclic {smi}")
    return "ACYCLIC:"+ik[:14]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--force",action="store_true"); a=ap.parse_args()
    curated=require_file(ROOT/"data/processed/scn9a_curated.csv","run notebook 01 (02_curate.py) first")
    out=ROOT/"data/processed/scn9a_split.csv"
    seed_path=ROOT/"data/processed/seed_panel.csv"
    prev=read_manifest("03_split")
    if not a.force and prev and out.exists() and seed_path.exists() \
            and prev.get("sha256")==sha256(out) \
            and prev.get("curated_sha256") in (None,sha256(curated)):
        print(f"SKIP 03_split: {out} matches manifest sha256 (build={prev.get('package_build')}). --force to redo.",flush=True)
        return
    df=pd.read_csv(curated)
    require({"inchikey","smiles","pIC50_median"}<=set(df.columns),f"curated columns {list(df.columns)}")
    df["scaffold"]=df.smiles.map(scaffold)
    rng=np.random.default_rng(SEED)
    scaffolds=df.groupby("scaffold").size().sort_values(ascending=False)
    # greedy scaffold assignment to hit 70/15/15 by compound count, largest scaffolds first, seeded tie-break
    order=list(scaffolds.index); rng.shuffle(order)
    order.sort(key=lambda s:-scaffolds[s])
    targets={"train":.70*len(df),"val":.15*len(df),"test":.15*len(df)}
    counts={k:0 for k in targets}; assign={}
    for s in order:
        k=min(targets,key=lambda k:(counts[k]/targets[k]))
        assign[s]=k; counts[k]+=int(scaffolds[s])
    df["split"]=df.scaffold.map(assign)
    require(set(df.split)=={"train","val","test"},f"splits {set(df.split)}")
    for x in ["train","val","test"]:
        for y in ["train","val","test"]:
            if x<y:
                ov=set(df[df.split==x].scaffold)&set(df[df.split==y].scaffold)
                require(not ov,f"scaffold overlap {x}/{y}: {len(ov)}")
                ovi=set(df[df.split==x].inchikey)&set(df[df.split==y].inchikey)
                require(not ovi,f"InChIKey overlap {x}/{y}")
    buf=io.StringIO(); df.to_csv(buf,index=False); write_text_atomic(out,buf.getvalue())
    # Seed panel: train actives pIC50>=7, MaxMin diversity on ECFP4, 50 seeds, documented
    def mw(s):
        m=Chem.MolFromSmiles(s); require(m is not None,s); return Descriptors.MolWt(m)
    df["MW"]=df.smiles.map(mw)
    tr=df[(df.split=="train")&(df.pIC50_median>=7)&(df.MW.between(200,600))].reset_index(drop=True)
    require(len(tr)>=50,f"only {len(tr)} train actives >=7")
    fps=[fingerprint_smiles(s) for s in tr.smiles]
    # start from most potent, then MaxMin
    chosen=[int(tr.pIC50_median.idxmax())]
    minsim=np.array(DataStructs.BulkTanimotoSimilarity(fps[chosen[0]],fps),dtype=float)
    minsim[chosen]=2.0  # mask chosen above any real similarity (was 1.0: argmin could reselect)
    while len(chosen)<50:
        nxt=int(np.argmin(minsim)); chosen.append(nxt)
        sim=np.array(DataStructs.BulkTanimotoSimilarity(fps[nxt],fps),dtype=float)
        minsim=np.minimum(minsim,sim); minsim[chosen]=2.0
    require(len(set(chosen))==50,"MaxMin chose a seed twice")
    seeds=tr.iloc[chosen][["inchikey","smiles","pIC50_median","scaffold","molecule_chembl_ids"]]
    buf=io.StringIO(); seeds.to_csv(buf,index=False); write_text_atomic(seed_path,buf.getvalue())
    summary=df.groupby("split").agg(n=("inchikey","size"),scaffolds=("scaffold","nunique"),
        pIC50_median=("pIC50_median","median"),frac_ge6=("pIC50_median",lambda s:(s>=6).mean())).to_dict("index")
    print(df.split.value_counts().to_string()); print(seeds.head().to_string())
    manifest("03_split",{"seed":SEED,"summary":summary,"seed_panel_n":len(seeds),
        "seed_rule":"train only, pIC50>=7, MaxMin ECFP4 diversity from most potent",
        "split_file":str(out),"sha256":sha256(out),"curated_sha256":sha256(curated),
        "seed_panel_file":str(seed_path),"seed_panel_sha256":sha256(seed_path)})
if __name__=="__main__": main()
