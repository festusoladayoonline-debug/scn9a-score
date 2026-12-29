"""Stage 2: curation with full exclusion flow. One curated set feeds generator + QSAR.
Idempotent: skipped if curated file matches manifest SHA-256 and the raw
input hash is unchanged (--force to redo)."""
import argparse, json, collections, io
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from features import standardise_mol
from common import ROOT, manifest, read_manifest, require, require_file, sha256, write_text_atomic
RDLogger.DisableLog("rdApp.*")
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--force",action="store_true"); a=ap.parse_args()
    raw=require_file(ROOT/"data/raw/chembl4296_ic50.jsonl","run notebook 01 (01_fetch_chembl.py) first")
    out=ROOT/"data/processed/scn9a_curated.csv"
    flow_path=ROOT/"results/curation_flow.csv"
    prev=read_manifest("02_curate")
    if not a.force and prev and out.exists() and flow_path.exists() \
            and prev.get("sha256")==sha256(out) \
            and prev.get("raw_sha256") in (None,sha256(raw)):
        print(f"SKIP 02_curate: {out} matches manifest sha256 (build={prev.get('package_build')}). --force to redo.",flush=True)
        return
    rows=[json.loads(l) for l in open(raw) if l.strip()]
    flow=collections.Counter(); flow["00_records_retrieved"]=len(rows)
    kept=[]
    for act in rows:
        def drop(reason): flow[reason]+=1
        if act.get("standard_relation")!="=": drop("excl_relation_not_equal_censored"); continue
        if act.get("standard_units")!="nM": drop("excl_units_not_nM"); continue
        if act.get("data_validity_comment"): drop("excl_data_validity_comment"); continue
        if act.get("potential_duplicate"): drop("excl_potential_duplicate"); continue
        if act.get("pchembl_value") is None: drop("excl_no_pchembl"); continue
        if not act.get("canonical_smiles"): drop("excl_no_smiles"); continue
        try: p=float(act["pchembl_value"]); v=float(act["standard_value"])
        except (TypeError,ValueError): drop("excl_non_numeric_value"); continue
        if not (0<v) or not np.isfinite(p): drop("excl_nonpositive_or_nonfinite"); continue
        # cross-check pChEMBL = -log10(IC50 molar)
        if abs(p-(-np.log10(v*1e-9)))>0.11: drop("excl_pchembl_inconsistent"); continue
        kept.append({**act,"pIC50":p})
    flow["01_records_after_filters"]=len(kept)
    recs=[]
    for act in kept:
        m=standardise_mol(act["canonical_smiles"])
        if m is None: flow["excl_standardisation_failed"]+=1; continue
        try: ik=Chem.MolToInchiKey(m)
        except Exception: ik=""
        if not ik:  # empty InChIKey would merge distinct compounds under ""
            flow["excl_inchikey_failed"]+=1; continue
        recs.append({"inchikey":ik,
            "smiles":Chem.MolToSmiles(m),"pIC50":act["pIC50"],
            "molecule_chembl_id":act.get("molecule_chembl_id"),
            "assay_chembl_id":act.get("assay_chembl_id"),
            "assay_type":act.get("assay_type"),"confidence_score":act.get("confidence_score"),
            "document_chembl_id":act.get("document_chembl_id")})
    flow["02_records_standardised"]=len(recs)
    df=pd.DataFrame(recs); require(len(df)>1000,f"only {len(df)} standardised")
    g=df.groupby("inchikey")
    agg=g.agg(smiles=("smiles","first"),pIC50_median=("pIC50","median"),
        pIC50_mean=("pIC50","mean"),pIC50_iqr=("pIC50",lambda s:s.quantile(.75)-s.quantile(.25)),
        n_measurements=("pIC50","size"),n_assays=("assay_chembl_id","nunique"),
        molecule_chembl_ids=("molecule_chembl_id",lambda s:";".join(sorted(set(map(str,s)))))).reset_index()
    flow["03_unique_compounds_inchikey"]=len(agg)
    flow["04_compounds_multi_measurement"]=int((agg.n_measurements>1).sum())
    # discordant replicates flagged, retained with flag (sensitivity analysis), not silently dropped
    agg["discordant_iqr_gt_1"]=agg.pIC50_iqr>1.0
    flow["05_discordant_iqr_gt_1_flagged"]=int(agg.discordant_iqr_gt_1.sum())
    agg=agg.sort_values("inchikey").reset_index(drop=True)
    buf=io.StringIO(); agg.to_csv(buf,index=False); write_text_atomic(out,buf.getvalue())
    flowdf=pd.DataFrame(sorted(flow.items()),columns=["step","n"])
    buf=io.StringIO(); flowdf.to_csv(buf,index=False); write_text_atomic(flow_path,buf.getvalue())
    print(flowdf.to_string(index=False))
    print(agg.pIC50_median.describe().to_string())
    manifest("02_curate",{"flow":dict(flow),"curated_file":str(out),"sha256":sha256(out),
        "raw_sha256":sha256(raw),
        "aggregation":"median pIC50 per standardised InChIKey","standardisation":"Cleanup+FragmentParent+Uncharger; dedup by standard InChIKey (tautomer-insensitive). NOTE tautomer canonicalisation tested 27Dec2026 and removed: >4min/9k records, no dedup benefit",
        "filters":"relation '=', nM, no validity comment, not potential_duplicate, pChEMBL present+consistent",
        "pIC50_median_stats":agg.pIC50_median.describe().to_dict()})
if __name__=="__main__": main()
