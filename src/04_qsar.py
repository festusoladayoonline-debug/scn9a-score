"""Stage 4 QSAR (pre-registered primary: ExtraTrees, ECFP4+12 descriptors).
Scaffold GroupKFold CV on train only; isotonic calibration fitted on val;
locked scaffold test evaluated ONCE. AD threshold from train leave-self-out
5NN (sampled), NOT from val/test. Feature cache keyed by SMILES-list hash —
a stale cache can never be silently reused. No imputation: descriptors are
asserted finite in features.featurise (root cause of old 16.6% imputation
removed by using 12 always-defined descriptors).
Idempotent: skipped if manifest + models + predictions exist and the feature
key still matches the current split (--force to refit; ~19 min CPU)."""
import argparse, io, os, pickle, tempfile
import numpy as np, pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score, matthews_corrcoef, brier_score_loss
from sklearn.isotonic import IsotonicRegression
from rdkit.Chem import DataStructs
from features import featurise, fingerprint_smiles, DESC_NAMES
from common import ROOT, manifest, read_manifest, require, require_file, sha256_text, copy_local_to_dest, write_text_atomic
SEED=20261227
def metrics_reg(y,p): return {"n":int(len(y)),"R2":float(r2_score(y,p)),"MAE":float(mean_absolute_error(y,p)),
    "RMSE":float(np.sqrt(np.mean((np.asarray(y)-np.asarray(p))**2)))}
def clf_metrics(y,p):
    require(len(np.unique(y))==2,"clf_metrics: single-class y, AUC undefined")
    return {"n":int(len(y)),"AUC":float(roc_auc_score(y,p)),
    "MCC@0.5":float(matthews_corrcoef(y,np.asarray(p)>=.5)),
    "Brier":float(brier_score_loss(y,p)),"prevalence":float(np.mean(y))}
def boot_ci(y,p,fn,n=1000):
    rng=np.random.default_rng(SEED); y=np.asarray(y); p=np.asarray(p); vals=[]
    for _ in range(n):
        i=rng.integers(0,len(y),len(y))
        if len(np.unique(y[i]))<2 and fn is roc_auc_score: continue
        vals.append(fn(y[i],p[i]))
    require(vals,"bootstrap produced no values")
    return [float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]
def fps(smiles): return [fingerprint_smiles(s) for s in smiles]
def ad_scores(query_smiles, ref_fps):
    out=[]
    for s in query_smiles:
        sims=np.sort(DataStructs.BulkTanimotoSimilarity(fingerprint_smiles(s),ref_fps))[::-1]
        out.append(sims[:5].mean())
    return np.array(out)
def proba_active(clf,X):
    require(list(clf.classes_)==[0,1],f"classifier classes {list(clf.classes_)} != [0,1] (single-class train?)")
    return clf.predict_proba(X)[:,1]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--force",action="store_true"); a=ap.parse_args()
    split=require_file(ROOT/"data/processed/scn9a_split.csv","run notebook 01 first")
    df=pd.read_csv(split)
    require({"inchikey","smiles","pIC50_median","scaffold","split"}<=set(df.columns),f"split columns {list(df.columns)}")
    require(set(df.split)=={"train","val","test"},f"splits {set(df.split)}")
    key=sha256_text("\n".join(df.smiles))[:16]
    models_path=ROOT/"results/qsar_models.pkl"
    pred_path=ROOT/"results/qsar_locked_test_predictions.csv"
    cal_path=ROOT/"results/qsar_calibration_bins.csv"
    prev=read_manifest("04_qsar")
    if not a.force and prev and models_path.exists() and pred_path.exists() and cal_path.exists() \
            and prev.get("feature_cache")==f"features_ecfp4_desc12_{key}.npy":
        print(f"SKIP 04_qsar: manifest+models exist, feature key {key} matches current split "
              f"(build={prev.get('package_build')}, sklearn={sklearn.__version__}). --force to refit.",flush=True)
        return
    cache=ROOT/f"data/processed/features_ecfp4_desc12_{key}.npy"
    if cache.exists():
        X=np.load(cache); require(X.shape==(len(df),2060),f"feature cache shape {X.shape}")
        require(np.isfinite(X).all(),"feature cache has non-finite values — delete it and rerun")
        print("feature cache hit",cache.name,flush=True)
    else:
        X,bad=featurise(df.smiles.tolist()); require(not bad,f"bad SMILES idx {bad[:5]}")
        X=np.vstack(X); require(np.isfinite(X).all(),"non-finite features")
        with tempfile.NamedTemporaryFile(suffix=".npy",delete=False) as f: tmp=f.name
        try:
            np.save(tmp,X); copy_local_to_dest(tmp,cache)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    y=df.pIC50_median.values; ybin=(y>=6).astype(int)
    tr=df.split.values=="train"; va=df.split.values=="val"; te=df.split.values=="test"
    for name,mask in [("train",tr),("val",va),("test",te)]:
        require(mask.sum()>50 and len(np.unique(ybin[mask]))==2,f"{name}: n={mask.sum()} classes={np.unique(ybin[mask])}")
    Xtr,ytr,ybtr,gtr=X[tr],y[tr],ybin[tr],df.scaffold.values[tr]
    n_groups=len(np.unique(gtr)); require(n_groups>=5,f"only {n_groups} train scaffolds for GroupKFold(5)")
    gkf=GroupKFold(5); oof=np.full(tr.sum(),np.nan); oofp=np.full(tr.sum(),np.nan)
    sens={"ridge":[]}
    for fi,(tri,vei) in enumerate(gkf.split(Xtr,ytr,gtr)):
        require(not (set(gtr[tri])&set(gtr[vei])),"scaffold leak in CV fold")
        print("cv fold",fi,flush=True)
        r=ExtraTreesRegressor(n_estimators=150,max_features=0.5,random_state=SEED,n_jobs=-1,min_samples_leaf=2).fit(Xtr[tri],ytr[tri])
        oof[vei]=r.predict(Xtr[vei])
        c=ExtraTreesClassifier(n_estimators=150,max_features=0.5,random_state=SEED,n_jobs=-1,min_samples_leaf=2,class_weight="balanced").fit(Xtr[tri],ybtr[tri])
        oofp[vei]=proba_active(c,Xtr[vei])
        sens["ridge"].append(r2_score(ytr[vei],make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(Xtr[tri],ytr[tri]).predict(Xtr[vei])))
    require(np.isfinite(oof).all() and np.isfinite(oofp).all(),"OOF incomplete")
    # y-randomisation: scaffold CV, 1 permutation, 2 folds, labelled
    print("y-randomisation (2 scaffold folds, labelled)...",flush=True)
    rng=np.random.default_rng(SEED); yp=rng.permutation(ytr); yr_y=[]; yr_p=[]
    for fi,(tri,vei) in enumerate(gkf.split(Xtr,yp,gtr)):
        if fi>=2: break
        yr_p.append(ExtraTreesRegressor(n_estimators=150,max_features=0.5,random_state=SEED,n_jobs=-1,min_samples_leaf=2).fit(Xtr[tri],yp[tri]).predict(Xtr[vei])); yr_y.append(yp[vei])
    yrand_R2=float(r2_score(np.concatenate(yr_y),np.concatenate(yr_p)))
    print("final fit + calibration + AD...",flush=True)
    reg=ExtraTreesRegressor(n_estimators=150,max_features=0.5,random_state=SEED,n_jobs=-1,min_samples_leaf=2).fit(Xtr,ytr)
    clf_raw=ExtraTreesClassifier(n_estimators=150,max_features=0.5,random_state=SEED,n_jobs=-1,min_samples_leaf=2,class_weight="balanced").fit(Xtr,ybtr)
    pv_raw=proba_active(clf_raw,X[va])
    iso=IsotonicRegression(out_of_bounds="clip").fit(pv_raw,ybin[va])
    val_pred=reg.predict(X[va]); test_pred=reg.predict(X[te])
    val_p_cal=iso.predict(pv_raw); test_p_cal=iso.predict(proba_active(clf_raw,X[te]))
    # AD threshold: train-only. Sample 1000 train compounds, 5NN vs all train excluding self by index.
    tr_fps=fps(df.smiles[tr])
    rng=np.random.default_rng(SEED); sample=rng.choice(tr.sum(),size=min(1000,int(tr.sum())),replace=False)
    ad_train=[]
    for si in sample:
        sims=np.array(DataStructs.BulkTanimotoSimilarity(tr_fps[si],tr_fps),dtype=float); sims[si]=-1
        ad_train.append(np.sort(sims)[::-1][:5].mean())
    ad_thresh=float(np.quantile(ad_train,0.05))
    ad_val=ad_scores(df.smiles[va],tr_fps); ad_test=ad_scores(df.smiles[te],tr_fps)
    # descriptor-only permutation importance (12 cols x 5 repeats; permuting all
    # 2060 ECFP bits is wasteful and bits are not interpreted anyway)
    base_r2=r2_score(y[va],val_pred); desc_imp={}
    rngp=np.random.default_rng(SEED)
    for i,name in enumerate(DESC_NAMES):
        drops=[]
        for _ in range(5):
            Xp=X[va].copy(); Xp[:,2048+i]=rngp.permutation(Xp[:,2048+i])
            drops.append(base_r2-r2_score(y[va],reg.predict(Xp)))
        desc_imp[name]=float(np.mean(drops))
    res={"primary_model":"ExtraTrees(150) ECFP4+12desc, pre-registered; ridge is CV sensitivity only, never test-selected",
        "feature_cache":cache.name,"descriptor_missing_cells":0,
        "sklearn_version":sklearn.__version__,
        "cv_scaffold_regression":metrics_reg(ytr,oof),
        "cv_scaffold_classification_uncalibrated":clf_metrics(ybtr,oofp),
        "cv_sensitivity_R2_mean":{k:float(np.mean(v)) for k,v in sens.items()},
        "y_randomisation_R2_2_scaffold_folds":yrand_R2,
        "val_regression":metrics_reg(y[va],val_pred),
        "val_classification_uncalibrated":clf_metrics(ybin[va],pv_raw),
        "val_classification_calibrated_NOTE_optimistic_isotonic_fitted_on_val":clf_metrics(ybin[va],val_p_cal),
        "LOCKED_TEST_regression":{**metrics_reg(y[te],test_pred),"R2_boot95":boot_ci(y[te],test_pred,r2_score)},
        "LOCKED_TEST_classification_calibrated":{**clf_metrics(ybin[te],test_p_cal),"AUC_boot95":boot_ci(ybin[te],test_p_cal,roc_auc_score)},
        "AD_definition":"mean Tanimoto to 5 nearest train ECFP4 neighbours",
        "AD_threshold_5pct_train_leave_self_out":ad_thresh,
        "test_AD_inside_frac":float((ad_test>=ad_thresh).mean()),
        "descriptor_permutation_importance_val":desc_imp}
    inside=ad_test>=ad_thresh
    if inside.sum()>20 and (~inside).sum()>20:
        res["LOCKED_TEST_regression_AD_inside"]=metrics_reg(y[te][inside],test_pred[inside])
        res["LOCKED_TEST_regression_AD_outside"]=metrics_reg(y[te][~inside],test_pred[~inside])
    # pickle via local disk then copy (large binary straight to Drive FUSE is fragile)
    with tempfile.NamedTemporaryFile(suffix=".pkl",delete=False) as f: tmp=f.name
    try:
        with open(tmp,"wb") as f:
            pickle.dump({"reg":reg,"clf_raw":clf_raw,"iso":iso,"ad_thresh":ad_thresh,
                         "train_smiles":df.smiles[tr].tolist(),"feature_key":key,
                         "sklearn_version":sklearn.__version__},f)
        copy_local_to_dest(tmp,models_path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    buf=io.StringIO()
    pd.DataFrame({"inchikey":df.inchikey[te],"smiles":df.smiles[te],"y":y[te],
        "pred":test_pred,"p_active_cal":test_p_cal,"AD":ad_test}).to_csv(buf,index=False)
    write_text_atomic(pred_path,buf.getvalue())
    # calibration bins (test, descriptive)
    bins=pd.cut(test_p_cal,[0,.2,.4,.6,.8,1.0],include_lowest=True)
    buf=io.StringIO()
    _cal=pd.DataFrame({"bin":bins,"y":ybin[te],"p":test_p_cal}).groupby("bin",observed=True).agg(
        n=("y","size"),observed=("y","mean"),predicted=("p","mean"))
    _cal=_cal.reindex(pd.cut([0,.2,.4,.6,.8,1.0],[0,.2,.4,.6,.8,1.0],include_lowest=True).categories)
    _cal["n"]=_cal["n"].fillna(0).astype(int)
    _cal.to_csv(buf)
    write_text_atomic(cal_path,buf.getvalue())
    manifest("04_qsar",res)
if __name__=="__main__": main()
