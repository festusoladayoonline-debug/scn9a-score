"""Stage 8: manuscript figures/tables + final audit gate. Fail loud listing
every missing artefact; never fabricates a panel from absent data.
Requires ALL 9 ablation runs (pretrain/finetune/scratch x seeds 42/43/44):
triage manifests + training histories. Running notebook 05 early now fails
with the exact missing list instead of producing a partial 'final' audit."""
import glob, io, json, os, tempfile
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, manifest, require, require_file, sha256, copy_local_to_dest, write_text_atomic
MODES=["pretrain","finetune","scratch"]; SEEDS=[42,43,44]
def need(p,hint="run earlier notebooks first"): return require_file(ROOT/p,hint)
def save_fig(figs,name):
    with tempfile.NamedTemporaryFile(suffix=".png",delete=False) as f: tmp=f.name
    try:
        plt.tight_layout(); plt.savefig(tmp,dpi=300); plt.close()
        copy_local_to_dest(tmp,figs/name)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
def main():
    figs=ROOT/"figures"; figs.mkdir(parents=True,exist_ok=True)
    flow=pd.read_csv(need("results/curation_flow.csv","run notebook 01 first"))
    split=pd.read_csv(need("data/processed/scn9a_split.csv","run notebook 01 first"))
    test=pd.read_csv(need("results/qsar_locked_test_predictions.csv","run notebook 02 first"))
    qsar=json.loads(need("results/04_qsar_manifest.json","run notebook 02 first").read_text())
    cal=pd.read_csv(need("results/qsar_calibration_bins.csv","run notebook 02 first"))
    # Completeness gate BEFORE drawing anything.
    missing=[]
    for mode in MODES:
        for seed in SEEDS:
            for rel in [f"results/07_triage_generated_{mode}_seed{seed}_manifest.json",
                        f"results/06_train_{mode}_seed{seed}_manifest.json",
                        f"results/history_{mode}_seed{seed}.csv",
                        f"results/generated_{mode}_seed{seed}_candidates_final50.csv"]:
                if not (ROOT/rel).exists(): missing.append(rel)
    require(not missing,
            f"ablation incomplete — {len(missing)} artefact(s) missing, finish notebooks 03+04 first: {missing}")
    # Actually verify scaffold/InChIKey disjointness, don't just assert it.
    for x in ["train","val","test"]:
        for y in ["train","val","test"]:
            if x<y:
                require(not (set(split[split.split==x].scaffold)&set(split[split.split==y].scaffold)),
                        f"scaffold overlap {x}/{y} in split file")
                require(not (set(split[split.split==x].inchikey)&set(split[split.split==y].inchikey)),
                        f"InChIKey overlap {x}/{y} in split file")
    # Fig1 curation flow
    plt.figure(figsize=(8,4)); plt.barh(flow.step,flow.n); plt.xlabel("n"); plt.title("Curation flow (ChEMBL 37 CHEMBL4296 IC50)")
    save_fig(figs,"fig1_curation_flow.png")
    # Fig2 pIC50 by split (labels taken from the same order as the violins)
    order=["train","val","test"]
    plt.figure(figsize=(7,4))
    for i,k in enumerate(order):
        g=split[split.split==k]
        require(len(g)>0,f"split {k} empty")
        plt.violinplot(g.pIC50_median,positions=[i],showmedians=True)
    plt.xticks(range(len(order)),order); plt.ylabel("pIC50 (median per compound)")
    plt.title("Scaffold-disjoint split"); save_fig(figs,"fig2_pic50_by_split.png")
    # Fig3 QSAR test
    plt.figure(figsize=(5,5)); plt.scatter(test.y,test.pred,s=8,alpha=.5)
    lim=[min(test.y.min(),test.pred.min()),max(test.y.max(),test.pred.max())]
    plt.plot(lim,lim,"r--"); plt.xlabel("observed pIC50"); plt.ylabel("predicted pIC50")
    plt.title(f"Locked test R2={qsar['LOCKED_TEST_regression']['R2']:.3f} MAE={qsar['LOCKED_TEST_regression']['MAE']:.3f}")
    save_fig(figs,"fig3_qsar_locked_test.png")
    # Fig4 calibration
    plt.figure(figsize=(5,5)); plt.plot([0,1],[0,1],"r--")
    if len(cal): plt.scatter(cal.predicted,cal.observed,s=np.sqrt(cal.n)*10)
    plt.xlabel("predicted P(active)"); plt.ylabel("observed fraction")
    plt.title("Calibration (locked test, isotonic on val)"); save_fig(figs,"fig4_calibration.png")
    # Ablation table from the 9 triage manifests (completeness asserted above)
    rows=[]
    for mode in MODES:
        for seed in SEEDS:
            f=ROOT/f"results/07_triage_generated_{mode}_seed{seed}_manifest.json"
            d=json.loads(f.read_text())
            rows.append({"mode":mode,"seed":seed,**{k:d.get(k) for k in
                ["generated","validity","uniqueness_of_valid","unique_novel",
                 "scaffold_novel_frac_of_unique_novel","internal_diversity_sampled",
                 "pass_preregistered_rule","final_diverse_set"]}})
    abl=pd.DataFrame(rows)
    buf=io.StringIO(); abl.to_csv(buf,index=False)
    write_text_atomic(ROOT/"results/ablation_comparison.csv",buf.getvalue())
    plt.figure(figsize=(9,4)); x=np.arange(len(abl))
    plt.bar(x-.2,abl.validity,.4,label="validity"); plt.bar(x+.2,abl.uniqueness_of_valid,.4,label="uniqueness")
    plt.xticks(x,[f"{r.mode}\n{r.seed}" for r in abl.itertuples()],rotation=30,ha="right")
    plt.legend(); save_fig(figs,"fig5_ablation_validity_uniqueness.png")
    # Training histories: exactly the 9 publishable runs (no SMOKE/PREFLIGHT)
    plt.figure(figsize=(8,4))
    for mode in MODES:
        for seed in SEEDS:
            h=ROOT/f"results/history_{mode}_seed{seed}.csv"
            d=pd.read_csv(h); plt.plot(d.epoch,d.val_tf_loss,label=f"{mode} seed{seed}")
    plt.xlabel("epoch"); plt.ylabel("val teacher-forced loss"); plt.legend(fontsize=7,ncol=3)
    save_fig(figs,"fig6_training_histories.png")
    # Claim-gate summary by mode (means across seeds; judgement stays human)
    by_mode=abl.groupby("mode").agg(
        validity_mean=("validity","mean"),unique_novel_mean=("unique_novel","mean"),
        internal_diversity_mean=("internal_diversity_sampled","mean"),
        scaffold_novel_frac_mean=("scaffold_novel_frac_of_unique_novel","mean"),
        pass_rule_mean=("pass_preregistered_rule","mean")).to_dict("index")
    gates={
      "curation_flow_present":True,"split_scaffold_disjoint_asserted_in_stage03":True,
      "qsar_locked_test_reported":True,
      "ablation_triage_manifests":len(rows),
      "publishable_training_histories":9,
      "claim_gate":"Candidates may be claimed ONLY if finetune beats scratch AND pretrain-only "
                   "on novelty/diversity at comparable validity across 3 seeds (see ablation_comparison.csv); "
                   "otherwise report hypothesis not supported. Candidates = prioritised hypotheses, not inhibitors."}
    _fig_names=["fig1_curation_flow.png","fig2_pic50_by_split.png","fig3_qsar_locked_test.png",
                "fig4_calibration.png","fig5_ablation_validity_uniqueness.png","fig6_training_histories.png"]
    manifest("08_figures_audit",{"figures":_fig_names,
        "figure_sha256":{n:sha256(figs/n) for n in _fig_names},
        "ablation_rows":len(rows),"ablation_by_mode_mean":by_mode,"gates":gates})
if __name__=="__main__": main()
