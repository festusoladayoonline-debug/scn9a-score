"""Stage 5: MOSES train corpus (Polykovskiy et al. 2020, MIT), checksum,
canonical dedup, decontaminate exact InChIKey overlap with ALL SCN9A splits
(val/test = leakage; train = duplication), seeded shuffle, disjoint
train/val files, length filter counted, SHARED VOCAB built here from
MOSES-ready + SCN9A-train tokens and reused by every AE mode.
(Fixes old bug: pretrain and finetune built different vocabs, so finetune
init always failed the vocab-identity check.)
Idempotent: decontaminating 1.58M rows takes tens of minutes, so a completed
stage whose outputs still match its manifest SHA-256s is skipped (--force to
redo). Download is atomic (local tmp -> copy) and SHA-256 pinned, so an
interrupted download can never leave a truncated corpus that looks usable."""
import argparse, json, os, random, tempfile
import pandas as pd, requests
from rdkit import Chem, RDLogger
from ae_model import Vocab, tokenise
from common import ROOT, manifest, read_manifest, require, require_file, sha256, copy_local_to_dest, write_text_atomic
RDLogger.DisableLog("rdApp.*")
URL="https://media.githubusercontent.com/media/molecularsets/moses/master/data/train.csv"
# SHA-256 of MOSES train.csv as downloaded and verified on Colab 27 Dec 2026.
EXPECTED_RAW_SHA256="49fe1aae29604ec0f5023ea34edc8789415f954138f2903dabd005a4b888a961"
SEED=20261227; MAX_TOKENS=120; VAL_N=5000
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--force",action="store_true"); a=ap.parse_args()
    # Prerequisite FIRST: never download 65MB before discovering nb01 is missing.
    split=require_file(ROOT/"data/processed/scn9a_split.csv","run notebook 01 first")
    out_tr=ROOT/"data/processed/moses_train_ready.smi"
    out_va=ROOT/"data/processed/moses_val_ready.smi"
    vpath=ROOT/"results/vocab.json"
    prev=read_manifest("05_fetch_moses")
    if not a.force and prev and out_tr.exists() and out_va.exists() and vpath.exists() \
            and prev.get("train_sha256")==sha256(out_tr) \
            and prev.get("val_sha256")==sha256(out_va) \
            and prev.get("vocab_sha256")==sha256(vpath) \
            and prev.get("split_sha256") in (None,sha256(split)):
        print(f"SKIP 05_fetch_moses: MOSES-ready train/val + vocab match manifest sha256s "
              f"(kept_train={prev.get('kept_train')}, vocab={prev.get('vocab_size')}, "
              f"build={prev.get('package_build')}). --force to redo decontamination.",flush=True)
        return
    raw=ROOT/"data/raw/moses_train.csv"
    if raw.exists() and sha256(raw)!=EXPECTED_RAW_SHA256:
        print(f"MOSES raw exists but sha256 != pinned (truncated/changed): {raw} — redownloading",flush=True)
        raw.unlink()
    if not raw.exists():
        print(f"downloading MOSES train.csv from {URL}",flush=True)
        with tempfile.NamedTemporaryFile(suffix=".csv",delete=False) as f: tmp=f.name
        try:
            with requests.get(URL,stream=True,timeout=600) as r:
                require(r.status_code==200,f"MOSES download HTTP {r.status_code} {URL}")
                with open(tmp,"wb") as fh:
                    for c in r.iter_content(1<<20): fh.write(c)
            got=sha256(tmp)
            require(got==EXPECTED_RAW_SHA256,
                    f"MOSES train.csv sha256 {got} != pinned {EXPECTED_RAW_SHA256} — upstream changed or download corrupt; do not proceed silently")
            copy_local_to_dest(tmp,raw)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    print(f"MOSES raw file {raw} bytes={raw.stat().st_size} sha256 pinned OK",flush=True)
    df=pd.read_csv(raw); require("SMILES" in df.columns,f"columns {list(df.columns)}")
    smi=df.SMILES.dropna().astype(str).tolist()
    require(len(smi)>1_000_000,f"MOSES train only {len(smi)} — wrong file?")
    scn=pd.read_csv(split)
    require({"inchikey","smiles","split"}<=set(scn.columns),f"split columns {list(scn.columns)}")
    banned=set(scn[scn.split.isin(["val","test"])].inchikey)
    train_keys=set(scn[scn.split=="train"].inchikey)
    kept=[]; seen=set(); n_banned=n_train=n_bad=n_dup=n_long=0
    for i,s in enumerate(smi):
        if i and i%200000==0: print(f"decontaminate {i}/{len(smi)} kept={len(kept)}",flush=True)
        m=Chem.MolFromSmiles(s)
        if m is None: n_bad+=1; continue
        try: ik=Chem.MolToInchiKey(m)
        except Exception: ik=""
        if not ik: n_bad+=1; continue
        if ik in banned: n_banned+=1; continue
        if ik in train_keys: n_train+=1; continue
        if ik in seen: n_dup+=1; continue
        seen.add(ik); can=Chem.MolToSmiles(m)
        if len(tokenise(can))>MAX_TOKENS: n_long+=1; continue
        kept.append(can)
    print(f"MOSES kept={len(kept)} banned={n_banned} train_overlap={n_train} dup={n_dup} long={n_long} bad={n_bad}",flush=True)
    rng=random.Random(SEED); rng.shuffle(kept)
    require(len(kept)>VAL_N+100000,f"kept only {len(kept)}")
    val, train = kept[:VAL_N], kept[VAL_N:]
    require(not (set(val)&set(train)),"MOSES train/val exact overlap")
    write_text_atomic(out_tr,"\n".join(train)+"\n")
    write_text_atomic(out_va,"\n".join(val)+"\n")
    # shared vocab: MOSES-ready tokens + SCN9A train tokens (never val/test)
    toks=set()
    for s in train: toks.update(tokenise(s))
    for s in val: toks.update(tokenise(s))
    scn_train=scn[scn.split=="train"].smiles.tolist()
    for s in scn_train: toks.update(tokenise(s))
    vocab=Vocab(toks)
    require(all(not vocab.unknown(s) for s in scn_train),"vocab does not cover SCN9A train")
    write_text_atomic(vpath,json.dumps({"itos":vocab.itos,"built_from":"MOSES-ready + SCN9A train only",
        "max_tokens":MAX_TOKENS},indent=2))
    manifest("05_fetch_moses",{"url":URL,"citation":"Polykovskiy et al. 2020 MOSES, Front Pharmacol 11:565644",
        "raw_n":len(smi),"raw_sha256":sha256(raw),
        "removed_val_test_overlap":n_banned,"removed_train_overlap":n_train,
        "removed_duplicate_inchikey":n_dup,"removed_over_120_tokens":n_long,"invalid":n_bad,
        "kept_train":len(train),"kept_val":len(val),"shuffle_seed":SEED,
        "split_sha256":sha256(split),
        "train_file":str(out_tr),"train_sha256":sha256(out_tr),
        "val_file":str(out_va),"val_sha256":sha256(out_va),
        "vocab_file":str(vpath),"vocab_size":len(vocab.itos),"vocab_sha256":sha256(vpath)})
if __name__=="__main__": main()
