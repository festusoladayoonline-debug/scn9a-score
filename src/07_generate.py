"""Generate from AE checkpoint (batched, GPU-aware). Pre-registered mix:
50% seed-panel latent interpolation, 50% prior sampling z~N(seed-latent mean,
diag std); temperatures cycle 0.8/1.0/1.2. Raw outputs retained verbatim.
Fail loud without GPU (CPU generation of 9x10k is an hours-long silent trap;
--allow-cpu only for tiny tests). Idempotent: skipped if manifest + outputs
exist and checkpoint SHA-256 still matches (--force to regenerate)."""
import argparse, io, time
import numpy as np, pandas as pd, torch
from ae_model import Vocab, collate, AE
from common import ROOT, manifest, read_manifest, require, require_file, sha256, write_text_atomic
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--checkpoint",required=True)
    ap.add_argument("--n",type=int,default=10000); ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--batch",type=int,default=256); ap.add_argument("--allow-cpu",action="store_true")
    ap.add_argument("--force",action="store_true")
    a=ap.parse_args()
    require(a.n>0 and a.batch>0,"--n and --batch must be positive")
    ckpt_path=require_file(a.checkpoint,"finish notebook 03 for this mode/seed first")
    ckpt_sha=sha256(ckpt_path)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type=="cpu" and not a.allow_cpu:
        require(False,"No CUDA GPU. In Colab: Runtime > Change runtime type > GPU, then rerun notebook 04. "
                      "CPU generation is refused so it cannot silently run for hours.")
    ck=torch.load(ckpt_path,map_location=device,weights_only=True)
    require(not ck.get("smoke"),"checkpoint is SMOKE_NOT_PUBLISHABLE — refusing to generate publishable candidates from it")
    require(ck.get("mode") in ("pretrain","finetune","scratch") and isinstance(ck.get("seed"),int),
            f"checkpoint mode/seed missing: mode={ck.get('mode')} seed={ck.get('seed')}")
    stem=f"generated_{ck['mode']}_seed{ck['seed']}"
    p=ROOT/f"results/{stem}.smi"; prov=ROOT/f"results/{stem}_provenance.csv"
    prev=read_manifest(f"07_generate_{ck['mode']}_seed{ck['seed']}")
    if not a.force and prev and p.exists() and prov.exists() \
            and prev.get("checkpoint_sha256")==ckpt_sha and prev.get("n")==a.n:
        print(f"SKIP 07_generate {stem}: outputs exist, checkpoint sha256 matches manifest "
              f"(build={prev.get('package_build')}). --force to regenerate.",flush=True)
        return
    torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed)
    if device.type=="cuda": torch.cuda.manual_seed_all(a.seed)
    print(f"device={device} {torch.cuda.get_device_name(0) if device.type=='cuda' else ''} checkpoint={ckpt_path}",flush=True)
    vocab=Vocab.from_itos(ck["vocab"])
    model=AE(len(vocab.itos)).to(device); model.load_state_dict(ck["state_dict"]); model.eval()
    seeds=pd.read_csv(require_file(ROOT/"data/processed/seed_panel.csv","run notebook 01 first"))
    require("smiles" in seeds.columns and len(seeds)>=2,f"seed panel rows={len(seeds)}")
    for s in seeds.smiles:
        require(not vocab.unknown(s),f"seed has unknown tokens: {s}")
    enc,_,_,lengths=collate([vocab.encode(s) for s in seeds.smiles])
    with torch.no_grad(): L=model.encode(enc.to(device),lengths)
    mu,sd=L.mean(0),L.std(0).clamp_min(1e-3)
    temps=[0.8,1.0,1.2]; out=[]; kinds=[]; t0=time.time()
    for start in range(0,a.n,a.batch):
        b=min(a.batch,a.n-start); zs=[]; ts=[]
        for i in range(start,start+b):
            if i%2==0:
                i1,i2=rng.integers(0,len(L),2); alpha=float(rng.random())
                z=alpha*L[i1]+(1-alpha)*L[i2]+torch.randn_like(L[0])*0.05; kinds.append("interp")
            else:
                z=mu+torch.randn_like(mu)*sd; kinds.append("prior")
            zs.append(z); ts.append(temps[i%3])
        out+=model.generate_batch(torch.stack(zs),vocab,temperatures=ts,seed=a.seed*100000+start)
        print(f"{len(out)}/{a.n} elapsed_min={(time.time()-t0)/60:.1f}",flush=True)
    require(len(out)==a.n and len(kinds)==a.n,"generation count mismatch")
    write_text_atomic(p,"\n".join(out)+"\n")
    buf=io.StringIO()
    pd.DataFrame({"smiles":out,"kind":kinds,"temperature":[temps[i%3] for i in range(a.n)]}).to_csv(buf,index=False)
    write_text_atomic(prov,buf.getvalue())
    manifest(f"07_generate_{ck['mode']}_seed{ck['seed']}",{"n":a.n,"batch":a.batch,"temps":temps,"mix":"50% interp / 50% prior",
        "file":str(p),"file_sha256":sha256(p),"checkpoint":a.checkpoint,"checkpoint_sha256":ckpt_sha,
        "checkpoint_epoch":ck.get("epoch"),"seed_panel":len(seeds),"device":str(device),
        "gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else None})
if __name__=="__main__": main()
