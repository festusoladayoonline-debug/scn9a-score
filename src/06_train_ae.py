"""Stage 6: train AE on GPU if available (fail loud on CPU unless --smoke/--allow-cpu).
Modes: pretrain (MOSES) / finetune (SCN9A train, init=pretrain ckpt) /
scratch (SCN9A train, random init) = ablation. Shared vocab from stage 05.
Best-val checkpoint saved (not just final), history CSV, early stopping,
cosine LR, AMP on CUDA, latent-noise regularisation. Teacher-forced val loss
AND free-running greedy exact-match reported. --smoke = tiny proof, NOT publishable.

Colab-session hardening (audit 27 Dec 2026): pretrain is 1.58M compounds x
25 epochs x 3 seeds — longer than one free Colab session. So:
- SKIP if this run already completed (manifest + best checkpoint + history).
- RESUME from a per-epoch resume file (model/optimiser/scheduler/scaler/RNG/
  history/best) after a disconnect, instead of restarting at epoch 0.
- A previous best checkpoint is never overwritten by a worse epoch.
- Length-bucketed batches (mega-batch shuffle, sort by length inside) cut
  padding waste; lengths stay on CPU and epoch loss is accumulated on GPU,
  so there is no per-step CUDA sync."""
import argparse, csv, io, json, math, os, random, tempfile, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from ae_model import Vocab, collate, AE, tokenise
from common import ROOT, manifest, read_manifest, require, require_file, sha256, copy_local_to_dest, write_text_atomic
MAX_TOKENS=120
def load_smiles(mode, smoke):
    if mode=="pretrain":
        tr=[l.strip() for l in open(require_file(ROOT/"data/processed/moses_train_ready.smi","run notebook 03 stage 05 first")) if l.strip()]
        va=[l.strip() for l in open(require_file(ROOT/"data/processed/moses_val_ready.smi","run notebook 03 stage 05 first")) if l.strip()]
    else:
        df=pd.read_csv(require_file(ROOT/"data/processed/scn9a_split.csv","run notebook 01 first"))
        require({"smiles","split"}<=set(df.columns),f"split columns {list(df.columns)}")
        tr=df[df.split=="train"].smiles.tolist(); va=df[df.split=="val"].smiles.tolist()
    if smoke: tr,va=tr[:500],va[:100]
    return tr,va
def load_vocab(smoke, tr_smi):
    vpath=ROOT/"results/vocab.json"
    if vpath.exists():
        return Vocab.from_itos(json.loads(vpath.read_text())["itos"]), str(vpath)
    require(smoke,"results/vocab.json missing — run 05_fetch_moses.py first (shared vocab gate)")
    return Vocab([t for s in tr_smi for t in tokenise(s)]), "SMOKE-ONLY vocab from train subset"
def encode_all(smiles, vocab):
    """Single tokenise pass: length filter + unknown filter + encode, counted."""
    seqs=[]; ok=[]; n_long=0; n_unknown=0
    stoi=vocab.stoi
    for s in smiles:
        toks=tokenise(s)
        if len(toks)>MAX_TOKENS: n_long+=1; continue
        if any(t not in stoi for t in toks): n_unknown+=1; continue
        seqs.append([1]+[stoi[t] for t in toks]+[2]); ok.append(s)
    return seqs,ok,n_long,n_unknown
def save_ckpt(ckpt, dest):
    """torch.save to LOCAL disk first, then copyfile to dest (Drive FUSE seek
    failures on direct torch.save, and copy2/copystat failures, are known
    Colab exit-1 causes)."""
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f: tmp=f.name
    try:
        torch.save(ckpt, tmp)
        copy_local_to_dest(tmp, dest)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
def make_batches(seqs,bs,rng,mega=32768):
    """Length-bucketed batches: shuffle, sort by length within mega-batches,
    chunk, shuffle batch order. Same data/epochs; far less padding than
    fully-random batches (batch max length drives LSTM cost)."""
    idx=list(range(len(seqs))); rng.shuffle(idx)
    batches=[]
    for i in range(0,len(idx),mega):
        chunk=sorted(idx[i:i+mega],key=lambda j:len(seqs[j]))
        for k in range(0,len(chunk),bs):
            batches.append([seqs[j] for j in chunk[k:k+bs]])
    rng.shuffle(batches)
    return batches
@torch.no_grad()
def evaluate(model,seqs,device,bs=512):
    model.eval(); tot=0.0; ntok=0; correct=0; latent_norm=0.0; nseq=0
    for i in range(0,len(seqs),bs):
        enc,din,tgt,lengths=collate(seqs[i:i+bs])
        enc,din,tgt=enc.to(device),din.to(device),tgt.to(device)  # lengths stays CPU
        with torch.autocast(device_type=device.type,enabled=(device.type=="cuda")):
            logits,z=model(enc,din,lengths)
        latent_norm+=float(z.float().norm(dim=1).sum()); nseq+=len(z)
        tot+=nn.functional.cross_entropy(logits.float().reshape(-1,logits.size(-1)),tgt.reshape(-1),
            ignore_index=0,reduction="sum").item()
        mask=tgt!=0; ntok+=int(mask.sum()); correct+=int((logits.argmax(-1)[mask]==tgt[mask]).sum())
    require(ntok>0,"evaluate: no target tokens")
    return tot/ntok, correct/ntok, latent_norm/max(nseq,1)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["pretrain","finetune","scratch"],required=True)
    ap.add_argument("--seed",type=int,default=42); ap.add_argument("--epochs",type=int,default=30)
    ap.add_argument("--init",default=None); ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--allow-cpu",action="store_true"); ap.add_argument("--force",action="store_true",
        help="ignore skip/resume and retrain from scratch")
    ap.add_argument("--preflight",action="store_true",help="tiny 1-epoch GPU+save test, no manifest")
    ap.add_argument("--batch",type=int,default=512); ap.add_argument("--lr",type=float,default=1e-3)
    ap.add_argument("--latent-noise",type=float,default=0.1); ap.add_argument("--patience",type=int,default=8)
    a=ap.parse_args()
    require(a.epochs>0 and a.batch>0 and a.lr>0 and a.patience>0,"epochs/batch/lr/patience must be positive")
    if a.mode=="finetune": require(a.init,"finetune requires --init pretrain checkpoint")
    else: require(not a.init,f"--init is only valid for finetune, not {a.mode}")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type=="cpu" and not (a.smoke or a.allow_cpu):
        require(False,"No CUDA GPU. In Colab: Runtime > Change runtime type > GPU, then rerun. "
                      "CPU pretraining is not publishable in reasonable time (use --smoke only to test code).")
    print(f"device={device} {torch.cuda.get_device_name(0) if device.type=='cuda' else ''}",flush=True)
    torch.manual_seed(a.seed)
    if device.type=="cuda": torch.cuda.manual_seed_all(a.seed)
    rng=random.Random(a.seed); np.random.seed(a.seed)
    epochs=1 if a.preflight else (2 if a.smoke else a.epochs)
    tag=f"{a.mode}_seed{a.seed}"+("_PREFLIGHT" if a.preflight else "_SMOKE_NOT_PUBLISHABLE" if a.smoke else "")
    out_best=ROOT/f"results/ae_{tag}_best.pt"; out_last=ROOT/f"results/ae_{tag}_last.pt"
    out_resume=ROOT/f"results/ae_{tag}_resume.pt"; hist_path=ROOT/f"results/history_{tag}.csv"
    out_best.parent.mkdir(parents=True,exist_ok=True)
    tr_smi,va_smi=load_smiles(a.mode,a.smoke)
    print(f"loaded mode={a.mode} train={len(tr_smi)} val={len(va_smi)}",flush=True)
    if a.preflight: tr_smi,va_smi=tr_smi[:2048],va_smi[:512]
    vocab,vocab_src=load_vocab(a.smoke,tr_smi)
    print(f"vocab={len(vocab.itos)} src={vocab_src}",flush=True)
    # SKIP completed run before the expensive encode pass.
    prev=read_manifest(f"06_train_{tag}")
    if not (a.force or a.preflight or a.smoke) and prev and out_best.exists() and hist_path.exists() \
            and prev.get("mode")==a.mode and prev.get("seed")==a.seed:
        ck=torch.load(out_best,map_location="cpu",weights_only=True)
        require(ck["vocab"]==vocab.itos,"completed checkpoint vocab != current vocab — use --force to retrain")
        print(f"SKIP 06_train_{tag}: already complete (epochs_run={prev.get('epochs_run')}, "
              f"best_val={prev.get('best_val_teacher_forced_loss')}, build={prev.get('package_build')}). "
              f"--force to retrain.",flush=True)
        return
    tr,tr_ok,tr_long,tr_unk=encode_all(tr_smi,vocab)
    va,va_ok,va_long,va_unk=encode_all(va_smi,vocab)
    dropped_long=(tr_long,va_long); dropped_unknown=(tr_unk,va_unk)
    require(len(tr)>100 and len(va)>20,f"too few encodable train/val {len(tr)}/{len(va)}")
    steps_per_epoch=math.ceil(len(tr)/a.batch)
    print(f"encodable train={len(tr)} val={len(va)} dropped_long={dropped_long} "
          f"dropped_unknown={dropped_unknown} batch={a.batch} steps/epoch={steps_per_epoch} epochs={epochs}",flush=True)
    if device.type=="cuda":
        free,total=torch.cuda.mem_get_info()
        print(f"gpu_mem_free_GB={free/1e9:.1f}/{total/1e9:.1f}",flush=True)
    model=AE(len(vocab.itos)).to(device)
    if a.init:
        ck=torch.load(require_file(a.init,"pretrain checkpoint missing — finish pretrain for this seed first"),
                      map_location=device,weights_only=True)
        require(ck["vocab"]==vocab.itos,"vocab mismatch with checkpoint — refusing silent load")
        require(ck.get("mode")=="pretrain" and ck.get("seed")==a.seed and not ck.get("smoke"),
                f"init checkpoint must be pretrain seed{a.seed} non-smoke, got mode={ck.get('mode')} seed={ck.get('seed')} smoke={ck.get('smoke')}")
        model.load_state_dict(ck["state_dict"]); print(f"init from {a.init} epoch={ck.get('epoch')} val={ck.get('val_tf_loss')}",flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(epochs,1))
    scaler=torch.amp.GradScaler("cuda",enabled=(device.type=="cuda"))
    config={"mode":a.mode,"seed":a.seed,"epochs":epochs,"batch":a.batch,"lr":a.lr,
            "latent_noise":a.latent_noise,"patience":a.patience,"init":a.init,
            "vocab":vocab.itos,"n_train":len(tr),"n_val":len(va),"smoke":a.smoke}
    hist=[]; best=float("inf"); best_epoch=None; bad_epochs=0
    start_epoch=0; elapsed0=0.0; resumed_from=None
    if a.force and out_resume.exists(): out_resume.unlink()
    if not (a.force or a.preflight) and out_resume.exists():
        # Own resume file (contains RNG states) — weights_only=False is required
        # and safe here: we wrote it, it never comes from a third party.
        rs=torch.load(out_resume,map_location=device,weights_only=False)
        require(rs.get("config")==config,
                "resume file config != current run config (epochs/batch/lr/data changed). "
                "Rerun with the original settings, or --force to restart this run.")
        model.load_state_dict(rs["model"]); opt.load_state_dict(rs["opt"])
        sched.load_state_dict(rs["sched"]); scaler.load_state_dict(rs["scaler"])
        hist=rs["hist"]; best=rs["best"]; best_epoch=rs["best_epoch"]; bad_epochs=rs["bad_epochs"]
        start_epoch=rs["epoch"]+1; elapsed0=rs.get("elapsed_min",0.0)*60; resumed_from=rs["epoch"]
        rng.setstate(rs["rng_python"]); np.random.set_state(rs["rng_numpy"])
        torch.set_rng_state(rs["rng_torch"].cpu())
        if device.type=="cuda" and rs.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in rs["rng_cuda"]])
        print(f"RESUME {tag} from epoch {start_epoch}/{epochs} best_val={best:.4f} (epoch {best_epoch})",flush=True)
    elif not a.force and out_best.exists() and not a.preflight:
        # Interrupted legacy run with a best checkpoint but no resume file:
        # never let a worse epoch overwrite it.
        ck=torch.load(out_best,map_location="cpu",weights_only=True)
        require(ck["vocab"]==vocab.itos,"existing best checkpoint vocab != current vocab — use --force")
        if ck.get("mode")==a.mode and ck.get("seed")==a.seed and math.isfinite(ck.get("val_tf_loss",float("nan"))):
            best=float(ck["val_tf_loss"]); best_epoch=ck.get("epoch")
            print(f"existing best checkpoint val={best:.4f} (epoch {best_epoch}) will only be overwritten if beaten",flush=True)
    t0=time.time()-elapsed0
    for ep in range(start_epoch,epochs):
        model.train(); ep_loss_t=None; nb=0; grad_norm_t=None
        for batch in make_batches(tr,a.batch,rng):
            enc,din,tgt,lengths=collate(batch)
            enc,din,tgt=enc.to(device,non_blocking=True),din.to(device,non_blocking=True),tgt.to(device,non_blocking=True)
            try:
                with torch.autocast(device_type=device.type,enabled=(device.type=="cuda")):
                    logits,_=model(enc,din,lengths,latent_noise=a.latent_noise)
                    loss=nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),tgt.reshape(-1),ignore_index=0)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    raise SystemExit(f"FAIL-LOUD: CUDA OOM at batch={a.batch} epoch={ep}. "
                        "Rerun this run with --batch 256 (record it; batch is not in the frozen protocol). "
                        "Resume file keeps completed epochs, but batch change needs --force.") from e
                raise
            scaler.unscale_(opt)
            _gn=nn.utils.clip_grad_norm_(model.parameters(),1.0)
            grad_norm_t=_gn.detach().float() if grad_norm_t is None else grad_norm_t+_gn.detach().float()
            scaler.step(opt); scaler.update()
            ep_loss_t=loss.detach().float() if ep_loss_t is None else ep_loss_t+loss.detach().float()
            nb+=1
        sched.step()
        train_loss=float(ep_loss_t)/max(nb,1) if ep_loss_t is not None else float("nan")
        try:
            vl,va_acc,val_latent_norm=evaluate(model,va,device,bs=a.batch)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                raise SystemExit(f"FAIL-LOUD: CUDA OOM in evaluate at batch={a.batch} epoch={ep}. Rerun with --batch 256.") from e
            raise
        require(math.isfinite(train_loss) and math.isfinite(vl),
                f"non-finite loss epoch {ep}: train={train_loss} val={vl} — stopping now, not after {epochs} epochs")
        elapsed_min=(time.time()-t0)/60
        eta_min=elapsed_min/max(ep+1,1)*(epochs-ep-1) if ep+1<epochs else 0.0
        row={"epoch":ep,"train_tf_loss":train_loss,"val_tf_loss":vl,"val_token_acc":va_acc,
             "lr":sched.get_last_lr()[0],"elapsed_min":elapsed_min,
             "grad_norm_mean":float(grad_norm_t)/max(nb,1) if grad_norm_t is not None else None,
             "scaler_scale":float(scaler.get_scale()),"val_latent_norm":val_latent_norm}
        hist.append(row)
        print({**row,"eta_min_remaining_this_run":round(eta_min,1)},flush=True)
        ckpt={"state_dict":model.state_dict(),"vocab":vocab.itos,"mode":a.mode,"seed":a.seed,
              "epoch":ep,"val_tf_loss":vl,"smoke":a.smoke}
        save_ckpt(ckpt,out_last)
        if vl<best-1e-4:
            best=vl; best_epoch=ep; bad_epochs=0; save_ckpt(ckpt,out_best)
        else:
            bad_epochs+=1
        buf=io.StringIO(); w=csv.DictWriter(buf,fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)
        write_text_atomic(hist_path,buf.getvalue())
        save_ckpt({"config":config,"epoch":ep,"model":model.state_dict(),"opt":opt.state_dict(),
                   "sched":sched.state_dict(),"scaler":scaler.state_dict(),"hist":hist,
                   "best":best,"best_epoch":best_epoch,"bad_epochs":bad_epochs,
                   "elapsed_min":elapsed_min,"rng_python":rng.getstate(),
                   "rng_numpy":np.random.get_state(),"rng_torch":torch.get_rng_state(),
                   "rng_cuda":torch.cuda.get_rng_state_all() if device.type=="cuda" else None},
                  out_resume)
        if bad_epochs>=a.patience and not a.smoke:
            print(f"early stop: no val improvement {a.patience} epochs",flush=True); break
    require(out_best.exists(),"best checkpoint was not saved")
    if a.preflight:
        print(f"PREFLIGHT OK device={device} best_val={best:.4f} ckpt_bytes={out_best.stat().st_size} "
              f"saved_to={out_best}",flush=True)
        for p in [out_best,out_last,out_resume,hist_path]: p.unlink(missing_ok=True)
        return
    # free-running greedy exact-match from BEST checkpoint
    ck=torch.load(out_best,map_location=device,weights_only=True); model.load_state_dict(ck["state_dict"]); model.eval()
    n=min(200,len(va_ok)); exact=0
    for i in range(0,n,64):
        chunk=va_ok[i:i+64]
        enc,_,_,lengths=collate([vocab.encode(s) for s in chunk])
        with torch.no_grad(): z=model.encode(enc.to(device),lengths)
        gens=model.generate_batch(z,vocab,temperatures=0,seed=a.seed)
        exact+=sum(g==s for g,s in zip(gens,chunk))
    manifest(f"06_train_{tag}",{"mode":a.mode,"seed":a.seed,"smoke":a.smoke,"device":str(device),
        "gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else None,
        "n_train":len(tr),"n_val":len(va),"dropped_over_120_tokens":dropped_long,
        "dropped_unknown_tokens":dropped_unknown,"vocab_size":len(vocab.itos),"vocab_source":vocab_src,
        "epochs_requested":epochs,"epochs_run":len(hist),"batch":a.batch,"lr":a.lr,
        "latent_noise":a.latent_noise,"patience":a.patience,
        "batching":"length-bucketed mega-batch shuffle (same data/epochs, less padding)",
        "resumed_from_epoch":resumed_from,"elapsed_min_total":(time.time()-t0)/60,
        "best_val_teacher_forced_loss":best,"best_epoch":ck["epoch"],
        "history_file":str(hist_path),"free_running_greedy_exact_match_val200":exact/n,
        "note":"teacher-forced reconstruction loss, NOT LM perplexity; exact-match is the free-running check. Val loss under AMP autocast; generation/exact-match fp32. Seeded but not bitwise reproducible on CUDA (embedding scatter-add).",
        "checkpoint_best":str(out_best),"checkpoint_best_sha256":sha256(out_best),
        "checkpoint_last":str(out_last),"init":a.init})
    out_resume.unlink(missing_ok=True)
if __name__=="__main__": main()
