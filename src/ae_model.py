"""SMILES autoencoder (audited). Teacher-forced loss != LM perplexity; free-running
reconstruction reported separately. Device-aware, batched generation."""
import re, torch, torch.nn as nn
TOKEN = re.compile(r"\[[^\]]+\]|Br|Cl|Si|Se|Sn|@@|@|\d|.")
def tokenise(s): return TOKEN.findall(s)
class Vocab:
    PAD,SOS,EOS = "<pad>","<sos>","<eos>"
    def __init__(self, tokens=()):
        self.itos = [self.PAD,self.SOS,self.EOS]+sorted(set(tokens)-{self.PAD,self.SOS,self.EOS})
        self.stoi = {t:i for i,t in enumerate(self.itos)}
    @classmethod
    def from_itos(cls, itos):
        v = cls([]); v.itos = list(itos); v.stoi = {t:i for i,t in enumerate(v.itos)}; return v
    def unknown(self, s): return [t for t in tokenise(s) if t not in self.stoi]
    def encode(self, s):
        toks = tokenise(s)
        assert all(t in self.stoi for t in toks), f"unknown tokens {self.unknown(s)} in {s}"
        return [1]+[self.stoi[t] for t in toks]+[2]
    def decode(self, ids):
        out=[]
        for i in ids:
            i=int(i)
            if i==2: break
            if i>2: out.append(self.itos[i])
        return "".join(out)
def collate(seqs, pad_id=0):
    assert seqs, "collate: empty batch"
    assert all(len(s)>=2 and s[0]==1 and s[-1]==2 for s in seqs), "SOS/EOS invariant"
    assert all(0 not in s and 2 not in s[:-1] for s in seqs), "interior PAD/EOS"
    L=max(len(s) for s in seqs)
    padded=torch.full((len(seqs),L),pad_id,dtype=torch.long)
    for i,s in enumerate(seqs): padded[i,:len(s)]=torch.tensor(s,dtype=torch.long)
    # lengths stays on CPU: pack_padded_sequence needs CPU lengths, and moving
    # it to CUDA then back in encode() forces a sync every training step.
    return padded, padded[:,:-1], padded[:,1:], torch.tensor([len(s) for s in seqs])
class AE(nn.Module):
    def __init__(self, vocab_size, emb=128, hid=256, latent=128, dropout=0.1):
        super().__init__(); self.hid=hid; self.latent=latent; self.vocab_size=vocab_size
        self.emb=nn.Embedding(vocab_size,emb,padding_idx=0)
        self.enc=nn.LSTM(emb,hid,batch_first=True,bidirectional=True)
        self.to_latent=nn.Linear(2*hid,latent); self.from_latent=nn.Linear(latent,2*hid)
        self.dec=nn.LSTM(emb,hid,batch_first=True)
        self.out=nn.Linear(hid,vocab_size); self.drop=nn.Dropout(dropout)
    def encode(self,x,lengths):
        e=self.drop(self.emb(x))
        if torch.is_tensor(lengths) and lengths.device.type!="cpu":
            lengths=lengths.cpu()  # sync; callers should pass CPU lengths
        packed=nn.utils.rnn.pack_padded_sequence(e,lengths,batch_first=True,enforce_sorted=False)
        _,(h,c)=self.enc(packed)
        return self.to_latent(torch.cat([h[0],h[1]],dim=1))
    def _initial_state(self,latent):
        # h/c are slices of one Linear output, hence non-contiguous views.
        # CPU LSTM tolerates that; CUDA (cuDNN) LSTM raises
        # "RuntimeError: rnn: hx is not contiguous". Materialise copies.
        hc=self.from_latent(latent)
        h=hc[:,:self.hid].unsqueeze(0).contiguous()
        c=hc[:,self.hid:].unsqueeze(0).contiguous()
        return h,c
    def decode(self,latent,dec_in):
        o,_=self.dec(self.drop(self.emb(dec_in)),self._initial_state(latent))
        return self.out(o)
    def forward(self,x,dec_in,lengths,latent_noise=0.0):
        z=self.encode(x,lengths)
        if latent_noise>0 and self.training: z=z+torch.randn_like(z)*latent_noise
        return self.decode(z,dec_in),z
    @torch.no_grad()
    def generate_batch(self, latents, vocab, max_len=121, temperatures=1.0, seed=0):
        """Batched free-running decode. temperatures: float or per-row list
        (<=0 = greedy for that row). Fully vectorised sampling: the previous
        per-row Python multinomial loop + .cpu() sync per token made
        10k x 9 checkpoints an hour-scale CPU-bound slog on Colab."""
        self.eval()
        device=next(self.parameters()).device
        latents=latents.to(device)
        assert latents.dim()==2 and latents.size(1)==self.latent, f"latents shape {tuple(latents.shape)}"
        assert len(vocab.itos)==self.vocab_size, "vocab/model size mismatch"
        B=latents.size(0)
        if isinstance(temperatures,(int,float)): temperatures=[float(temperatures)]*B
        assert len(temperatures)==B
        temps=torch.tensor(temperatures,dtype=torch.float32,device=device)
        greedy=temps<=0
        safe_temps=torch.where(greedy,torch.ones_like(temps),temps)
        g=torch.Generator(device=device.type).manual_seed(seed)
        h,c=self._initial_state(latents)
        cur=torch.ones((B,1),dtype=torch.long,device=device)
        done=torch.zeros(B,dtype=torch.bool,device=device)
        steps=[]  # (B,) token tensors on device; one CPU transfer at the end
        for step in range(max_len):
            o,(h,c)=self.dec(self.emb(cur),(h,c))
            logits=self.out(o[:,-1]).float()
            logits[:, :2] = float("-inf")  # PAD/SOS are never valid generated tokens
            sampled=torch.multinomial(torch.softmax(logits/safe_temps.unsqueeze(1),dim=-1),1,generator=g).squeeze(1)
            nxt=torch.where(greedy,torch.argmax(logits,dim=-1),sampled)
            nxt=torch.where(done,torch.full_like(nxt,2),nxt)
            steps.append(nxt)
            done=done|(nxt==2)
            cur=nxt.unsqueeze(1)
            if step%16==15 and bool(done.all()): break
        ids=torch.stack(steps,dim=1).cpu().tolist() if steps else [[] for _ in range(B)]
        return [vocab.decode(r) for r in ids]
    @torch.no_grad()
    def generate(self,latent,vocab,max_len=121,temperature=1.0,seed=0):
        return self.generate_batch(latent,vocab,max_len,temperature,seed)[0]
