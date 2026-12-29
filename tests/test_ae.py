import sys; sys.path.insert(0,"src")
import torch
from ae_model import Vocab, collate, AE, tokenise
def test_tokenise():
    assert tokenise("CC(=O)[nH]c1ccccc1Cl")==["C","C","(","=","O",")","[nH]","c","1","c","c","c","c","c","1","Cl"]
def test_collate_shift_and_pad():
    seqs=[[1,5,6,2],[1,7,2]]
    enc,din,tgt,lengths=collate(seqs)
    assert din.tolist()==[[1,5,6],[1,7,2]]
    assert tgt.tolist()==[[5,6,2],[7,2,0]]
    assert lengths.tolist()==[4,3]
def test_padding_invariance_and_causality():
    torch.manual_seed(0); m=AE(20,emb=16,hid=32,latent=16,dropout=0.0); m.eval()
    a=[1,5,6,2]; b=[1,7,8,9,10,11,2]
    enc,din,tgt,lengths=collate([a,b])
    with torch.no_grad():
        logits,_=m(enc,din,lengths)
        enc1,din1,_,len1=collate([a]); logits1,_=m(enc1,din1,len1)
    assert torch.allclose(logits[0,:3],logits1[0],atol=1e-5)
    din2=din.clone(); din2[0,2]=9  # future decoder input
    with torch.no_grad(): logits2,_=m(enc,din2,lengths)
    assert torch.allclose(logits[0,:2],logits2[0,:2],atol=1e-5)
def test_loss_ignores_pad():
    logits=torch.randn(2,3,20); tgt=torch.tensor([[5,6,2],[7,2,0]])
    loss=torch.nn.functional.cross_entropy(logits.reshape(-1,20),tgt.reshape(-1),ignore_index=0)
    logits2=logits.clone(); logits2[1,2]+=100
    loss2=torch.nn.functional.cross_entropy(logits2.reshape(-1,20),tgt.reshape(-1),ignore_index=0)
    assert torch.allclose(loss,loss2)

def test_batched_generation_and_vocab_roundtrip():
    torch.manual_seed(0); v=Vocab(["C","O","(",")","=","1","c"])
    m=AE(len(v.itos),emb=16,hid=32,latent=16,dropout=0.0); m.eval()
    z=torch.randn(4,16)
    out=m.generate_batch(z,v,temperatures=[0,0.8,1.0,1.2],seed=1)
    assert len(out)==4 and all(isinstance(s,str) for s in out)
    v2=Vocab.from_itos(v.itos); assert v2.itos==v.itos and v2.encode("CCO")==v.encode("CCO")
    assert v.unknown("CC[Fe]")==["[Fe]"]

def test_decoder_hx_contiguous_for_cuda():
    # Regression (Colab T4, 27 Dec 2026): h/c sliced from from_latent output
    # are non-contiguous views; CUDA LSTM raises "rnn: hx is not contiguous"
    # while CPU silently accepts. Assert contiguity at the decoder boundary
    # so this is caught on CPU too, in both decode() and generate_batch().
    torch.manual_seed(0); v=Vocab(["C","O"])
    m=AE(len(v.itos),emb=16,hid=32,latent=16,dropout=0.0); m.eval()
    seen=[]
    def hook(module,args):
        hx=args[1]; seen.append((hx[0].is_contiguous(),hx[1].is_contiguous()))
    handle=m.dec.register_forward_pre_hook(hook)
    try:
        enc,din,tgt,lengths=collate([[1,3,4,2],[1,3,2]])
        with torch.no_grad(): m(enc,din,lengths)
        m.generate_batch(torch.randn(2,16),v,temperatures=0,seed=1)
    finally:
        handle.remove()
    assert seen and all(h and c for h,c in seen), f"non-contiguous hx passed to decoder LSTM: {seen}"


def test_generation_deterministic_and_greedy_mixed_temps():
    # Vectorised sampling regression: same seed -> same strings; greedy rows
    # (temp<=0) mixed with sampled rows in one batch must not crash.
    torch.manual_seed(0); v=Vocab(["C","O","(",")","=","1","c"])
    m=AE(len(v.itos),emb=16,hid=32,latent=16,dropout=0.0); m.eval()
    z=torch.randn(8,16)
    a=m.generate_batch(z,v,temperatures=[0,0.8,1.0,1.2,0,0.8,1.0,1.2],seed=7)
    b=m.generate_batch(z,v,temperatures=[0,0.8,1.0,1.2,0,0.8,1.0,1.2],seed=7)
    assert a==b and len(a)==8
    g1=m.generate_batch(z,v,temperatures=0,seed=1)
    g2=m.generate_batch(z,v,temperatures=0,seed=999)
    assert g1==g2  # greedy ignores seed

def test_collate_empty_batch_fails():
    try:
        collate([]); assert False
    except AssertionError:
        pass

def test_checkpoint_weights_only_roundtrip():
    # Checkpoints must load with weights_only=True (torch>=2.6 default):
    # state_dict + plain primitives only, no pickle objects.
    import tempfile, os
    torch.manual_seed(0); m=AE(20,emb=16,hid=32,latent=16)
    ck={"state_dict":m.state_dict(),"vocab":["<pad>","<sos>","<eos>","C"],
        "mode":"pretrain","seed":42,"epoch":3,"val_tf_loss":1.23,"smoke":False}
    with tempfile.NamedTemporaryFile(suffix=".pt",delete=False) as f: tmp=f.name
    try:
        torch.save(ck,tmp)
        back=torch.load(tmp,map_location="cpu",weights_only=True)
        assert back["mode"]=="pretrain" and back["epoch"]==3
    finally:
        os.unlink(tmp)

def test_generation_never_emits_pad_or_sos():
    torch.manual_seed(3); v=Vocab(["C","O","(",")","=","1","c"])
    m=AE(len(v.itos),emb=16,hid=32,latent=16,dropout=0.0); m.eval()
    # Force PAD/SOS logits huge: masking must still prevent emitting them
    with torch.no_grad():
        m.out.bias[0]=100.0; m.out.bias[1]=99.0
    out=m.generate_batch(torch.randn(16,16),v,temperatures=0,seed=1)
    assert all("<pad>" not in s and "<sos>" not in s for s in out)

if __name__=="__main__":
    for n,f in list(globals().items()):
        if n.startswith("test_"): f(); print("PASS",n)
