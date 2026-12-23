# Author: Dr. M Faisal Siddiqui
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, sys, json
torch.manual_seed(1); np.random.seed(1)
d=sys.argv[1]
def imgs(f): return np.fromfile(f,np.uint8,offset=16).reshape(-1,28,28)
def labs(f): return np.fromfile(f,np.uint8,offset=8).astype(np.int64)
def prep(x):  # pad to 32x32, 4-bit input as in HW (p>>4), scaled to [0,1)
    x=np.pad(x,((0,0),(2,2),(2,2))); return torch.tensor((x>>4)/16.0,dtype=torch.float32).unsqueeze(1)
Xtr,Ytr=prep(imgs(d+'/train-images-idx3-ubyte')),torch.tensor(labs(d+'/train-labels-idx1-ubyte'))
Xte,Yte=prep(imgs(d+'/t10k-images-idx3-ubyte')),torch.tensor(labs(d+'/t10k-labels-idx1-ubyte'))
class LeNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.c1=nn.Conv2d(1,6,5,bias=False); s.c3=nn.Conv2d(6,16,5,bias=False)
        s.f5=nn.Linear(400,120,bias=False); s.f6=nn.Linear(120,84,bias=False); s.f7=nn.Linear(84,10,bias=False)
    def forward(s,x):
        x=F.relu(F.max_pool2d(s.c1(x),2)); x=F.relu(F.max_pool2d(s.c3(x),2))
        x=x.flatten(1); x=F.relu(s.f5(x)); x=F.relu(s.f6(x)); return s.f7(x)
m=LeNet(); E=int(sys.argv[2]) if len(sys.argv)>2 else 20
opt=torch.optim.Adam(m.parameters(),1e-3); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,E)
def acc():
    m.eval()
    with torch.no_grad(): return (m(Xte).argmax(1)==Yte).float().mean().item()*100
for ep in range(E):
    m.train(); p=torch.randperm(len(Xtr))
    for i in range(0,len(p),128):
        b=p[i:i+128]; x=Xtr[b]
        # small random shifts (±2 px) as augmentation
        sx,sy=np.random.randint(-2,3,2); x=torch.roll(x,(int(sy),int(sx)),(2,3))
        loss=F.cross_entropy(m(x),Ytr[b]); opt.zero_grad(); loss.backward(); opt.step()
    sch.step(); print(ep+1, round(acc(),2), flush=True)
torch.save(m.state_dict(),'lenet_nobias.pt')
w=np.concatenate([m.c1.weight.detach().numpy().ravel(),m.c3.weight.detach().numpy().ravel(),
  m.f5.weight.detach().numpy().ravel(),m.f6.weight.detach().numpy().ravel(),m.f7.weight.detach().numpy().ravel()])
np.save('weights_flat.npy',w); print('nweights',w.size,'maxabs',np.abs(w).max(),'final',acc())
