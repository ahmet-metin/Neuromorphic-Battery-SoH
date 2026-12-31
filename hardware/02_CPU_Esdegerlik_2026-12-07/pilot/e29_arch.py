import torch,math
from torch import nn
import torch.nn.functional as F
class SpikeATan(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        ctx.save_for_backward(x)
        return (x>=0.).to(x.dtype)
    @staticmethod
    def backward(ctx,go):
        (x,)=ctx.saved_tensors
        return go/(1.0+(math.pi*x).square())

class ResidualAttentionSpikeIC(nn.Module):
    """Voltage-token recurrent LIF + attention, with a matched analog residual.

    Voltage-level tokens are NOT wall-clock time. The spike/ANN comparison
    keeps the analog front-end, positional embedding, attention and residual
    branch identical. Only the LIF vs analog-leaky activation differs.
    Hardware-energy savings are not asserted.
    """
    def __init__(self, hidden=16, bins=16, use_cycle=False, spiking=True):
        super().__init__()
        self.hidden=int(hidden)
        self.bins=int(bins)
        self.use_cycle=bool(use_cycle)
        self.spiking=bool(spiking)
        if self.hidden<4 or not 4<=self.bins<=64:
            raise ValueError('hidden en az 4 ve bins 4–64 olmalıdır')
        # x, explicit observation mask and absolute voltage position.
        self.conv1=nn.Conv1d(3,self.hidden,kernel_size=7,padding=3)
        self.conv2=nn.Conv1d(self.hidden,self.hidden,kernel_size=5,padding=2)
        self.position=nn.Parameter(torch.zeros(1,self.bins,self.hidden))
        self.drive=nn.Linear(self.hidden,self.hidden)
        self.raw_decay=nn.Parameter(torch.zeros(self.hidden))
        self.raw_threshold=nn.Parameter(torch.zeros(self.hidden))
        self.attend=nn.Sequential(nn.Linear(2*self.hidden+1,self.hidden),
                                  nn.Tanh(),nn.Linear(self.hidden,1))
        # Both models retain the same residual analog path, which can be ablated.
        self.gate=nn.Parameter(torch.tensor(0.0))
        self.readout=nn.Sequential(nn.LayerNorm(3*self.hidden+1+int(self.use_cycle)),
                                   nn.Linear(3*self.hidden+1+int(self.use_cycle),32),
                                   nn.GELU(),nn.Linear(32,1))
        nn.init.normal_(self.position,std=0.01)
        with torch.no_grad():
            self.drive.bias.fill_(-0.7)


Base=ResidualAttentionSpikeIC
ns={'SpikeATan':SpikeATan}
def build(x,spiking):
 class Hybrid(Base):
  def __init__(self):
   super().__init__(hidden=16,bins=4,use_cycle=False,spiking=spiking)
   if x.shape[1]!=1:self.conv1=nn.Conv1d(3*x.shape[1],16,7,padding=3)
  def forward(self,x,return_rates=False):
   B,_,L,_=x.shape;obs_mask=x[:,0,:,1].float()/255.;m=x[:,:,:,1].float()/255.;v=(x[:,:,:,0].float()/255.*6-3)*m;pos=(x[:,:,:,2].float()/127.5-1)*m;inp=torch.stack([v,m,pos],dim=2).reshape(B,3*x.shape[1],L)
   z=F.gelu(self.conv1(inp));z=F.gelu(self.conv2(z))*obs_mask[:,None,:];obs=F.adaptive_avg_pool1d(obs_mask[:,None,:],4).transpose(1,2);tok=F.adaptive_avg_pool1d(z,4).transpose(1,2)/obs.clamp(min=1e-4);tok=tok+self.position*(obs>0);drive=F.softplus(self.drive(tok));decay=(.2+.65*torch.sigmoid(self.raw_decay))[None,:];theta=(.35+.75*torch.sigmoid(self.raw_threshold))[None,:];mem=x.new_zeros((B,16),dtype=torch.float32);acts=[];mems=[]
   for i in range(4):
    present=(obs[:,i,:]>0).float();u=decay*mem+drive[:,i,:]*present
    if spiking:event=ns['SpikeATan'].apply(u-theta)*present;mem=u-theta*event;out=event
    else:mem=u;out=F.relu(u-theta)*present
    acts.append(out);mems.append(mem*present)
   activity=torch.stack(acts,1);membrane=torch.stack(mems,1);valid=obs.squeeze(-1)>0;assert valid.any(1).all();logits=self.attend(torch.cat((activity,tok,obs),-1)).squeeze(-1);a=torch.softmax(logits.masked_fill(~valid,-1e4),1)[:,:,None];pooled=torch.cat(((activity*a).sum(1),(membrane*a).sum(1),torch.sigmoid(self.gate)*(tok*a).sum(1),obs.mean(1)),1);pred=self.readout(pooled).flatten();rates=(activity*valid[:,:,None]).sum((0,1))/valid.sum().clamp(min=1);return (pred,rates) if return_rates else pred
 return Hybrid()
