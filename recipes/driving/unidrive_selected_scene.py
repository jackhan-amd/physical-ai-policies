"""Select recorded scenes while preserving native temporal-label context."""
import copy
import numpy as np
from torch.utils.data import Dataset
class SelectedNativeScene(Dataset):
 def __init__(self,base,index):
  self.base=base;self.index=int(index);self.flag=np.zeros(1,dtype=np.int64)
 def __len__(self):return 1
 def __getattr__(self,name):return getattr(self.base,name)
 def __getitem__(self,index):
  if isinstance(index,dict):
   index=copy.deepcopy(index);assert index['idx']==0;index['idx']=self.index
  else:
   assert index==0;index=self.index
  return self.base[index]
