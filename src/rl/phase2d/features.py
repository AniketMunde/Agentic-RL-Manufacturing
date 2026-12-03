"""Isolated, versioned feature interventions; unchanged public observation v2."""
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

RELATIVE_VERSION='public_goal_relative_bundle_v1'
SPATIAL_VERSION='public_grid_conv16x2_context32_fusion96_v1'

def relative_features(observations):
    grid=observations['grid'];batch,rows,cols,_=grid.shape
    robot=grid[:,:,:,3].reshape(batch,-1).argmax(dim=1)
    goal=grid[:,:,:,6].reshape(batch,-1).argmax(dim=1)
    rr=torch.div(robot,cols,rounding_mode='floor');rc=robot%cols
    gr=torch.div(goal,cols,rounding_mode='floor');gc=goal%cols
    coords=torch.stack((rr/(rows-1),rc/(cols-1),gr/(rows-1),gc/(cols-1)),dim=1)
    displacement=torch.stack(((gr-rr)/(rows-1),(gc-rc)/(cols-1)),dim=1)
    distance=((gr-rr).abs()+(gc-rc).abs()).unsqueeze(1)/(rows+cols-2)
    blocked=torch.maximum(grid[:,:,:,0],grid[:,:,:,1]);indices=torch.arange(batch,device=grid.device)
    local=[]
    for dr in (-1,0,1):
        for dc in (-1,0,1):
            r,c=rr+dr,rc+dc;valid=(r>=0)&(r<rows)&(c>=0)&(c<cols)
            value=blocked[indices,r.clamp(0,rows-1),c.clamp(0,cols-1)]
            local.append(torch.where(valid,value,torch.ones_like(value)))
    occupancy=torch.stack(local,dim=1)
    valid_directions=1-occupancy[:,[1,7,3,5]]
    context=observations['context'][:,[0,1,2]]
    return torch.cat((coords,displacement,distance,occupancy,valid_directions,context),dim=1)

class GoalRelativeExtractor(BaseFeaturesExtractor):
    def __init__(self,observation_space):
        super().__init__(observation_space,sum(int(np.prod(space.shape)) for space in observation_space.spaces.values())+23)
        self.keys=tuple(observation_space.spaces)
    def forward(self,observations):
        original=torch.cat([observations[key].flatten(start_dim=1) for key in self.keys],dim=1)
        return torch.cat((original,relative_features(observations)),dim=1)

class SpatialExtractor(BaseFeaturesExtractor):
    """Two 3x3 same convolutions, receptive field 5; original non-grid features only."""
    def __init__(self,observation_space):
        super().__init__(observation_space,96)
        rows,cols,channels=observation_space['grid'].shape
        self.context_keys=tuple(k for k in observation_space.spaces if k!='grid')
        context=sum(int(np.prod(observation_space[k].shape)) for k in self.context_keys)
        self.spatial=nn.Sequential(nn.Conv2d(channels,16,3,padding=1),nn.ReLU(),
            nn.Conv2d(16,16,3,padding=1),nn.ReLU(),nn.Flatten(),nn.Linear(16*rows*cols,64),nn.Tanh())
        self.context=nn.Sequential(nn.Linear(context,32),nn.Tanh())
    def forward(self,observations):
        spatial=self.spatial(observations['grid'].permute(0,3,1,2))
        context=self.context(torch.cat([observations[k].flatten(start_dim=1) for k in self.context_keys],dim=1))
        return torch.cat((spatial,context),dim=1)
