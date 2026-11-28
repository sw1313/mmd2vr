
"""RIFE candidate for interpolation of cached eye-local background frames."""
from types import ModuleType
import hashlib

import cv2 as cv
import numpy as np

from vr360_options import rife_model_dir
from vr360_temporal import ExteriorTemporal


class RifeInterpolator:
    def __init__(self,device="cuda"):
        import torch
        self.torch=torch
        if device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("RIFE test needs the local CUDA device")
        self.device=torch.device(device)
        p=rife_model_dir()
        source=p/"rife_arch.py"
        weights=p/"rife49.pth"
        module_bytes=source.read_bytes()
        if hashlib.sha256(module_bytes).hexdigest() != "1cb6a4ef8f38b12cbfc260df4f8656a92e5c89f0e764b8f2339beb411147311c":
            raise ValueError("RIFE 架构文件的校验值不匹配")
        with weights.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest() != "e55fd00f3cc184e3c65961f4bb827a9da022e78eed36b055242c0ac30000d533":
                raise ValueError("RIFE 权重的校验值不匹配")
        arch=module_bytes.decode("utf-8")
        external_import="from comfy.model_management import get_torch_device"
        if arch.count(external_import)!=1:
            raise ValueError("RIFE architecture device import changed")
        module=ModuleType("rife49_study_arch")
        module.get_torch_device=lambda: self.device
        exec(compile(arch.replace(external_import,""),str(source),"exec"),module.__dict__)
        self.model=module.IFNet(arch_ver="4.7")
        self.model.load_state_dict(torch.load(p/"rife49.pth",map_location="cpu",weights_only=True))
        self.model.eval().to(self.device)
        self.pair=None
        self.prepared=None

    def rgb(self, bgr):
        rgb=np.ascontiguousarray(bgr[:,:,::-1])
        return self.torch.from_numpy(rgb).to(self.device).float().permute(2,0,1)[None]/255

    def synthesize(self,a,b,t,pair):
        if pair!=self.pair:
            self.prepared=(self.rgb(a),self.rgb(b))
            self.pair=pair
        with self.torch.inference_mode():
            result=self.model(*self.prepared,timestep=t,scale_list=[8,4,2,1],fastmode=True,
                              ensemble=False)
            value=(result[0].permute(1,2,0).clamp(0,1)*255).round().byte().cpu().numpy()
        return np.ascontiguousarray(value[:,:,::-1])



class RifeExteriorTemporal(ExteriorTemporal):
    def __init__(self,exterior, *, device="cuda"):
        super().__init__(exterior,"confident")
        self.rife=RifeInterpolator(device=device)
        self.last_motion_key=None
        self.weight=None

    def between(self,a,b,fraction,pair):
        if fraction<=0 or fraction>=1:
            return super().between(a,b,fraction,pair)
        baseline_image=cv.addWeighted(a,1-fraction,b,fraction,0)
        if self.last_motion_key!=pair:
            change=cv.absdiff(self._gray(a),self._gray(b))
            moved=(change>=10)&self.low_exterior
            expanded=cv.dilate(moved.astype(np.uint8),np.ones((5,5),np.uint8))
            self.weight=self._soft_mask(expanded) if np.count_nonzero(moved)>=16 else None
            self.last_motion_key=pair
        if self.weight is None:
            return baseline_image
        interp=self.rife.synthesize(a,b,fraction,pair)
        return self._mix(baseline_image,interp,self.weight)
