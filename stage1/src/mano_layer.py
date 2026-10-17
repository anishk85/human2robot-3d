"""Minimal MANO forward pass: parameters in, 3D joints and vertices out.

Reimplemented against the converted .npz rather than pulling in smplx, because all we need is
linear blend skinning and the dependency chain around the official loaders is Python-2 era.
The maths is the standard SMPL/MANO formulation:

    shaped    = v_template + shapedirs @ beta
    posed     = shaped + posedirs @ (R(theta) - I)        pose-dependent corrective blendshapes
    joints    = J_regressor @ shaped                      rest-pose joint centres
    vertices  = LBS(posed, joints, theta, weights)        skinned by the kinematic tree

MANO gives 16 joints (wrist plus 3 per finger). The 5 fingertips are taken from fixed vertex
indices, which is what every MANO-based method does, giving the 21 landmarks our pipeline uses.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

# fingertip vertex indices on the MANO mesh, in thumb..pinky order
TIP_VERTS = [745, 317, 444, 556, 673]
# MANO joint order -> our MediaPipe-style 21-landmark order
MANO_TO_MP = [0, 13, 14, 15, None, 1, 2, 3, None, 4, 5, 6, None, 10, 11, 12, None, 7, 8, 9, None]
TIP_SLOTS = {4: 0, 8: 1, 12: 2, 16: 3, 20: 4}      # landmark index -> which fingertip


def _rodrigues(rotvec: torch.Tensor) -> torch.Tensor:
    """(...,3) axis-angle -> (...,3,3) rotation matrices."""
    theta = rotvec.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    axis = rotvec / theta
    cos, sin = torch.cos(theta)[..., None], torch.sin(theta)[..., None]
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = torch.zeros_like(x)
    K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*rotvec.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device).expand_as(K)
    return eye + sin * K + (1 - cos) * (K @ K)


class ManoLayer(torch.nn.Module):
    def __init__(self, npz_path: str | Path, device: str = "cpu", dtype=torch.float32):
        super().__init__()
        d = np.load(str(npz_path))
        self.dtype, self.device_ = dtype, device
        reg = d["J_regressor"]
        self.register_buffer("v_template", torch.tensor(d["v_template"], dtype=dtype))
        self.register_buffer("shapedirs", torch.tensor(np.asarray(d["shapedirs"]), dtype=dtype))
        self.register_buffer("posedirs", torch.tensor(d["posedirs"], dtype=dtype))
        self.register_buffer("J_regressor", torch.tensor(reg, dtype=dtype))
        self.register_buffer("weights_", torch.tensor(d["weights"], dtype=dtype))
        self.register_buffer("hands_mean", torch.tensor(d["hands_mean"], dtype=dtype))
        self.register_buffer("hands_components", torch.tensor(d["hands_components"], dtype=dtype))
        self.parents = torch.tensor(d["kintree_table"][0].astype(np.int64))
        self.parents[0] = -1
        self.faces = d["f"]
        self.n_betas = self.shapedirs.shape[-1]
        self.to(device)

    def forward(self, betas: torch.Tensor, pose: torch.Tensor, global_orient: torch.Tensor,
                transl: torch.Tensor | None = None, pose_is_pca: bool = False,
                add_mean: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """betas (B,n) | pose (B,45) or (B,ncomps) if PCA | global_orient (B,3)."""
        B = betas.shape[0]
        if pose_is_pca:
            pose = pose @ self.hands_components[: pose.shape[1]]
        if add_mean:
            pose = pose + self.hands_mean

        if betas.shape[1] < self.n_betas:
            betas = torch.cat([betas, betas.new_zeros(B, self.n_betas - betas.shape[1])], 1)

        v_shaped = self.v_template + torch.einsum("bl,vcl->bvc", betas, self.shapedirs)
        J = torch.einsum("jv,bvc->bjc", self.J_regressor, v_shaped)

        full_pose = torch.cat([global_orient, pose], 1).reshape(B, -1, 3)
        R = _rodrigues(full_pose)                                    # (B,16,3,3)

        eye = torch.eye(3, dtype=R.dtype, device=R.device)
        pose_feat = (R[:, 1:] - eye).reshape(B, -1)                  # 15 joints x 9
        v_posed = v_shaped + torch.einsum("bl,vcl->bvc", pose_feat, self.posedirs)

        # forward kinematics down the tree
        A = []
        for i in range(R.shape[1]):
            p = int(self.parents[i])
            local_t = J[:, i] if p < 0 else J[:, i] - J[:, p]
            T = torch.zeros(B, 4, 4, dtype=R.dtype, device=R.device)
            T[:, :3, :3] = R[:, i]
            T[:, :3, 3] = local_t
            T[:, 3, 3] = 1.0
            A.append(T if p < 0 else A[p] @ T)
        A = torch.stack(A, 1)                                        # (B,16,4,4)

        joints = A[:, :, :3, 3]

        # remove the rest-pose offset so skinning does not double-count it
        J_h = torch.cat([J, torch.zeros(B, J.shape[1], 1, dtype=R.dtype, device=R.device)], -1)
        A_rel = A.clone()
        A_rel[:, :, :, 3] = A[:, :, :, 3] - torch.einsum("bjmn,bjn->bjm", A, J_h)

        T = torch.einsum("vj,bjmn->bvmn", self.weights_, A_rel)
        v_h = torch.cat([v_posed, torch.ones(B, v_posed.shape[1], 1, dtype=R.dtype,
                                             device=R.device)], -1)
        verts = torch.einsum("bvmn,bvn->bvm", T, v_h)[:, :, :3]

        if transl is not None:
            verts = verts + transl[:, None]
            joints = joints + transl[:, None]
        return verts, joints

    def landmarks21(self, verts: torch.Tensor, joints: torch.Tensor) -> torch.Tensor:
        """Assemble our 21-landmark layout from MANO's 16 joints plus 5 fingertip vertices."""
        B = verts.shape[0]
        out = torch.zeros(B, 21, 3, dtype=verts.dtype, device=verts.device)
        for lm, mano_j in enumerate(MANO_TO_MP):
            if lm in TIP_SLOTS:
                out[:, lm] = verts[:, TIP_VERTS[TIP_SLOTS[lm]]]
            elif mano_j is not None:
                out[:, lm] = joints[:, mano_j]
        return out


if __name__ == "__main__":
    import sys
    m = ManoLayer(sys.argv[1] if len(sys.argv) > 1 else "../models/mano/MANO_RIGHT.npz")
    B = 2
    v, j = m(torch.zeros(B, 10), torch.zeros(B, 45), torch.zeros(B, 3))
    lm = m.landmarks21(v, j)
    print("verts", tuple(v.shape), "joints", tuple(j.shape), "landmarks", tuple(lm.shape))
    span = (lm[0, 12] - lm[0, 0]).norm().item()
    print(f"rest-pose wrist->middle-tip span: {span*100:.1f} cm  (adult hand is 17-20 cm)")
    import numpy as np
    bones = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8)]
    print("sample bone lengths (cm):",
          [round(float((lm[0,b]-lm[0,a]).norm())*100, 1) for a,b in bones])
