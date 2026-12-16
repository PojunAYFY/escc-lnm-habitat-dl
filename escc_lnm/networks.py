"""The 2.5D and 3D networks: architecture, input transform, inference and Grad-CAM.

  2.5D  torchvision ResNet-18 with a one-unit head. Input: the central 32 x 32 mm of the stored 64-mm patch, resized to
        224 x 224 and normalized with the ImageNet mean and standard deviation. Output: probability of lymph node
        metastasis for each slice.
  3D    MedicalNet ResNet-18 (shortcut type A, dilated third and fourth stages) with a one-channel first convolution and
        a one-unit head. Input: the central 32 mm of the stored 64-mm cube, resampled to 64 x 64 x 64 voxels of 0.5 mm
        and standardized with the mean and standard deviation of the training cohort. Output used as features: the 512
        values after global average pooling, averaged over the original input and its three in-plane flips.

Training is not part of this repository. The forward passes run under bfloat16 autocast, as they did when the features
of the study were computed; on a device without bfloat16 support they fall back to float32, which changes the outputs
slightly.
"""
import contextlib
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision

STORE, FOV, GRID_3D = 64, 32, 64


# ----------------------------------------------------------------------------- architectures
def resnet18_25d():
    net = torchvision.models.resnet18(); net.fc = nn.Linear(512, 1)
    return net


def _conv3(i, o, stride=1, dilation=1):
    return nn.Conv3d(i, o, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)


class _Block(nn.Module):
    def __init__(self, i, o, stride=1, dilation=1, pad_to=None):
        super().__init__()
        self.conv1 = _conv3(i, o, stride, dilation); self.bn1 = nn.BatchNorm3d(o)
        self.conv2 = _conv3(o, o, dilation=dilation); self.bn2 = nn.BatchNorm3d(o)
        self.relu = nn.ReLU(inplace=True); self.stride = stride; self.pad_to = pad_to

    def forward(self, x):
        r = x
        if self.pad_to is not None:                                  # shortcut type A: subsample and zero-pad the channels
            r = F.avg_pool3d(x, kernel_size=1, stride=self.stride)
            r = torch.cat([r, torch.zeros(r.size(0), self.pad_to - r.size(1), *r.shape[2:], device=r.device, dtype=r.dtype)], 1)
        y = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(y)) + r)


class MedicalNetResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv3d(1, 64, 7, stride=2, padding=3, bias=False); self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True); self.maxpool = nn.MaxPool3d(3, stride=2, padding=1)
        self.layer1 = nn.Sequential(_Block(64, 64), _Block(64, 64))
        self.layer2 = nn.Sequential(_Block(64, 128, 2, 1, pad_to=128), _Block(128, 128))
        self.layer3 = nn.Sequential(_Block(128, 256, 1, 2, pad_to=256), _Block(256, 256, dilation=2))
        self.layer4 = nn.Sequential(_Block(256, 512, 1, 4, pad_to=512), _Block(512, 512, dilation=4))
        self.fc = nn.Linear(512, 1)

    def features(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return F.adaptive_avg_pool3d(x, 1).flatten(1)

    def forward(self, x):
        return self.fc(self.features(x))          # the dropout that precedes the head in training is inactive at inference


def _device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ----------------------------------------------------------------------------- 2.5D
class Net25D:
    def __init__(self, weights):
        self.dev = _device()
        net = resnet18_25d()
        net.load_state_dict(torch.load(str(weights), map_location='cpu', weights_only=True))
        self.net = net.to(self.dev).to(memory_format=torch.channels_last).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)
        self.mode = 'bf16'

    def to_net(self, x):
        """(b, 3, 64, 64) stored patches -> (b, 3, 224, 224) network input: central 32 mm, bilinear, ImageNet normalization."""
        b = x.shape[0]
        th = (torch.eye(2, 3, device=self.dev) * (FOV / STORE)).unsqueeze(0).repeat(b, 1, 1)
        g = F.affine_grid(th, (b, 3, 224, 224), align_corners=False)
        return (F.grid_sample(x.float(), g, mode='bilinear', padding_mode='border', align_corners=False) - self.mean) / self.std

    def _autocast(self):
        return torch.autocast(self.dev.type, dtype=torch.bfloat16) if self.mode == 'bf16' else contextlib.nullcontext()

    def predict(self, X, batch=256):
        """X: (n, 3, 64, 64) -> probability of lymph node metastasis for each slice."""
        x = torch.as_tensor(np.asarray(X), device=self.dev); out = []
        try:
            with torch.no_grad():
                for i in range(0, len(x), batch):
                    with self._autocast():
                        out.append(torch.sigmoid(self.net(self.to_net(x[i:i + batch])).float()).squeeze(1).cpu())
        except Exception as e:
            if self.mode != 'bf16':
                raise
            print(f'bfloat16 autocast is not available on this device ({type(e).__name__}); using float32')
            self.mode = 'fp32'
            return self.predict(X, batch)
        return torch.cat(out).numpy().astype(float)

    def _body(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        return n.layer4(n.layer3(n.layer2(n.layer1(x))))

    def gradcam(self, X, batch=8):
        """Grad-CAM of the last residual stage with the logit for lymph node metastasis as the target.
        X: (n, 3, 64, 64) -> (maps (n, 7, 7), slice probabilities (n,), displayed slice (n, 224, 224) in 0..1).
        The forward pass is the one of `predict`; the channel weights and the weighted sum are computed in float32."""
        x = torch.as_tensor(np.asarray(X), device=self.dev); cams, probs, imgs = [], [], []
        head = self.net.fc.float()
        for i in range(0, len(x), batch):
            xb = x[i:i + batch]
            with torch.no_grad(), self._autocast():
                xp = self.to_net(xb)
                A = self._body(xp)
                probs.append(torch.sigmoid(self.net(xp).float()).squeeze(1).cpu())
            A = A.detach().float().requires_grad_(True)
            logit = head(A.mean((2, 3))).squeeze(1)
            gA, = torch.autograd.grad(logit.sum(), A)
            w = gA.mean((2, 3), keepdim=True)                         # Grad-CAM channel weights
            cams.append(F.relu((w * A).sum(1)).detach().cpu())
            shown = self.to_net(xb)[:, 1] * self.std[0, 1, 0, 0] + self.mean[0, 1, 0, 0]
            imgs.append(shown.clamp(0, 1).cpu())
        return torch.cat(cams).numpy(), torch.cat(probs).numpy().astype(float), torch.cat(imgs).numpy()


def upsample_cam(cam, size=224):
    """Bilinear interpolation of (n, 7, 7) maps to the grid of the network input."""
    t = torch.as_tensor(cam)[:, None].float()
    return F.interpolate(t, size=(size, size), mode='bilinear', align_corners=False)[:, 0].numpy()


# ----------------------------------------------------------------------------- 3D
def norm_3d(cubes_train):
    """Mean and standard deviation of the windowed CT in the central 32 mm of the training cubes (n, 64, 64, 64)."""
    h0, h1 = (STORE - FOV) // 2, (STORE + FOV) // 2
    c = np.asarray(cubes_train)[:, h0:h1, h0:h1, h0:h1].astype(np.float32)
    return float(c.mean()), float(c.std())


class Net3D:
    def __init__(self, weights, mu, sd):
        self.dev = _device(); self.mu, self.sd = float(mu), float(sd)
        net = MedicalNetResNet18(); net.load_state_dict(torch.load(str(weights), map_location='cpu', weights_only=True))
        self.net = net.to(self.dev).eval(); self.mode = 'bf16'

    def to_net(self, x):
        """(b, 1, 64, 64, 64) stored cubes -> network input: central 32 mm at 0.5 mm, trilinear, standardized."""
        b = x.shape[0]
        th = torch.zeros(b, 3, 4, device=self.dev); th[:, 0, 0] = th[:, 1, 1] = th[:, 2, 2] = FOV / STORE
        g = F.affine_grid(th, (b, 1, GRID_3D, GRID_3D, GRID_3D), align_corners=False)
        y = F.grid_sample(x.float(), g, mode='bilinear', padding_mode='border', align_corners=False)
        return (y - self.mu) / self.sd

    def run(self, X, batch=32):
        """X: (n, 64, 64, 64) -> (network probability (n,), pooled features (n, 512)).
        The features are averaged over the input and its flips along the two in-plane axes."""
        x = torch.as_tensor(np.asarray(X), device=self.dev)[:, None]; ps, fs = [], []
        ac = (lambda: torch.autocast(self.dev.type, dtype=torch.bfloat16)) if self.mode == 'bf16' else contextlib.nullcontext
        try:
            with torch.no_grad():
                for i in range(0, len(x), batch):
                    xb = x[i:i + batch]
                    with ac():
                        ps.append(torch.sigmoid(self.net(self.to_net(xb)).float()).squeeze(1).cpu())
                    xn = self.to_net(xb); acc = 0
                    for dims in ([], [4], [3], [3, 4]):
                        with ac():
                            acc = acc + self.net.features(xn.flip(dims) if dims else xn).float()
                    fs.append((acc / 4).cpu())
        except Exception as e:
            if self.mode != 'bf16':
                raise
            print(f'bfloat16 autocast is not available on this device ({type(e).__name__}); using float32')
            self.mode = 'fp32'
            return self.run(X, batch)
        return torch.cat(ps).numpy().astype(float), torch.cat(fs).numpy().astype(float)
