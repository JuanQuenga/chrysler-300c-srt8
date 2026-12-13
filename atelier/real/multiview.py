"""Pose-conditioned Depth Anything 3 BASE on calibrated, distortion-corrected production-car views.
The model is used for shape guidance. Never feeds texture coordinates or render colors.
"""

from optics import *
import os, sys, time

sys.path.insert(0, "atelier/depth/da3/src")
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file
from depth_anything_3.cfg import create_object

torch.set_num_threads(5)
torch.set_num_interop_threads(1)
cv2.setNumThreads(2)
src = Path("atelier/depth/da3")


def model():
    config = json.load(open(src / "config.json"))["config"]
    net = create_object(OmegaConf.create(config))
    params = load_file(src / "model.safetensors")
    print("model", list(params)[0], list(net.state_dict())[0], flush=True)
    states = {k.removeprefix("model."): v for k, v in params.items()}
    # The checkpoint stores each shared LayerNorm tensor once, while torch lists all four aliases.
    same = {p.data_ptr(): k for k, p in net.state_dict().items() if k in states}
    for k, v in net.state_dict().items():
        if k not in states:
            states[k] = states[same[v.data_ptr()]]
    net.load_state_dict(states)
    return net.eval()


@torch.inference_mode()
def evaluate(net, C, ids, width=560):
    # Correct the fitted phone distortion and principal-point offset before encoding cameras.
    h = width * 3 // 4
    images = []
    poses = []
    Ks = []
    mapping = []
    yy, xx = np.mgrid[:h, :width].astype("f")
    for i in ids:
        c = C[i]
        f = c[6]
        # the network camera encoding assumes centered optical axes.
        xy = np.stack(
            [(xx + 0.5 - width * 0.5) * 1440 / width, (yy + 0.5 - h * 0.5) * 1080 / h], -1
        )
        distorted = distort(xy / f, c[7], c[8]) * f + c[9:11]
        data = cv2.imread(str(WORK / f"exterior/{i:02}.png"))
        im = cv2.remap(
            cv2.GaussianBlur(data, (5, 5), max(0.5, 1440 / width * 0.36)),
            distorted.astype("f"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        q = np.eye(4)
        q[:3, :3] = rotation(c)
        q[:3, 3] = c[3:6] / 1000
        poses.append(q)
        Ks.append(K(f * width / 1440, width / 2, h / 2))
        images.append(im[:, :, ::-1])
    poses = np.array(poses)
    ex = poses @ np.linalg.inv(poses[0])
    scale = max(
        0.1, np.sort(np.linalg.norm(np.linalg.inv(ex)[:, :3, 3], axis=1))[(len(ids) - 1) // 2]
    )
    ex[:, :3, 3] /= scale
    img = (np.array(images) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]

    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a, dtype="f"))[None]

    out = net(tensor(img.transpose(0, 3, 1, 2)), tensor(ex), tensor(Ks), ref_view_strategy="first")
    print(
        "outputs", [(k, u.shape) for k, u in out.items() if isinstance(u, torch.Tensor)], flush=True
    )
    z = out.depth[0].numpy()
    conf = out.depth_conf[0].numpy()
    rel = out.extrinsics[0].numpy()
    pc = -np.einsum("nji,nj->ni", rel[:, :3, :3], rel[:, :3, 3])
    worldpos = np.linalg.inv(poses)[:, :3, 3]
    delta = np.linalg.norm(pc[:, None] - pc[None, :], axis=-1)
    dist = np.linalg.norm(worldpos[:, None] - worldpos[None, :], axis=-1)
    zscale = np.median(dist[dist > 1.0] / delta[dist > 1.0])
    print(
        "scale",
        scale,
        zscale,
        "model predicted center distances",
        np.round(z[:, h // 2, width // 2] * zscale, 2),
        flush=True,
    )
    return z * zscale, conf, poses, np.array(Ks), rel


def infer(net, sets, w=560):
    C = load_cameras("fit-cameras")
    out = Path("atelier/depth/multi")
    out.mkdir(exist_ok=True)
    for n, seq in enumerate(sets):
        path = out / f"{w}-{n}.npz"
        if path.exists():
            continue
        t = time.time()
        print("batch", n, seq, flush=True)
        z, conf, E, M, q = evaluate(net, C, seq, w)
        np.savez_compressed(path, ids=seq, z=z, conf=conf, extrinsics=E, K=M, poses=q)
        print("saved", path, time.time() - t, flush=True)


if __name__ == "__main__":
    sets = [
        [4, 0, 1, 2, 3, 5, 6, 7],
        [14, 11, 12, 13, 15, 16, 17, 18],
        [19, 0, 17, 18, 20, 21, 24],
        [9, 7, 8, 10, 11, 22, 23],
        [0, 20, 24, 1, 2, 19, 21],
        [7, 5, 6, 8, 9, 23, 22],
        [11, 9, 10, 12, 13, 22, 23],
        [17, 16, 15, 18, 19, 21, 20],
    ]
    infer(model(), sets, int(sys.argv[1]) if len(sys.argv) > 1 else 560)
