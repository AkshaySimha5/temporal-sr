import numpy as np

from temporal_sr.nn.losses import CharbonnierLoss
from temporal_sr.nn.optimizers import Adam
from temporal_sr.nn.sisr import SISRNet
from temporal_sr.data.config import SceneConfig
from temporal_sr.data.degradation.downsample import downsample_box
from temporal_sr.data.scenes.moving_shapes import render_scene

def test_charbonnier_loss_gradient_matches_numerical():
    rng = np.random.default_rng(0)
    pred = rng.uniform(0.0, 1.0, (1, 3, 4, 4)).astype(np.float32)
    target = rng.uniform(0.0, 1.0, (1, 3, 4, 4)).astype(np.float32)
    loss_fn = CharbonnierLoss(eps=1e-3)

    grad = loss_fn.backward(pred, target)

    eps = 1e-3
    num_grad = np.zeros_like(pred)
    it = np.nditer(pred, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = float(pred[idx])
        pred[idx] = orig + eps
        pos = loss_fn.forward(pred, target)
        pred[idx] = orig - eps
        neg = loss_fn.forward(pred, target)
        pred[idx] = orig
        num_grad[idx] = (pos - neg) / (2.0 * eps)
        it.iternext()

    assert np.allclose(grad, num_grad, atol=1e-3, rtol=1e-2)


def test_sisr_net_overfits_single_batch():
    # Use actual correlated (LR, HR) frames from Phase 1
    hr_batch, _, _ = render_scene(SceneConfig(num_frames=2, height=32, width=32))
    lr_batch = downsample_box(hr_batch, scale=2)

    # model = SISRNet(scale=2, hidden_channels=12, residual=True, seed=7)
    model = SISRNet(scale=2, hidden_channels=12, residual=False, seed=7)
    loss_fn = CharbonnierLoss()
    opt = Adam(model.params_and_grads, lr=1e-2)

    losses = []
    for _ in range(30):
        pred = model.forward(lr_batch)
        assert pred.shape == hr_batch.shape
        losses.append(loss_fn.forward(pred, hr_batch))
        grad = loss_fn.backward(pred, hr_batch)
        model.backward(grad)
        opt.step()

    assert losses[-1] < losses[0] * 0.5