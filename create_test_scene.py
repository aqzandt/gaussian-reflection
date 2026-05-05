import torch

ckpt = {
    "splats": {
        "means": torch.tensor([
            [0.0, 0.0, 0.0],
            [0.2, 0.1, 0.3],
        ]),
        "quats": torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [0.98, 0.0, 0.2, 0.0],
        ]),
        "scales": torch.tensor([
            [0.0, 0.0, 0.0],
            [-0.2, -0.1, 0.1],
        ]),
        "opacities": torch.tensor([2.0, -1.0]),
        "sh0": torch.tensor([
            [[0.7, 0.6, 0.5]],
            [[0.2, 0.3, 0.4]],
        ]),
        "shN": torch.tensor([
            [[0.01, 0.00, -0.01], [0.02, 0.01, 0.00], [0.00, -0.02, 0.01]],
            [[-0.01, 0.02, 0.00], [0.00, 0.01, -0.02], [0.03, 0.00, 0.01]],
        ]),
    }
}

torch.save(ckpt, "scene.pt")