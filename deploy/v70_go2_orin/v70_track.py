"""Use recent dual-view DINO correspondences to verify projected turn direction."""
import numpy as np


def vote(sim, *, legacy=False):
    # Rows refer to goal patches, columns to patches in the observation.
    if sim.shape != (256, 256) or not np.isfinite(sim).all():
        return 0, 0, 0.
    # Positive, reciprocal matches only. Include zero displacement in the denominator.
    dst = sim.argmax(1)
    src = np.arange(256)
    keep = (sim.argmax(0)[dst] == src) & (sim[src, dst] > 0)
    return displacement(src[keep], dst[keep], legacy=legacy)


def displacement(src, dst, *, legacy=False):
    offsets = src % 16 - dst % 16
    support = len(offsets)
    if not support:
        return 0, 0, 0.
    # A mismatch across the image must not outweigh a cluster of small
    # displacements. Bound each contribution to two columns at 16x16.
    offset = (float(np.median(offsets)) if legacy else
              float(np.clip(offsets, -2, 2).mean()))
    same = (np.sign(src % 16 - dst % 16) == np.sign(offset))
    varied = min(len(np.unique(src[same] // 16)), len(np.unique(src[same] % 16)))
    if varied < 3 or abs(offset) < 0.5 or (legacy and same.sum() * 2 <= support):
        return 0, support, offset
    return int(np.sign(offset)), support, offset


def temporal(sim, distinct, *, legacy=False):
    # Convert the mirror vote into the winning view before requiring agreement.
    if sim.shape != (2, 4, 256, 256):
        return dict(now=0, stable=0, reason='missing')
    evidence = [[vote(matrix, legacy=legacy) for matrix in view] for view in sim]
    signed = [a[0] if a[0] == -b[0] else 0 for a, b in zip(*evidence)]
    prior = next((i for i in (2, 1, 0) if distinct[i]), None)
    stable = signed[-1] if prior is not None and signed[prior] == signed[-1] else 0
    return dict(now=signed[-1], stable=stable, prior=prior, votes=signed, matches=evidence)


def track(states):
    import torch
    with torch.inference_mode():
        h = torch.cat([s['dino']['history_latent_tensor'] for s in states], 0)
        g = torch.cat([s['dino']['goal_latent_tensor'] for s in states], 0)
        if h.shape[:3] != (2, 4, 256) or g.shape[:2] != (2, 256):
            return dict(now=0, stable=0, reason='shape')
        # Use a common centering vector per frame pair. Remove the shared
        # representation of the room without using future observations.
        g = g[:, None]
        center = (h.mean(-2, keepdim=True) + g.mean(-2, keepdim=True)) * 0.5
        norm = torch.nn.functional.normalize
        sim = norm(g-center, dim=-1) @ norm(h-center, dim=-1).transpose(-2, -1)
        distinct = (h[:, :-1] != h[:, -1:]).flatten(2).any(2).all(0).tolist()
        similarities = sim.cpu().numpy()
        result = temporal(similarities, distinct)
        result['legacy'] = temporal(similarities, distinct, legacy=True)
        return result
