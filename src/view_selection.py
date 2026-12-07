from copy import deepcopy
from time import perf_counter
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader


"""Architecture and training"""

class ViewSelector(nn.Module):
    def __init__(self, *, rgb=True, attention=True, embedding_size=48):
        super().__init__()
        self.pose = nn.Sequential(
            nn.Linear(4, embedding_size), 
            nn.GELU(), 
            nn.Linear(embedding_size, embedding_size)
        )
        self.image = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), 
            nn.GELU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.Linear(128, embedding_size),
        ) if rgb else None
        self.normalize = nn.LayerNorm(embedding_size)
        self.attention = nn.MultiheadAttention(embedding_size, 4, batch_first=True) if attention else None
        self.head = nn.Sequential(
            nn.Linear(2 * embedding_size + 4, embedding_size), 
            nn.GELU(),
            nn.Linear(embedding_size, embedding_size // 2), 
            nn.GELU(),
            nn.Linear(embedding_size // 2, 1)
        )

    def forward(self, acquired_poses, candidate_poses, acquired_valid, acquired_rgb=None):
        return self.head(self.representation(acquired_poses, candidate_poses, acquired_valid, acquired_rgb)).squeeze(-1)

    def representation(self, acquired_poses, candidate_poses, acquired_valid, acquired_rgb=None):
        tokens = self.pose(acquired_poses)

        # Encode the acquired images if the model was constructed with an image encoder
        if self.image is not None:
            if acquired_rgb is None:
                raise ValueError("The RGB selector requires acquired images.")
            # Normalize the images to [-1, 1], flatten the batch and view dimensions, 
            # and encode them with the image encoder.
            images = acquired_rgb.float().flatten(0, 1).div(127.5).sub(1)
            # Reshape the encoded image tokens back to (batch, views, embedding_size) 
            # and add them to the pose tokens.
            tokens = tokens + self.image(images).reshape_as(tokens)
        tokens = self.normalize(tokens)
        # Encode the queries: candidate camera embeddings. Both the keys and values are the acquired 
        queries = self.pose(candidate_poses)
        # Compute the context vector for each candidate pose using using the 
        # method for the variant of the model
        counts = acquired_valid.sum(dim=1, keepdim=True)
        if self.attention is None:
            context = (tokens * acquired_valid.unsqueeze(-1)).sum(dim=1) / counts
            context = context.unsqueeze(1).expand_as(queries)
        else:
            context, _ = self.attention(queries, tokens, tokens,
                key_padding_mask=~acquired_valid, need_weights=False)

        # Provide the same cosine similarity geometry in all variants
        cosine = candidate_poses[..., :3] @ acquired_poses[..., :3].transpose(1, 2)
        valid = acquired_valid.unsqueeze(1)
        geometry = torch.stack((
            cosine.masked_fill(~valid, -1).amax(dim=-1),
            cosine.masked_fill(~valid, 1).amin(dim=-1),
            (cosine * valid).sum(dim=-1) / counts,
            counts.log().expand_as(cosine[..., 0]),
        ), dim=-1)

        return torch.cat([queries, context, geometry], dim=-1)


def view_inputs(poses, rgb, acquired, candidates):
    acquired, candidates = np.asarray(acquired, dtype=int), np.asarray(candidates, dtype=int)
    if (not len(acquired) or not len(candidates) or np.intersect1d(acquired, candidates).size
            or len(np.unique(acquired)) != len(acquired) or len(np.unique(candidates)) != len(candidates)
            or min(acquired.min(), candidates.min()) < 0 or max(acquired.max(), candidates.max()) >= len(poses)):
        raise ValueError("Expected distinct, valid acquired and candidate camera indices.")
    return (
        torch.from_numpy(poses[acquired]), 
        torch.from_numpy(poses[candidates]),
        torch.from_numpy(rgb[acquired]) if rgb is not None else None
    )


def batch_states(rows):
    """Batdhes contian different numbers of acquired and candidate views, so we pad them to the same length."""
    acquired, candidates, images, gains = zip(*rows)
    return (
        pad_sequence(list(acquired), batch_first=True), pad_sequence(list(candidates), batch_first=True),
        pad_sequence([torch.ones(len(x), dtype=torch.bool) for x in acquired], batch_first=True),
        pad_sequence(list(images), batch_first=True) if images[0] is not None else None,
        pad_sequence(list(gains), batch_first=True, padding_value=float("nan")), # pad with NaN so we can ignore them in the loss
    )


def fit(train, validation, *, rgb, attention, seed, epochs=35, device="cpu", gain_scale=20):
    torch.manual_seed(seed)
    
    model = ViewSelector(rgb=rgb, attention=attention).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    loaders = [
        DataLoader(rows, batch_size=32, shuffle=shuffle, collate_fn=batch_states,
                   generator=torch.Generator().manual_seed(seed))
        for rows, shuffle in ((train, True), (validation, False))
    ]
    
    best, checkpoint, history = float("inf"), None, []
    for epoch in range(1, epochs + 1):
        losses = []
        for loader, training in zip(loaders, (True, False)):
            model.train(training)
            total = 0.
            with torch.set_grad_enabled(training):
                for batch in loader:
                    poses, candidates, valid, images, gain = [
                        item.to(device) if item is not None else None for item in batch
                    ]
                    # Training object combines the losses for reconstruction gains and ranking the candidates by gain
                    loss = selector_loss(model(poses, candidates, valid, images), gain * gain_scale)
                    if training:
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    total += loss.item() * len(gain)
            losses.append(total / len(loader.dataset))
        history.append(dict(epoch=epoch, train=losses[0], validation=losses[1]))
        if losses[1] < best:
            best = losses[1]
            checkpoint = deepcopy(model.state_dict())
    model.load_state_dict(checkpoint)
    model.eval()
    return model, history


def selector_loss(predictions, labels, *, rank_weight=0.10):    
    # Rescale gains so the ranking logits are meaningful at small F-score differences.
    measured = labels.isfinite()
    values = labels.nan_to_num()

    # Choose Huber regression loss because it is is quadratic for small errors and 
    # linear for large errors, which makes it less sensitive to outliers than
    # MSE loss. 

    # Gains can vary significantly between different candidate views, so we want to 
    # avoid having a few extreme values dominate the loss. 
    
    errors = F.huber_loss(predictions, values, reduction="none") * measured
    
    regression = (errors.sum(dim=-1) / measured.sum(dim=-1)).mean()
    
    # Rank the candidates by gain and penalize the model if it predicts a different 
    # order than the measured gains and filter insignificant differences.
    preferred = ((values.unsqueeze(-1) - values.unsqueeze(-2)) > 0.05)
    preferred &= measured.unsqueeze(-1) & measured.unsqueeze(-2)
    margins = predictions.unsqueeze(-1) - predictions.unsqueeze(-2)
    # Ranking penalty is the average softplus of the negative margins for all pairs 
    # of candidates where one is preferred over the other.
    ranking = (
        (F.softplus(-margins) * preferred).sum(dim=(1, 2)) /
        preferred.sum(dim=(1, 2)).clamp_min(1)
    ).mean()

    return regression + rank_weight * ranking


"""Inference and evaluation"""

DEPLOYMENT_TRAIN = ("cat", "hand")  # used by evaluate_adaptation to fit a correction for NTR
RIDGE = 0.5


@torch.inference_mode()
def predict(model, poses, rgb, acquired, candidates, *, gain_scale=20):
    """Return the predicted gains for the candidate views and the time taken to compute them (ms)."""
    x, q, images = view_inputs(poses, rgb if model.image is not None else None, acquired, candidates)
    device = next(model.parameters()).device
    valid = torch.ones(1, len(x), dtype=torch.bool, device=device)
    images = images[None].to(device) if images is not None else None  # Add a batch dimension for one starting set of views.
    started = perf_counter()
    scores = model(x[None].to(device), q[None].to(device), valid, images)[0].cpu().numpy()
    return scores / gain_scale, (perf_counter() - started) * 1000


def geometric_scores(poses, acquired, candidates):
    """
    Implements the modified geometry-based selection strategies used previously.
    
    Ddifference in elevation: main.ipynb used a combination of weighted elevation 
    and angular separation, whereas this is purely elevation distance with angular 
    separation as a tie breaker.
    """
    cosine = poses[candidates, :3] @ poses[acquired, :3].T
    separation = np.arccos(np.clip(cosine.max(axis=1), -1, 1))
    elevation = np.arcsin(np.clip(poses[:, 2], -1, 1))
    elevation_distance = np.abs(elevation[candidates, None] - elevation[acquired])
    # Break tied elevation bins by angular separation
    return {
        "Angular": separation,
        "Elevation": elevation_distance.min(axis=1).round(6) + 1e-7 * separation,
    }


def decision_metrics(gains, predicted=None, *, tie=0.0025):
    """
    Compute decision metrics for a set of candidate views.
        - Gain measures the benefit from for the chosen candidate view.
        - Regret measures the improvement we missed by not choosing the best candidate view.
        - Top indicates whether the chosen view is within the tie threshold of best gain.
        - Pair is the fraction all of non-tied candidate pairs ordered correctly.
    """
    gains = np.asarray(gains)
    left, right = np.triu_indices(len(gains), 1)
    differences = gains[left] - gains[right]
    comparable = np.abs(differences) > tie
    best = gains.max()
    if predicted is None:
        gain = gains.mean()
        top = np.mean(gains >= best - tie)
        pair = 0.5 if comparable.any() else np.nan
    else:
        predicted = np.asarray(predicted, dtype=float)
        gain = gains[np.argmax(predicted)]
        top = gain >= best - tie
        predicted_order = np.sign((predicted[left] - predicted[right])[comparable])
        truth_order = np.sign(differences[comparable])
        pair = ((predicted_order == truth_order) + 0.5 * (predicted_order == 0)).mean() if comparable.any() else np.nan
    return dict(gain=float(gain), regret=float(best - gain),
                top=float(top), pair=float(pair), eligible_pairs=int(comparable.sum()))


"""Model correction to measured reconstruction gains"""

@torch.inference_mode()
def frozen_features(model, scene, rgb, row, *, gain_scale=20):
    x, q, images = view_inputs(
        scene.camera_poses,
        rgb if model.image is not None else None,
        row["acquired"],
        row["candidates"]
    )
    device = next(model.parameters()).device
    valid = torch.ones(1, len(x), dtype=torch.bool, device=device)
    acquired_rgb = images[None].to(device) if images is not None else None
    fused = model.representation(x[None].to(device), q[None].to(device), valid, acquired_rgb)
    hidden = model.head[:-1](fused)[0]
    base = model.head[-1](hidden).squeeze(-1).cpu().numpy() / gain_scale
    return hidden.cpu().numpy().astype(float), base.astype(float)


def candidate_weights(rows):
    cases = Counter(row["case"] for row in rows)
    return np.concatenate([
        np.full(len(row["gains"]), 1 / (len(cases) * cases[row["case"]] * len(row["gains"])))
        for row in rows
    ])


def fit_correction(rows, features, predictions):
    """
    Fit a correction to the difference between predicted and measured gain.

    1. Weight every training example equally
    2. Standardize the features to have zero mean and unit variance
    3. Calculate the residuals between the measured and predicted gain
    4. Center to emphasize usefulness over difference in absolute gain
    5. Fit a ridge regression to the residuals using the standardized features
    """
    weights = candidate_weights(rows)
    raw = np.concatenate(features)
    mean = np.average(raw, axis=0, weights=weights)
    scale = np.maximum(np.sqrt(np.average((raw - mean)**2, axis=0, weights=weights)), 1e-4)
    standardized = [(x - mean) / scale for x in features]
    x = np.concatenate([z - z.mean(axis=0) for z in standardized])
    residuals = [np.asarray(row["gains"]) - base for row, base in zip(rows, predictions)]
    centered = np.concatenate([e - e.mean() for e in residuals])
    ridge = RIDGE * np.eye(x.shape[1])
    weights_fit = np.linalg.solve(x.T @ (weights[:, None] * x) + ridge, x.T @ (weights * centered))
    intercept = np.average(np.concatenate(residuals) - np.concatenate(standardized) @ weights_fit, weights=weights)
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=weights_fit.tolist(),
                intercept=float(intercept), ridge=RIDGE)


def corrected(head, features, base):
    x = (features - head["mean"]) / head["scale"]
    return base + head["intercept"] + np.clip(x, -5., 5.) @ head["weights"]
