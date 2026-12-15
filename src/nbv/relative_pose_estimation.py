import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .view_selection import selector_loss


class RelativePoseEstimation(nn.Module):
    """
    Encode candidate-acquired camera relationships and attend across candidates.

    With use_elev=False, the representation is invariant to a common rotation
    of all camera directions. Camera distance and RGB observations are excluded.
    """

    def __init__(self, d: int = 48, use_elev: bool = False) -> None:
        super().__init__()
        self.use_elev = use_elev

        # Encode the signed cosine, absolute cosine and antipodal angle of each camera pair
        # Optionally include the two camera elevations
        pair_dim = 5 if use_elev else 3
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # Project the explicit geometric summaries into the embedding space
        self.sum_proj = nn.Sequential(
            nn.Linear(3 + int(use_elev), d),
            nn.GELU(),
        )

        # Attend across candidate tokens rather than acquired camera tokens
        self.cand_attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.norm = nn.LayerNorm(d)

        # Predict gain using both the candidate token and its attention context
        self.head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

    def forward(
        self,
        acq_pose: torch.Tensor,
        cand_pose: torch.Tensor,
        acq_valid: torch.Tensor,
        cand_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict candidate gains. B = batch size, K = acquired views, M = candidates."""
        # Use only the unit camera directions, ignoring the distance component of each pose
        acquired_directions = acq_pose[..., :3]    # (B, K, 3)
        candidate_directions = cand_pose[..., :3]  # (B, M, 3)

        # Compare each candidate with every acquired camera
        cosine = candidate_directions @ acquired_directions.transpose(-1, -2)
        abs_cosine = cosine.abs()  # (B, M, K)

        # Opposite views can constrain the same silhouette volume, so use |cosine| to 
        # measure axis similarity. Convert it to an angle normalized by pi, and retain 
        # the signed cosine to distinguish opposite views.
        antipodal_angle = torch.acos(abs_cosine.clamp(0.0, 1.0 - 1e-6)) / np.pi
        pair_features = [cosine, abs_cosine, antipodal_angle]

        # Optionally include the vertical component (sine of elevation) of both camera directions.
        # This is disabled in our experiment to preserve rotation invariance.
        if self.use_elev:
            candidate_elevation = candidate_directions[..., 2:3].expand_as(cosine)
            acquired_elevation = acquired_directions[..., 2:3].transpose(-1, -2).expand_as(cosine)
            pair_features.extend([candidate_elevation, acquired_elevation])

        # Use the same MLP to encode each camera pair, producing d features per pair (B, M, K, d)
        pair_embeddings = self.pair_mlp(torch.stack(pair_features, dim=-1))

        # Mask padded acquired cameras so they do not affect pooling or geometric summaries
        valid_pairs = acq_valid.unsqueeze(1)         # (B, 1, K)
        embedding_mask = valid_pairs.unsqueeze(-1)   # (B, 1, K, 1)
        acquired_counts = acq_valid.sum(dim=-1, keepdim=True).clamp_min(1.0)

        # Combine each candidate's relationships with all acquired cameras using mean 
        # and max pooling. The mean captures overall responses and the max preserves the 
        # strongest response per feature.
        pair_mean = (
            (pair_embeddings * embedding_mask).sum(dim=2)
            / embedding_mask.sum(dim=2).clamp_min(1.0)
        )
        pair_max = pair_embeddings.masked_fill(~embedding_mask, -1e9).amax(dim=2)

        # Provide the closest-axis similarity, average axis similarity, and log of acquired count
        # The count lets the model account for how many views have already been acquired
        max_similarity = abs_cosine.masked_fill(~valid_pairs, -1.0).amax(dim=-1)
        mean_similarity = (abs_cosine * valid_pairs).sum(dim=-1) / acquired_counts
        log_count = acquired_counts.log().expand_as(max_similarity)
        summary_features = [max_similarity, mean_similarity, log_count]

        if self.use_elev:
            summary_features.append(candidate_directions[..., 2])

        # Project the geometric summaries to d features, add the pooled features, 
        # and normalize We now have one token per candidate describing its relationship 
        # to the acquired views (B, M, d)
        summary_embedding = self.sum_proj(torch.stack(summary_features, dim=-1))
        tokens = self.norm(pair_mean + pair_max + summary_embedding)

        # Unlike ViewSelector, attend across candidates rather than acquired views
        # Each prediction can now depend on the other available candidates, excluding padding
        padding_mask = ~cand_valid if cand_valid is not None else None
        context, _ = self.cand_attn(
            tokens, tokens, tokens,
            key_padding_mask=padding_mask, need_weights=False,
        )

        # Combine each candidate's own token with its attention context (2d features) to predict one gain
        return self.head(torch.cat([tokens, context], dim=-1)).squeeze(-1)


def _collate_relative_pose(batch):
    """Pad acquired and candidate camera sets to form a batch."""
    acquired, candidates, gains = zip(*batch)
    batch_size = len(batch)
    max_acquired = max(map(len, acquired))
    max_candidates = max(map(len, candidates))

    # Pad poses with zeros and gains with NaN to exclude padded candidates from the loss
    acq_pad = torch.zeros(batch_size, max_acquired, acquired[0].shape[-1])
    cand_pad = torch.zeros(batch_size, max_candidates, candidates[0].shape[-1])
    gain_pad = torch.full((batch_size, max_candidates), float("nan"))

    # Mask padded candidates in self-attention as well as padded acquired cameras in pooling
    acq_valid = torch.zeros(batch_size, max_acquired, dtype=torch.bool)
    cand_valid = torch.zeros(batch_size, max_candidates, dtype=torch.bool)

    for i, (a, c, g) in enumerate(zip(acquired, candidates, gains)):
        num_acquired = len(a)
        num_candidates = len(c)
        acq_pad[i, :num_acquired] = a
        cand_pad[i, :num_candidates] = c
        gain_pad[i, :len(g)] = g
        acq_valid[i, :num_acquired] = True
        cand_valid[i, :num_candidates] = True

    return acq_pad, cand_pad, acq_valid, cand_valid, gain_pad


def fit_relative_pose_estimation(
    train_rows: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    val_rows: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    d: int = 48,
    use_elev: bool = False,
    epochs: int = 35,
    seed: int = 41,
    gain_scale: float = 20.0,
    history: list | None = None,
) -> RelativePoseEstimation:
    """
    Train the relative selector and retain the lowest-validation-loss model.

    Uses the same Huber regression and pairwise ranking objective as ViewSelector.
    If supplied, history is populated with the training and validation losses.
    """
    torch.manual_seed(seed)

    # Shuffle only the training states using a reproducible random generator
    train_loader = DataLoader(
        train_rows, batch_size=32, shuffle=True,
        collate_fn=_collate_relative_pose,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(
        val_rows, batch_size=32, shuffle=False,
        collate_fn=_collate_relative_pose,
    )

    model = RelativePoseEstimation(d=d, use_elev=use_elev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)

    best, checkpoint = float("inf"), None
    for epoch in range(1, epochs + 1):
        train_loss = None

        # Only track gradients and update model parameters during the training pass
        for loader, training in ((train_loader, True), (validation_loader, False)):
            model.train(training)
            total = 0.0

            with torch.set_grad_enabled(training):
                for acquired, candidates, acq_valid, cand_valid, gains in loader:
                    predictions = model(acquired, candidates, acq_valid, cand_valid)

                    # Reuse the original regression and ranking loss, scaling gains 
                    # by gain_scale (divide at inference)
                    loss = selector_loss(predictions, gains * gain_scale)
                    if training:
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    total += loss.item() * len(gains)

            # Aggregate batch losses by the number of starting states
            loss_value = total / len(loader.dataset)
            if training:
                train_loss = loss_value
                continue

            if history is not None:
                history.append({
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_loss": loss_value,
                })

            # Retain the checkpoint with the lowest validation loss
            if loss_value < best:
                best = loss_value
                checkpoint = {k: v.clone() for k, v in model.state_dict().items()}

    if checkpoint is not None:
        model.load_state_dict(checkpoint)
    model.eval()
    return model
