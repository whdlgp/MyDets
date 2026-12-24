# based on: D-FINE decoder (DFINETransformer, DFINECriterion)
# differences:
#   - not implemented, unused by the official configs:
#       - learned query content
#       - discrete sampling
#       - class-agnostic query selection
#       - wide layers
#       - eval on an earlier layer
#       - focal loss and softmax classification
#       - IoU-weighted box loss
#   - fixed:
#       - dropout: 0
#       - valid anchor eps: 0.01
#       - up: 0.5
#       - matcher costs: class 2, box 5, giou 2
#       - matcher focal: alpha 0.25, gamma 2
#       - varifocal loss: alpha 0.75, gamma 2
#       - matchability-aware loss: gamma 1.5

from collections.abc import Callable
import copy
import math

from scipy.optimize import linear_sum_assignment
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.ops import MLP

from engine.common.structures import Detections, Targets
from ..base import Head


def cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    """Convert cxcywh boxes to xyxy, where a negative width or height becomes zero.

    Args:
        boxes: boxes of shape (..., 4).

    Returns:
        Boxes of shape (..., 4).
    """
    centers = boxes[..., :2]
    halves = boxes[..., 2:].clamp(min=0) / 2
    return torch.cat([centers - halves, centers + halves], dim=-1)


def paired_iou(first: Tensor, second: Tensor) -> tuple[Tensor, Tensor]:
    """Compute the IoU and the GIoU of each pair of xyxy boxes.

    Args:
        first: boxes of shape (..., 4).
        second: boxes of shape (..., 4), broadcast with the first.

    Returns:
        IoU and GIoU of shape (...), NaN for a pair without area.
    """
    area_first = (first[..., 2:] - first[..., :2]).prod(-1)
    area_second = (second[..., 2:] - second[..., :2]).prod(-1)
    intersection = (torch.min(first[..., 2:], second[..., 2:]) - torch.max(first[..., :2], second[..., :2])).clamp(min=0).prod(-1)
    union = area_first + area_second - intersection
    iou = intersection / union
    enclosure = (torch.max(first[..., 2:], second[..., 2:]) - torch.min(first[..., :2], second[..., :2])).clamp(min=0).prod(-1)
    return iou, iou - (enclosure - union) / enclosure


class DeformableAttention(nn.Module):
    """Multi-scale deformable attention without the value and output projections, with offsets scaled by the reference box."""

    def __init__(self, channels: int, num_heads: int, num_points: tuple[int, ...]) -> None:
        """Initialize the layers.

        Args:
            channels: channels of the queries and the values, divisible by num_heads.
            num_heads: number of attention heads.
            num_points: number of sampling points of each level.
        """
        super().__init__()
        self.num_heads = num_heads
        self.num_points = list(num_points)
        total = sum(num_points)
        self.offsets = nn.Linear(channels, num_heads * total * 2)
        self.weights = nn.Linear(channels, num_heads * total)
        point_scale = torch.cat([torch.full((count,), 1.0 / count) for count in num_points])
        self.register_buffer("point_scale", point_scale, persistent=False)

        # the k-th point of a level starts at k steps from the center, in the direction of its head
        angles = torch.arange(num_heads) * 2 * math.pi / num_heads
        directions = torch.stack([angles.cos(), angles.sin()], dim=1)
        directions = directions / directions.abs().max(dim=1, keepdim=True).values
        steps = torch.cat([torch.arange(1, count + 1) for count in num_points]).float()
        nn.init.zeros_(self.offsets.weight)
        self.offsets.bias.data.copy_((directions[:, None] * steps[None, :, None]).flatten())
        nn.init.zeros_(self.weights.weight)
        nn.init.zeros_(self.weights.bias)

    def forward(self, queries: Tensor, boxes: Tensor, values: list[Tensor]) -> Tensor:
        """Sample the values of every level around the reference boxes.

        Args:
            queries: queries of shape (B, N, C).
            boxes: reference cxcywh boxes of shape (B, N, 4).
            values: values of each level of shape (B * num_heads, C / num_heads, h, w).

        Returns:
            Sampled values of shape (B, N, C).
        """
        batch, count = queries.shape[:2]
        offsets = self.offsets(queries).reshape(batch, count, self.num_heads, -1, 2)
        weights = self.weights(queries).reshape(batch, count, self.num_heads, -1).softmax(-1)

        # sampling locations in [0, 1], as the grid of grid_sample in [-1, 1]
        scales = self.point_scale[:, None] * boxes[:, :, None, None, 2:] * 0.5
        locations = boxes[:, :, None, None, :2] + offsets * scales
        grids = (2 * locations - 1).transpose(1, 2).flatten(0, 1)
        sampled = []

        for value, grid in zip(values, grids.split(self.num_points, dim=2)):
            sampled.append(F.grid_sample(value, grid, mode="bilinear", padding_mode="zeros", align_corners=False))

        # weighted sum of the points, with the heads back in the channels
        weights = weights.transpose(1, 2).flatten(0, 1)[:, None]
        output = (torch.cat(sampled, dim=-1) * weights).sum(-1)
        return output.reshape(batch, -1, count).transpose(1, 2)


class Gate(nn.Module):
    """Gated sum of two inputs, normalized."""

    def __init__(self, channels: int) -> None:
        """Initialize the layers, with both gates at 0.5.

        Args:
            channels: channels of each input.
        """
        super().__init__()
        self.gate = nn.Linear(2 * channels, 2 * channels)
        self.norm = nn.LayerNorm(channels)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, first: Tensor, second: Tensor) -> Tensor:
        """Compute the gated sum.

        Args:
            first: input of shape (B, N, C).
            second: input of shape (B, N, C).

        Returns:
            Output of shape (B, N, C).
        """
        gates = self.gate(torch.cat([first, second], dim=-1)).sigmoid()
        gate_first, gate_second = gates.chunk(2, dim=-1)
        return self.norm(gate_first * first + gate_second * second)


class DecoderLayer(nn.Module):
    """Self-attention, deformable cross-attention merged by a gate, and a feed-forward network."""

    def __init__(self, channels: int, ffn_channels: int, num_heads: int, num_points: tuple[int, ...], activation: Callable[..., nn.Module]) -> None:
        """Initialize the layers.

        Args:
            channels: channels of the queries.
            ffn_channels: hidden channels of the feed-forward network.
            num_heads: number of attention heads.
            num_points: number of sampling points of each level.
            activation: function that creates the activation of the feed-forward network.
        """
        super().__init__()
        self.self_attention = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(channels)
        self.cross_attention = DeformableAttention(channels, num_heads, num_points)
        self.gate = Gate(channels)
        self.linear1 = nn.Linear(channels, ffn_channels)
        self.linear2 = nn.Linear(ffn_channels, channels)
        self.act = activation()
        self.norm2 = nn.LayerNorm(channels)
        nn.init.xavier_uniform_(self.linear1.weight)
        nn.init.xavier_uniform_(self.linear2.weight)

    def forward(self, queries: Tensor, boxes: Tensor, values: list[Tensor], mask: Tensor | None, position: Tensor) -> Tensor:
        """Compute the layer.

        Args:
            queries: queries of shape (B, N, C).
            boxes: reference cxcywh boxes of shape (B, N, 4).
            values: values of each level for the cross-attention.
            mask: self-attention mask of shape (N, N) where True blocks, or None for no mask.
            position: position embedding of the boxes of shape (B, N, C).

        Returns:
            Queries of shape (B, N, C).
        """
        query = queries + position
        queries = self.norm1(queries + self.self_attention(query, query, queries, need_weights=False, attn_mask=mask)[0])
        sampled = self.cross_attention(queries + position, boxes, values)
        queries = self.gate(queries, sampled)
        queries = queries + self.linear2(self.act(self.linear1(queries)))
        return self.norm2(queries.clamp(-65504, 65504))


class QualityEstimator(nn.Module):
    """Location quality from the top probabilities of the distance distributions, added to the class logits."""

    def __init__(self, num_bins: int, activation: Callable[..., nn.Module]) -> None:
        """Initialize the layers, adding zero at first.

        Args:
            num_bins: number of bins of the distribution of each side.
            activation: function that creates the activation of the MLP.
        """
        super().__init__()
        self.num_bins = num_bins
        self.mlp = MLP(20, [64, 1], activation_layer=activation)
        nn.init.zeros_(self.mlp[-2].weight)
        nn.init.zeros_(self.mlp[-2].bias)

    def forward(self, logits: Tensor, corners: Tensor) -> Tensor:
        """Add the location quality to the logits.

        Args:
            logits: class logits of shape (B, N, K).
            corners: distribution logits of the four sides of shape (B, N, 4 * num_bins).

        Returns:
            Logits of shape (B, N, K).
        """
        probabilities = corners.unflatten(-1, (4, self.num_bins)).softmax(-1)
        top = probabilities.topk(4, dim=-1).values
        statistics = torch.cat([top, top.mean(-1, keepdim=True)], dim=-1).flatten(-2)
        return logits + self.mlp(statistics)


class DFINEDecoderLike(Head):
    """D-FINE decoder with fine-grained distribution refinement, its query selection, denoising and losses.

    The encoder memory proposes the top queries, the layers refine one distribution per box side, and the boxes of every layer are relative to the first boxes.
    """

    def __init__(
        self, in_channels: list[int], in_strides: list[int], num_classes: int,
        hidden_channels: int = 256, ffn_channels: int = 1024, num_heads: int = 8, num_layers: int = 4, num_points: tuple[int, ...] = (3, 6, 3),
        num_queries: int = 300, num_denoising: int = 100, label_noise_ratio: float = 0.5, box_noise_scale: float = 1.0,
        reg_max: int = 32, reg_scale: float = 4.0,
        cls_weight: float = 1.0, l1_weight: float = 5.0, giou_weight: float = 2.0, fgl_weight: float = 0.15, ddf_weight: float = 1.5,
        activation: Callable[..., nn.Module] = nn.ReLU, use_mal: bool = False
    ) -> None:
        """Initialize the head.

        Args:
            in_channels: channels of each input feature map, which are all the same.
            in_strides: stride of each input feature map.
            num_classes: number of object classes.
            hidden_channels: channels of the queries, divisible by num_heads. Defaults to 256.
            ffn_channels: hidden channels of the feed-forward network of each layer. Defaults to 1024.
            num_heads: number of attention heads. Defaults to 8.
            num_layers: number of decoder layers, 3 for the s size. Defaults to 4.
            num_points: number of sampling points of each level, one per input feature map. Defaults to (3, 6, 3).
            num_queries: number of queries. Defaults to 300.
            num_denoising: number of denoising queries in training, none when 0. Defaults to 100.
            label_noise_ratio: twice the probability that a denoising query has a random label. Defaults to 0.5.
            box_noise_scale: scale of the noise of the denoising boxes, relative to their half sizes. Defaults to 1.0.
            reg_max: number of bins of the distribution of each side minus one, even. Defaults to 32.
            reg_scale: distance scale of the bins, where the outer bins are at reg_scale box sizes. Defaults to 4.0.
            cls_weight: weight of the class loss. Defaults to 1.0.
            l1_weight: weight of the L1 loss of the boxes. Defaults to 5.0.
            giou_weight: weight of the GIoU loss. Defaults to 2.0.
            fgl_weight: weight of the fine-grained localization loss. Defaults to 0.15.
            ddf_weight: weight of the decoupled distillation focal loss. Defaults to 1.5.
            activation: function that creates the activation of the feed-forward networks and the MLPs, such as an activation class. Defaults to nn.ReLU.
            use_mal: class loss of DEIM, the matchability-aware loss, instead of the varifocal loss. Defaults to False.
        """
        super().__init__(in_channels, in_strides, num_classes)

        if len(set(in_channels)) != 1:
            raise ValueError(f"expected the same channels in every level, got {in_channels}")

        if len(num_points) != len(in_channels):
            raise ValueError(f"expected one number of points per level, got {num_points} for {len(in_channels)} levels")

        self.num_heads = num_heads
        self.num_queries = num_queries
        self.num_denoising = num_denoising
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale
        self.reg_max = reg_max
        self.reg_scale = reg_scale
        self.cls_weight = cls_weight
        self.l1_weight = l1_weight
        self.giou_weight = giou_weight
        self.fgl_weight = fgl_weight
        self.ddf_weight = ddf_weight
        self.use_mal = use_mal
        channels = hidden_channels
        prior = -math.log((1 - 0.01) / 0.01)

        # input projections, only when the channels differ
        if in_channels[0] == channels:
            self.projections = nn.ModuleList([nn.Identity() for _ in in_channels])
        else:
            self.projections = nn.ModuleList([
                nn.Sequential(nn.Conv2d(in_channels[0], channels, 1, bias=False), nn.BatchNorm2d(channels))
                for _ in in_channels
            ])

            for projection in self.projections:
                nn.init.xavier_uniform_(projection[0].weight)

        # query selection from the encoder memory
        self.enc_output = nn.Sequential(nn.Linear(channels, channels), nn.LayerNorm(channels))
        self.enc_score = nn.Linear(channels, num_classes)
        self.enc_box = MLP(channels, [channels, channels, 4], activation_layer=activation)
        nn.init.xavier_uniform_(self.enc_output[0].weight)
        nn.init.constant_(self.enc_score.bias, prior)

        # denoising queries, where the label num_classes is the padding
        if num_denoising > 0:
            self.denoising_embedding = nn.Embedding(num_classes + 1, channels, padding_idx=num_classes)

        # decoder layers, starting from the same weights
        layer = DecoderLayer(channels, ffn_channels, num_heads, num_points, activation)
        estimator = QualityEstimator(reg_max + 1, activation)
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])
        self.estimators = nn.ModuleList([copy.deepcopy(estimator) for _ in range(num_layers)])
        self.query_position = MLP(4, [2 * channels, channels], activation_layer=activation)
        self.pre_box = MLP(channels, [channels, channels, 4], activation_layer=activation)
        self.scores = nn.ModuleList([nn.Linear(channels, num_classes) for _ in range(num_layers)])
        self.box_heads = nn.ModuleList([
            MLP(channels, [channels, channels, 4 * (reg_max + 1)], activation_layer=activation)
            for _ in range(num_layers)
        ])
        nn.init.xavier_uniform_(self.query_position[0].weight)
        nn.init.xavier_uniform_(self.query_position[3].weight)

        for score in self.scores:
            nn.init.constant_(score.bias, prior)

        # the box predictions start at zero, the last linear of each MLP before its dropout
        for mlp in [self.enc_box, self.pre_box] + list(self.box_heads):
            nn.init.zeros_(mlp[-2].weight)
            nn.init.zeros_(mlp[-2].bias)

        # distances of the bins: zero at the center, growing exponentially to reg_scale / 2 next to the ends, reg_scale at the ends
        half = reg_max // 2
        outer = 0.5 * reg_scale
        step = (outer + 1) ** (2 / (reg_max - 2))
        left = [1 - step ** (half - n) for n in range(1, half)]
        right = [step ** (n - half) - 1 for n in range(half + 1, reg_max)]
        self.register_buffer("bins", torch.tensor([-2 * outer] + left + [0.0] + right + [2 * outer]), persistent=False)

    def forward(self, features: list[Tensor], targets: list[Targets] | None = None) -> dict[str, Tensor]:
        """Select the queries from the memory and refine their boxes through the layers.

        Args:
            features: neck feature maps, from high to low resolution.
            targets: ground truth for the denoising queries in training. Defaults to None.

        Returns:
            "logits" of shape (B, Nq, K) and "boxes" of shape (B, Nq, 4) as normalized cxcywh of the last layer, and in training also:
            "corners" of shape (B, Nq, 4 * (reg_max + 1)) as the logits of the distribution of each side of the last layer,
            "aux_logits", "aux_boxes" and "aux_corners" of the earlier layers, stacked first,
            "pre_logits" and "pre_boxes" of the first boxes, "enc_logits" and "enc_boxes" of the selected queries,
            and with ground truth boxes "dn_logits", "dn_boxes", "dn_corners" of every layer and "dn_pre_logits", "dn_pre_boxes" of the denoising queries.
        """
        projected = [projection(feature) for projection, feature in zip(self.projections, features)]
        shapes = [tuple(feature.shape[-2:]) for feature in projected]
        counts = [height * width for height, width in shapes]
        memory = torch.cat([feature.flatten(2).transpose(1, 2) for feature in projected], dim=1)
        anchors = []

        # anchors of the cells, in logits and infinite near the borders
        for level, (height, width) in enumerate(shapes):
            rows = (torch.arange(height, dtype=torch.float32, device=memory.device) + 0.5) / height
            columns = (torch.arange(width, dtype=torch.float32, device=memory.device) + 0.5) / width
            ys, xs = torch.meshgrid(rows, columns, indexing="ij")
            sizes = torch.full_like(xs, 0.05 * 2 ** level)
            anchors.append(torch.stack([xs, ys, sizes, sizes], dim=-1).flatten(0, 1))

        anchors = torch.cat(anchors)
        valid = ((anchors > 0.01) & (anchors < 0.99)).all(-1, keepdim=True)
        anchors = torch.logit(anchors).masked_fill(~valid, torch.inf)

        # query selection by the highest class logit of the valid cells
        selected = self.enc_output(memory * valid)
        enc_logits = self.enc_score(selected)
        indices = enc_logits.max(-1).values.topk(self.num_queries, dim=1).indices
        top_memory = selected.gather(1, indices[..., None].expand(-1, -1, selected.shape[-1]))
        top_logits = enc_logits.gather(1, indices[..., None].expand(-1, -1, self.num_classes))
        enc_boxes = self.enc_box(top_memory) + anchors[indices]
        queries = top_memory.detach()
        reference = enc_boxes.detach()
        mask = None
        num_denoising = 0

        # denoising queries in front of the selected ones
        if self.training and targets is not None:
            denoising = self.denoise(targets)

            if denoising is not None:
                dn_queries, dn_reference, mask = denoising
                num_denoising = dn_queries.shape[1]
                queries = torch.cat([dn_queries, queries], dim=1)
                reference = torch.cat([dn_reference, reference], dim=1)

        # values of the cross-attention, split by head and by level
        values = memory.unflatten(-1, (self.num_heads, -1)).permute(0, 2, 3, 1).flatten(0, 1)
        values = [value.unflatten(-1, shape) for value, shape in zip(values.split(counts, dim=-1), shapes)]

        # layers, each adding to the distributions of the previous one, with boxes relative to the first boxes
        boxes = reference.sigmoid()
        previous_queries = 0
        previous_corners = 0
        layer_logits, layer_boxes, layer_corners = [], [], []

        for i, layer in enumerate(self.layers):
            position = self.query_position(boxes).clamp(-10, 10)
            queries = layer(queries, boxes, values, mask, position)

            if i == 0:
                pre_boxes = (self.pre_box(queries) + torch.logit(boxes, 1e-5)).sigmoid()
                pre_logits = self.scores[0](queries)
                initial = pre_boxes.detach()

            corners = self.box_heads[i](queries + previous_queries) + previous_corners
            distances = (corners.unflatten(-1, (4, self.reg_max + 1)).softmax(-1) @ self.bins).float()
            units = initial[..., 2:] / self.reg_scale
            low = initial[..., :2] - (0.5 * self.reg_scale + distances[..., :2]) * units
            high = initial[..., :2] + (0.5 * self.reg_scale + distances[..., 2:]) * units
            boxes = torch.cat([(low + high) / 2, high - low], dim=-1)

            if self.training or i == len(self.layers) - 1:
                layer_logits.append(self.estimators[i](self.scores[i](queries), corners))
                layer_boxes.append(boxes)
                layer_corners.append(corners)

            boxes = boxes.detach()
            previous_queries = queries.detach()
            previous_corners = corners

        if not self.training:
            return {"logits": layer_logits[-1], "boxes": layer_boxes[-1]}

        # the denoising queries apart from the selected ones
        dn_logits, logits = torch.stack(layer_logits).split([num_denoising, self.num_queries], dim=2)
        dn_boxes, boxes = torch.stack(layer_boxes).split([num_denoising, self.num_queries], dim=2)
        dn_corners, corners = torch.stack(layer_corners).split([num_denoising, self.num_queries], dim=2)
        dn_pre_logits, pre_logits = pre_logits.split([num_denoising, self.num_queries], dim=1)
        dn_pre_boxes, pre_boxes = pre_boxes.split([num_denoising, self.num_queries], dim=1)
        outputs = {
            "logits": logits[-1],
            "boxes": boxes[-1],
            "corners": corners[-1],
            "aux_logits": logits[:-1],
            "aux_boxes": boxes[:-1],
            "aux_corners": corners[:-1],
            "pre_logits": pre_logits,
            "pre_boxes": pre_boxes,
            "enc_logits": top_logits,
            "enc_boxes": enc_boxes.sigmoid()
        }

        if num_denoising > 0:
            outputs["dn_logits"] = dn_logits
            outputs["dn_boxes"] = dn_boxes
            outputs["dn_corners"] = dn_corners
            outputs["dn_pre_logits"] = dn_pre_logits
            outputs["dn_pre_boxes"] = dn_pre_boxes

        return outputs

    def denoise(self, targets: list[Targets]) -> tuple[Tensor, Tensor, Tensor] | None:
        """Make the denoising queries from groups of noised ground truth, each with positive copies and then negative copies of larger noise.

        Args:
            targets: ground truth of each image.

        Returns:
            Queries of shape (B, Ndn, C), reference boxes in logits of shape (B, Ndn, 4),
            and the self-attention mask of shape (Ndn + Nq, Ndn + Nq) where True blocks, or None without denoising queries or ground truth boxes.
        """
        most = max(len(target.labels) for target in targets)

        if self.num_denoising == 0 or most == 0:
            return None

        groups = max(self.num_denoising // most, 1)
        size = 2 * most * groups
        device = targets[0].boxes.device

        # ground truth padded to the largest number of boxes, with the padding label num_classes
        labels = torch.full((len(targets), most), self.num_classes, dtype=torch.int32, device=device)
        boxes = torch.zeros(len(targets), most, 4, device=device)
        real = torch.zeros(len(targets), most, dtype=torch.bool, device=device)

        for i, target in enumerate(targets):
            count = len(target.labels)
            labels[i, :count] = target.labels
            boxes[i, :count] = target.boxes
            real[i, :count] = True

        labels = labels.repeat(1, 2 * groups)
        boxes = boxes.repeat(1, 2 * groups, 1)
        real = real.repeat(1, 2 * groups)
        negative = (torch.arange(size, device=device) % (2 * most) >= most).float()[None, :, None]

        # random labels at the rate of half of label_noise_ratio
        if self.label_noise_ratio > 0:
            noise = torch.rand(labels.shape, device=device)
            random_labels = torch.randint(0, self.num_classes, labels.shape, dtype=labels.dtype, device=device)
            labels = torch.where((noise < self.label_noise_ratio * 0.5) & real, random_labels, labels)

        # corners moved by up to half of the size, the negative ones by half to one size
        if self.box_noise_scale > 0:
            corners = cxcywh_to_xyxy(boxes)
            halves = boxes[..., 2:].repeat(1, 1, 2) * 0.5 * self.box_noise_scale
            signs = torch.randint(0, 2, boxes.shape, dtype=boxes.dtype, device=device) * 2.0 - 1.0
            scales = torch.rand(boxes.shape, device=device) + negative
            corners = (corners + signs * scales * halves).clamp(0, 1)
            centers = (corners[..., :2] + corners[..., 2:]) / 2
            sizes = (corners[..., 2:] - corners[..., :2]).abs()
            boxes = torch.cat([centers, sizes], dim=-1)

        # the denoising groups do not see each other, and the selected queries do not see them
        group_ids = torch.arange(size, device=device) // (2 * most)
        mask = torch.zeros(size + self.num_queries, size + self.num_queries, dtype=torch.bool, device=device)
        mask[:size, :size] = group_ids[:, None] != group_ids[None]
        mask[size:, :size] = True
        return self.denoising_embedding(labels), torch.logit(boxes, 1e-5), mask

    def decode(self, outputs: dict[str, Tensor], max_detections: int = 300) -> list[Detections]:
        """Keep the highest scores over every query and class, without NMS.

        Args:
            outputs: raw outputs of forward.
            max_detections: number of detections of an image. Defaults to 300.

        Returns:
            Detections of each image.
        """
        scores = outputs["logits"].sigmoid().flatten(1)
        count = min(max_detections, scores.shape[1])
        top_scores, indices = scores.topk(count, dim=1)
        labels = indices % self.num_classes
        queries = indices // self.num_classes
        boxes = outputs["boxes"].gather(1, queries[..., None].expand(-1, -1, 4))
        return [Detections(image_boxes, image_scores, image_labels) for image_boxes, image_scores, image_labels in zip(boxes, top_scores, labels)]

    def match(self, logits: Tensor, boxes: Tensor, targets: list[Targets]) -> list[tuple[Tensor, Tensor]]:
        """Match the queries to the ground truth of each image one to one by the Hungarian algorithm.

        Args:
            logits: class logits of shape (B, N, K).
            boxes: cxcywh boxes of shape (B, N, 4).
            targets: ground truth of each image.

        Returns:
            Query indices in ascending order and their ground truth indices of each image.
        """
        sizes = [len(target.labels) for target in targets]
        gt_boxes = torch.cat([target.boxes.float() for target in targets])
        gt_labels = torch.cat([target.labels for target in targets])
        gt_images = torch.arange(len(targets)).repeat_interleave(torch.tensor(sizes)).to(boxes.device)
        matching = []

        # costs of every ground truth box to every query of its image
        with torch.no_grad():
            # focal cost of the class
            probabilities = logits.sigmoid()[gt_images, :, gt_labels]
            negative = 0.75 * probabilities ** 2 * -torch.log(1 - probabilities + 1e-8)
            positive = 0.25 * (1 - probabilities) ** 2 * -torch.log(probabilities + 1e-8)

            # L1 cost and GIoU cost of the box
            image_boxes = boxes[gt_images]
            gt_boxes = gt_boxes[:, None]
            l1 = (image_boxes - gt_boxes).abs().sum(-1)
            giou = paired_iou(cxcywh_to_xyxy(image_boxes), cxcywh_to_xyxy(gt_boxes))[1]

            cost = 5 * l1 + 2 * (positive - negative) - 2 * giou
            cost = torch.where(cost.isnan(), 1.0, cost).cpu()

        # each image with its own ground truth boxes
        for image_cost in cost.split(sizes):
            rows, columns = linear_sum_assignment(image_cost.T.numpy())
            matching.append((torch.as_tensor(rows), torch.as_tensor(columns)))

        return matching

    def unite(self, matchings: list[list[tuple[Tensor, Tensor]]]) -> list[tuple[Tensor, Tensor]]:
        """Unite the matchings of several outputs, each query keeping the ground truth it is matched to most often.

        Args:
            matchings: matching of each output, from match.

        Returns:
            Query indices and their ground truth indices of each image.
        """
        united = []

        for i in range(len(matchings[0])):
            stacked = torch.cat([torch.stack(matching[i], dim=1) for matching in matchings])
            unique, counts = torch.unique(stacked, dim=0, return_counts=True)
            order = counts.argsort(descending=True, stable=True)
            queries = unique[order, 0]
            columns = unique[order, 1]

            # the first of each query in the order of the counts
            positions = torch.arange(len(queries), device=queries.device)
            first = torch.full((self.num_queries,), len(queries), device=queries.device).scatter_reduce(0, queries, positions, "amin")
            keep = first[queries] == positions
            united.append((queries[keep], columns[keep]))

        return united

    def gather(self, matching: list[tuple[Tensor, Tensor]], targets: list[Targets]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Put the matched pairs of every image in a row.

        Args:
            matching: query indices and their ground truth indices of each image.
            targets: ground truth of each image.

        Returns:
            Image indices, query indices, cxcywh ground truth boxes and labels of the pairs.
        """
        counts = torch.tensor([len(rows) for rows, _ in matching])
        image_ids = torch.arange(len(matching)).repeat_interleave(counts)
        query_ids = torch.cat([rows for rows, _ in matching])

        # ground truth indices in the row of every image
        starts = torch.tensor([0] + [len(target.labels) for target in targets[:-1]]).cumsum(0)
        gt_ids = torch.cat([columns for _, columns in matching]) + starts[image_ids]

        # one copy to the device
        image_ids, query_ids, gt_ids = torch.stack([image_ids, query_ids, gt_ids]).to(targets[0].boxes.device)
        gt_boxes = torch.cat([target.boxes.float() for target in targets])[gt_ids]
        gt_labels = torch.cat([target.labels for target in targets])[gt_ids]
        return image_ids, query_ids, gt_boxes, gt_labels

    def varifocal(self, logits: Tensor, boxes: Tensor, pairs: tuple[Tensor, Tensor, Tensor, Tensor], num: float) -> Tensor:
        """Compute the varifocal loss, or the matchability-aware loss with use_mal, where the target of a matched query comes from its IoU at its class.

        Args:
            logits: class logits of shape (B, N, K).
            boxes: cxcywh boxes of shape (B, N, 4).
            pairs: matched pairs from gather.
            num: normalizer of the loss.

        Returns:
            Loss summed over the queries and classes, divided by num.
        """
        image_ids, query_ids, gt_boxes, gt_labels = pairs
        iou = paired_iou(cxcywh_to_xyxy(boxes[image_ids, query_ids]), cxcywh_to_xyxy(gt_boxes))[0].detach()
        target = torch.zeros_like(logits)
        target[image_ids, query_ids, gt_labels] = iou.to(logits.dtype)
        matched = torch.zeros_like(logits, dtype=torch.bool)
        matched[image_ids, query_ids, gt_labels] = True

        # the unmatched entries are weighted by their own probability, the matched ones by their target, or by 1 with the IoU ** 1.5 as the target
        probabilities = logits.sigmoid().detach()

        if self.use_mal:
            target = target ** 1.5
            weight = probabilities ** 1.5 * ~matched + matched
        else:
            weight = 0.75 * probabilities ** 2 * ~matched + target

        loss = F.binary_cross_entropy_with_logits(logits, target, weight=weight, reduction="none")
        return loss.sum() / num

    def box_terms(self, boxes: Tensor, pairs: tuple[Tensor, Tensor, Tensor, Tensor], num: float) -> tuple[Tensor, Tensor]:
        """Compute the L1 loss and the GIoU loss of the matched boxes.

        Args:
            boxes: cxcywh boxes of each layer, of shape (L, B, N, 4).
            pairs: matched pairs from gather, the same for every layer.
            num: normalizer of the losses.

        Returns:
            L1 loss and GIoU loss, each summed and divided by num.
        """
        image_ids, query_ids, gt_boxes, _ = pairs
        matched = boxes[:, image_ids, query_ids]
        giou = paired_iou(cxcywh_to_xyxy(matched), cxcywh_to_xyxy(gt_boxes))[1]
        return (matched - gt_boxes).abs().sum() / num, (1 - giou).sum() / num

    def side_targets(self, initial: Tensor, pairs: tuple[Tensor, Tensor, Tensor, Tensor]) -> Tensor:
        """Place the distances from the first boxes to the ground truth sides between their two nearest bins.

        Args:
            initial: first cxcywh boxes of shape (B, N, 4), without gradient.
            pairs: matched pairs from gather.

        Returns:
            Target distribution of each side of the pairs, of shape (P, 4, reg_max + 1).
        """
        image_ids, query_ids, gt_boxes, _ = pairs
        reference = initial[image_ids, query_ids]
        corners = cxcywh_to_xyxy(gt_boxes)
        units = reference[:, 2:] / self.reg_scale + 1e-16
        lows = (reference[:, :2] - corners[:, :2]) / units
        highs = (corners[:, 2:] - reference[:, :2]) / units
        distances = (torch.cat([lows, highs], dim=1) - 0.5 * self.reg_scale).flatten()

        # the two bins around each distance
        index = (self.bins[None] <= distances[:, None]).sum(1) - 1
        lower_index = index.clamp(0, self.reg_max - 1)
        lower = self.bins[lower_index]
        upper = self.bins[lower_index + 1]

        # weights by the distances to them, all on the end bin outside the bins
        inside = (index >= 0) & (index < self.reg_max)
        to_lower = (distances - lower).abs()
        to_upper = (upper - distances).abs()
        upper_weight = torch.where(inside, to_lower / (to_lower + to_upper), (index >= self.reg_max).float())

        # distribution with the two weights at their bins
        indices = torch.stack([lower_index, lower_index + 1], dim=1)
        weights = torch.stack([1 - upper_weight, upper_weight], dim=1)
        distribution = weights.new_zeros(len(distances), self.reg_max + 1)
        distribution = distribution.scatter(1, indices, weights)
        return distribution.view(-1, 4, self.reg_max + 1)

    def fine_terms(
        self, corners: Tensor, logits: Tensor, boxes: Tensor, pairs: tuple[Tensor, Tensor, Tensor, Tensor], num: float,
        sides: Tensor, balance: tuple[float, float]
    ) -> tuple[Tensor, Tensor]:
        """Compute the fine-grained localization loss and the decoupled distillation focal loss of the distributions, where the last layer teaches every layer.

        Args:
            corners: distribution logits of each layer, of shape (L, B, N, 4 * (reg_max + 1)).
            logits: class logits of each layer, of shape (L, B, N, K).
            boxes: cxcywh boxes of each layer, of shape (L, B, N, 4).
            pairs: matched pairs from gather, the same for every layer.
            num: normalizer of the localization loss.
            sides: target distributions of the matched sides from side_targets.
            balance: matched and unmatched side counts that weight the two means of the distillation.

        Returns:
            Localization loss and distillation loss, each summed over the layers.
        """
        image_ids, query_ids, gt_boxes, _ = pairs
        matched_boxes = boxes[:, image_ids, query_ids]
        iou = paired_iou(cxcywh_to_xyxy(matched_boxes), cxcywh_to_xyxy(gt_boxes))[0].detach()
        corners = corners.unflatten(-1, (4, self.reg_max + 1))

        # cross entropy to the target distributions, weighted by the IoU
        matched = F.log_softmax(corners[:, image_ids, query_ids], dim=-1)
        cross_entropy = -(sides * matched).sum(-1)
        fgl = (iou[..., None] * cross_entropy).sum() / num

        # KL divergence of every layer to the last one at temperature 5
        student = F.log_softmax(corners / 5, dim=-1)
        target = F.softmax(corners[-1].detach() / 5, dim=-1)
        divergence = F.kl_div(student, target, reduction="none").sum(-1).mean(-1)

        # weighted by the IoU of the matched queries and the score of the last layer of the others
        scores = logits[-1].detach().sigmoid().max(-1).values
        weight = scores.repeat(len(corners), 1, 1)
        weight[:, image_ids, query_ids] = iou.to(weight.dtype)
        loss = weight * 25 * divergence

        # means of the matched and the unmatched queries of a layer, weighted by the square roots of their counts
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask[image_ids, query_ids] = True
        matched_mean = (loss * mask).sum() / mask.sum().clamp(min=1)
        unmatched_mean = (loss * ~mask).sum() / (~mask).sum().clamp(min=1)
        matched_root = balance[0] ** 0.5
        unmatched_root = balance[1] ** 0.5
        ddf = (matched_mean * matched_root + unmatched_mean * unmatched_root) / (matched_root + unmatched_root)
        return fgl, ddf

    def loss(self, outputs: dict[str, Tensor], targets: list[Targets], state: dict[str, int | float]) -> dict[str, Tensor]:
        """Compute the losses of every output: the class loss on its own matching, the box and distribution losses on the united matching.

        Args:
            outputs: raw outputs of forward.
            targets: ground truth of each image.
            state: unused.

        Returns:
            "vfl" ("mal" with use_mal), "l1" and "giou" with their weights, and "fgl" and "ddf" when the outputs have the distributions,
            each summed over the outputs, and their sum under "loss". Outputs of eval mode give the losses of the last layer.
        """
        num_boxes = max(sum(len(target.labels) for target in targets), 1)
        class_key = "mal" if self.use_mal else "vfl"
        parts = {class_key: 0.0, "l1": 0.0, "giou": 0.0}

        if "corners" in outputs:
            parts["fgl"] = 0.0
            parts["ddf"] = 0.0

        # outputs with their own matching, stacked in this order: every layer, the first boxes and the selected queries
        logits = outputs["logits"][None]
        boxes = outputs["boxes"][None]
        corners = None

        if "corners" in outputs:
            logits = torch.cat([outputs["aux_logits"], logits, outputs["pre_logits"][None], outputs["enc_logits"][None]])
            boxes = torch.cat([outputs["aux_boxes"], boxes, outputs["pre_boxes"][None], outputs["enc_boxes"][None]])
            corners = torch.cat([outputs["aux_corners"], outputs["corners"][None]])

        # matching of each output for the class loss
        matching = self.match(logits.flatten(0, 1), boxes.flatten(0, 1), targets * len(logits))
        pairs = self.gather(matching, targets * len(logits))

        # united matching for the box and distribution losses
        batch = len(targets)
        matchings = [matching[i:i + batch] for i in range(0, len(matching), batch)]
        united = self.gather(self.unite(matchings), targets)
        united_count = max(len(united[0]), 1)
        sides = self.side_targets(outputs["pre_boxes"].detach(), united) if "corners" in outputs else None
        matched_sides = 4 * len(united[0])
        balance = (matched_sides, 4 * outputs["logits"].shape[:2].numel() - matched_sides)
        terms = [(logits, boxes, corners, pairs, num_boxes, united, united_count, sides)]

        # denoising outputs in the same order, with the fixed matching of their groups
        if "dn_logits" in outputs:
            most = max(len(target.labels) for target in targets)
            groups = outputs["dn_logits"].shape[2] // (2 * most)
            dn_matching = []

            for target in targets:
                count = len(target.labels)
                group_starts = torch.arange(groups)[:, None] * 2 * most
                rows = (group_starts + torch.arange(count)[None]).flatten()
                columns = torch.arange(count).repeat(groups)
                dn_matching.append((rows, columns))

            logits = torch.cat([outputs["dn_logits"], outputs["dn_pre_logits"][None]])
            boxes = torch.cat([outputs["dn_boxes"], outputs["dn_pre_boxes"][None]])
            pairs = self.gather(dn_matching * len(logits), targets * len(logits))
            dn_pairs = self.gather(dn_matching, targets)
            dn_num = num_boxes * groups
            dn_sides = self.side_targets(outputs["dn_pre_boxes"].detach(), dn_pairs)
            terms.append((logits, boxes, outputs["dn_corners"], pairs, dn_num, dn_pairs, dn_num, dn_sides))

        # weighted terms of each stack, where a NaN term counts as zero
        for logits, boxes, corners, pairs, num, box_pairs, box_num, box_sides in terms:
            varifocal = self.varifocal(logits.flatten(0, 1), boxes.flatten(0, 1), pairs, num)
            l1, giou = self.box_terms(boxes, box_pairs, box_num)
            parts[class_key] = parts[class_key] + self.cls_weight * varifocal.nan_to_num()
            parts["l1"] = parts["l1"] + self.l1_weight * l1.nan_to_num()
            parts["giou"] = parts["giou"] + self.giou_weight * giou.nan_to_num()

            if corners is not None:
                layers = len(corners)
                fgl, ddf = self.fine_terms(corners, logits[:layers], boxes[:layers], box_pairs, box_num, box_sides, balance)
                parts["fgl"] = parts["fgl"] + self.fgl_weight * fgl.nan_to_num()
                parts["ddf"] = parts["ddf"] + self.ddf_weight * ddf.nan_to_num()

        return {"loss": sum(parts.values()), **parts}
