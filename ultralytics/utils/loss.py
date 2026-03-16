# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from xmlrpc.client import Boolean

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms
import torchvision
from typing import Optional
from torchvision.utils import draw_bounding_boxes   
from ultralytics.utils.metrics import OKS_SIGMA
from ultralytics.utils.ops import crop_mask, xywh2xyxy, xyxy2xywh
from ultralytics.utils.tal import RotatedTaskAlignedAssigner, TaskAlignedAssigner, dist2bbox, dist2rbox, make_anchors
from ultralytics.utils.torch_utils import autocast
from ultralytics.utils.ops import scale_boxes # Thêm dòng import này
from .metrics import bbox_iou, probiou
from .tal import bbox2dist
from .utils import weighted_loss
from torch.nn.utils.rnn import pad_sequence
import cv2
import numpy as np
from torchvision.ops import batched_nms # Import this
import supervision as sv
import numpy.typing as npt
from supervision.detection.utils.boxes import move_boxes, move_oriented_boxes

class VarifocalLoss(nn.Module):
    """
    Varifocal loss by Zhang et al.

    https://arxiv.org/abs/2008.13367.
    """

    def __init__(self):
        """Initialize the VarifocalLoss class."""
        super().__init__()

    @staticmethod
    def forward(pred_score, gt_score, label, alpha=0.75, gamma=2.0):
        """Computes varfocal loss."""
        weight = alpha * pred_score.sigmoid().pow(gamma) * (1 - label) + gt_score * label
        with autocast(enabled=False):
            loss = (
                (F.binary_cross_entropy_with_logits(pred_score.float(), gt_score.float(), reduction="none") * weight)
                .mean(1)
                .sum()
            )
        return loss


class FocalLoss(nn.Module):
    """Wraps focal loss around existing loss_fcn(), i.e. criteria = FocalLoss(nn.BCEWithLogitsLoss(), gamma=1.5)."""

    def __init__(self):
        """Initializer for FocalLoss class with no parameters."""
        super().__init__()

    @staticmethod
    def forward(pred, label, gamma=1.5, alpha=0.25):
        """Calculates and updates confusion matrix for object detection/classification tasks."""
        loss = F.binary_cross_entropy_with_logits(pred, label, reduction="none")
        # p_t = torch.exp(-loss)
        # loss *= self.alpha * (1.000001 - p_t) ** self.gamma  # non-zero power for gradient stability

        # TF implementation https://github.com/tensorflow/addons/blob/v0.7.1/tensorflow_addons/losses/focal_loss.py
        pred_prob = pred.sigmoid()  # prob from logits
        p_t = label * pred_prob + (1 - label) * (1 - pred_prob)
        modulating_factor = (1.0 - p_t) ** gamma
        loss *= modulating_factor
        if alpha > 0:
            alpha_factor = label * alpha + (1 - label) * (1 - alpha)
            loss *= alpha_factor
        return loss.mean(1).sum()


class DFLoss(nn.Module):
    """Criterion class for computing DFL losses during training."""

    def __init__(self, reg_max=16) -> None:
        """Initialize the DFL module."""
        super().__init__()
        self.reg_max = reg_max

    def __call__(self, pred_dist, target):
        """
        Return sum of left and right DFL losses.

        Distribution Focal Loss (DFL) proposed in Generalized Focal Loss
        https://ieeexplore.ieee.org/document/9792391
        """
        target = target.clamp_(0, self.reg_max - 1 - 0.01)
        tl = target.long()  # target left
        tr = tl + 1  # target right
        wl = tr - target  # weight left
        wr = 1 - wl  # weight right
        return (
            F.cross_entropy(pred_dist, tl.view(-1), reduction="none").view(tl.shape) * wl
            + F.cross_entropy(pred_dist, tr.view(-1), reduction="none").view(tl.shape) * wr
        ).mean(-1, keepdim=True)


class BboxLoss(nn.Module):
    """Criterion class for computing training losses during training."""

    def __init__(self, reg_max=16):
        """Initialize the BboxLoss module with regularization maximum and DFL settings."""
        super().__init__()
        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        """IoU loss."""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl


class RotatedBboxLoss(BboxLoss):
    """Criterion class for computing training losses during training."""

    def __init__(self, reg_max):
        """Initialize the BboxLoss module with regularization maximum and DFL settings."""
        super().__init__(reg_max)

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        """IoU loss."""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = probiou(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, xywh2xyxy(target_bboxes[..., :4]), self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl


class KeypointLoss(nn.Module):
    """Criterion class for computing training losses."""

    def __init__(self, sigmas) -> None:
        """Initialize the KeypointLoss class."""
        super().__init__()
        self.sigmas = sigmas

    def forward(self, pred_kpts, gt_kpts, kpt_mask, area):
        """Calculates keypoint loss factor and Euclidean distance loss for predicted and actual keypoints."""
        d = (pred_kpts[..., 0] - gt_kpts[..., 0]).pow(2) + (pred_kpts[..., 1] - gt_kpts[..., 1]).pow(2)
        kpt_loss_factor = kpt_mask.shape[1] / (torch.sum(kpt_mask != 0, dim=1) + 1e-9)
        # e = d / (2 * (area * self.sigmas) ** 2 + 1e-9)  # from formula
        e = d / ((2 * self.sigmas).pow(2) * (area + 1e-9) * 2)  # from cocoeval
        return (kpt_loss_factor.view(-1, 1) * ((1 - torch.exp(-e)) * kpt_mask)).mean()


class v8DetectionLoss:
    """Criterion class for computing training losses."""

    def __init__(self, model, tal_topk=10):  # model must be de-paralleled
        """Initializes v8DetectionLoss with the model, defining model-related properties and BCE loss function."""
        device = next(model.parameters()).device  # get model device
        h = model.args  # hyperparameters

        m = model.model[-1]  # Detect() module
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.hyp = h
        self.stride = m.stride  # model strides
        self.nc = m.nc  # number of classes
        self.no = m.nc + m.reg_max * 4
        self.reg_max = m.reg_max
        self.device = device

        self.use_dfl = m.reg_max > 1

        self.assigner = TaskAlignedAssigner(topk=tal_topk, num_classes=self.nc, alpha=0.5, beta=6.0)
        self.bbox_loss = BboxLoss(m.reg_max).to(device)
        self.proj = torch.arange(m.reg_max, dtype=torch.float, device=device)

    def preprocess(self, targets, batch_size, scale_tensor):
        """Preprocesses the target counts and matches with the input batch size to output a tensor."""
        nl, ne = targets.shape
        if nl == 0:
            out = torch.zeros(batch_size, 0, ne - 1, device=self.device)
        else:
            i = targets[:, 0]  # image index
            _, counts = i.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), ne - 1, device=self.device)
            for j in range(batch_size):
                matches = i == j
                if n := matches.sum():
                    out[j, :n] = targets[matches, 1:]
            out[..., 1:5] = xywh2xyxy(out[..., 1:5].mul_(scale_tensor))
        return out

    def bbox_decode(self, anchor_points, pred_dist):
        """Decode predicted object bounding box coordinates from anchor points and distribution."""
        if self.use_dfl:
            b, a, c = pred_dist.shape  # batch, anchors, channels
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
            # pred_dist = pred_dist.view(b, a, c // 4, 4).transpose(2,3).softmax(3).matmul(self.proj.type(pred_dist.dtype))
            # pred_dist = (pred_dist.view(b, a, c // 4, 4).softmax(2) * self.proj.type(pred_dist.dtype).view(1, 1, -1, 1)).sum(2)
        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def __call__(self, preds, batch):
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size."""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)
        # dfl_conf = pred_distri.view(batch_size, -1, 4, self.reg_max).detach().softmax(-1)
        # dfl_conf = (dfl_conf.amax(-1).mean(-1) + dfl_conf.amax(-1).amin(-1)) / 2

        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            # pred_scores.detach().sigmoid() * 0.8 + dfl_conf.unsqueeze(-1) * 0.2,
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)


class v8SegmentationLoss(v8DetectionLoss):
    """Criterion class for computing training losses."""

    def __init__(self, model):  # model must be de-paralleled
        """Initializes the v8SegmentationLoss class, taking a de-paralleled model as argument."""
        super().__init__(model)
        self.overlap = model.args.overlap_mask

    def __call__(self, preds, batch):
        """Calculate and return the loss for the YOLO model."""
        loss = torch.zeros(4, device=self.device)  # box, cls, dfl
        feats, pred_masks, proto = preds if len(preds) == 3 else preds[1]
        batch_size, _, mask_h, mask_w = proto.shape  # batch size, number of masks, mask height, mask width
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        # B, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_masks = pred_masks.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        try:
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"]), 1)
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        except RuntimeError as e:
            raise TypeError(
                "ERROR ❌ segment dataset incorrectly formatted or not a segment dataset.\n"
                "This error can occur when incorrectly training a 'segment' model on a 'detect' dataset, "
                "i.e. 'yolo train model=yolo11n-seg.pt data=coco8.yaml'.\nVerify your dataset is a "
                "correctly formatted 'segment' dataset using 'data=coco8-seg.yaml' "
                "as an example.\nSee https://docs.ultralytics.com/datasets/segment/ for help."
            ) from e

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[2] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        if fg_mask.sum():
            # Bbox loss
            loss[0], loss[3] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
            )
            # Masks loss
            masks = batch["masks"].to(self.device).float()
            if tuple(masks.shape[-2:]) != (mask_h, mask_w):  # downsample
                masks = F.interpolate(masks[None], (mask_h, mask_w), mode="nearest")[0]

            loss[1] = self.calculate_segmentation_loss(
                fg_mask, masks, target_gt_idx, target_bboxes, batch_idx, proto, pred_masks, imgsz, self.overlap
            )

        # WARNING: lines below prevent Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
        else:
            loss[1] += (proto * 0).sum() + (pred_masks * 0).sum()  # inf sums may lead to nan loss

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.box  # seg gain
        loss[2] *= self.hyp.cls  # cls gain
        loss[3] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)

    @staticmethod
    def single_mask_loss(
        gt_mask: torch.Tensor, pred: torch.Tensor, proto: torch.Tensor, xyxy: torch.Tensor, area: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the instance segmentation loss for a single image.

        Args:
            gt_mask (torch.Tensor): Ground truth mask of shape (n, H, W), where n is the number of objects.
            pred (torch.Tensor): Predicted mask coefficients of shape (n, 32).
            proto (torch.Tensor): Prototype masks of shape (32, H, W).
            xyxy (torch.Tensor): Ground truth bounding boxes in xyxy format, normalized to [0, 1], of shape (n, 4).
            area (torch.Tensor): Area of each ground truth bounding box of shape (n,).

        Returns:
            (torch.Tensor): The calculated mask loss for a single image.

        Notes:
            The function uses the equation pred_mask = torch.einsum('in,nhw->ihw', pred, proto) to produce the
            predicted masks from the prototype masks and predicted mask coefficients.
        """
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)  # (n, 32) @ (32, 80, 80) -> (n, 80, 80)
        loss = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        return (crop_mask(loss, xyxy).mean(dim=(1, 2)) / area).sum()

    def calculate_segmentation_loss(
        self,
        fg_mask: torch.Tensor,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        target_bboxes: torch.Tensor,
        batch_idx: torch.Tensor,
        proto: torch.Tensor,
        pred_masks: torch.Tensor,
        imgsz: torch.Tensor,
        overlap: bool,
    ) -> torch.Tensor:
        """
        Calculate the loss for instance segmentation.

        Args:
            fg_mask (torch.Tensor): A binary tensor of shape (BS, N_anchors) indicating which anchors are positive.
            masks (torch.Tensor): Ground truth masks of shape (BS, H, W) if `overlap` is False, otherwise (BS, ?, H, W).
            target_gt_idx (torch.Tensor): Indexes of ground truth objects for each anchor of shape (BS, N_anchors).
            target_bboxes (torch.Tensor): Ground truth bounding boxes for each anchor of shape (BS, N_anchors, 4).
            batch_idx (torch.Tensor): Batch indices of shape (N_labels_in_batch, 1).
            proto (torch.Tensor): Prototype masks of shape (BS, 32, H, W).
            pred_masks (torch.Tensor): Predicted masks for each anchor of shape (BS, N_anchors, 32).
            imgsz (torch.Tensor): Size of the input image as a tensor of shape (2), i.e., (H, W).
            overlap (bool): Whether the masks in `masks` tensor overlap.

        Returns:
            (torch.Tensor): The calculated loss for instance segmentation.

        Notes:
            The batch loss can be computed for improved speed at higher memory usage.
            For example, pred_mask can be computed as follows:
                pred_mask = torch.einsum('in,nhw->ihw', pred, proto)  # (i, 32) @ (32, 160, 160) -> (i, 160, 160)
        """
        _, _, mask_h, mask_w = proto.shape
        loss = 0

        # Normalize to 0-1
        target_bboxes_normalized = target_bboxes / imgsz[[1, 0, 1, 0]]

        # Areas of target bboxes
        marea = xyxy2xywh(target_bboxes_normalized)[..., 2:].prod(2)

        # Normalize to mask size
        mxyxy = target_bboxes_normalized * torch.tensor([mask_w, mask_h, mask_w, mask_h], device=proto.device)

        for i, single_i in enumerate(zip(fg_mask, target_gt_idx, pred_masks, proto, mxyxy, marea, masks)):
            fg_mask_i, target_gt_idx_i, pred_masks_i, proto_i, mxyxy_i, marea_i, masks_i = single_i
            if fg_mask_i.any():
                mask_idx = target_gt_idx_i[fg_mask_i]
                if overlap:
                    gt_mask = masks_i == (mask_idx + 1).view(-1, 1, 1)
                    gt_mask = gt_mask.float()
                else:
                    gt_mask = masks[batch_idx.view(-1) == i][mask_idx]

                loss += self.single_mask_loss(
                    gt_mask, pred_masks_i[fg_mask_i], proto_i, mxyxy_i[fg_mask_i], marea_i[fg_mask_i]
                )

            # WARNING: lines below prevents Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
            else:
                loss += (proto * 0).sum() + (pred_masks * 0).sum()  # inf sums may lead to nan loss

        return loss / fg_mask.sum()


class v8PoseLoss(v8DetectionLoss):
    """Criterion class for computing training losses."""

    def __init__(self, model):  # model must be de-paralleled
        """Initializes v8PoseLoss with model, sets keypoint variables and declares a keypoint loss instance."""
        super().__init__(model)
        self.kpt_shape = model.model[-1].kpt_shape
        self.bce_pose = nn.BCEWithLogitsLoss()
        is_pose = self.kpt_shape == [17, 3]
        nkpt = self.kpt_shape[0]  # number of keypoints
        sigmas = torch.from_numpy(OKS_SIGMA).to(self.device) if is_pose else torch.ones(nkpt, device=self.device) / nkpt
        self.keypoint_loss = KeypointLoss(sigmas=sigmas)

    def __call__(self, preds, batch):
        """Calculate the total loss and detach it."""
        loss = torch.zeros(5, device=self.device)  # box, cls, dfl, kpt_location, kpt_visibility
        feats, pred_kpts = preds if isinstance(preds[0], list) else preds[1]
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        # B, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_kpts = pred_kpts.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        batch_size = pred_scores.shape[0]
        batch_idx = batch["batch_idx"].view(-1, 1)
        targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)
        pred_kpts = self.kpts_decode(anchor_points, pred_kpts.view(batch_size, -1, *self.kpt_shape))  # (b, h*w, 17, 3)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[3] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[4] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
            keypoints = batch["keypoints"].to(self.device).float().clone()
            keypoints[..., 0] *= imgsz[1]
            keypoints[..., 1] *= imgsz[0]

            loss[1], loss[2] = self.calculate_keypoints_loss(
                fg_mask, target_gt_idx, keypoints, batch_idx, stride_tensor, target_bboxes, pred_kpts
            )

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.pose  # pose gain
        loss[2] *= self.hyp.kobj  # kobj gain
        loss[3] *= self.hyp.cls  # cls gain
        loss[4] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)

    @staticmethod
    def kpts_decode(anchor_points, pred_kpts):
        """Decodes predicted keypoints to image coordinates."""
        y = pred_kpts.clone()
        y[..., :2] *= 2.0
        y[..., 0] += anchor_points[:, [0]] - 0.5
        y[..., 1] += anchor_points[:, [1]] - 0.5
        return y

    def calculate_keypoints_loss(
        self, masks, target_gt_idx, keypoints, batch_idx, stride_tensor, target_bboxes, pred_kpts
    ):
        """
        Calculate the keypoints loss for the model.

        This function calculates the keypoints loss and keypoints object loss for a given batch. The keypoints loss is
        based on the difference between the predicted keypoints and ground truth keypoints. The keypoints object loss is
        a binary classification loss that classifies whether a keypoint is present or not.

        Args:
            masks (torch.Tensor): Binary mask tensor indicating object presence, shape (BS, N_anchors).
            target_gt_idx (torch.Tensor): Index tensor mapping anchors to ground truth objects, shape (BS, N_anchors).
            keypoints (torch.Tensor): Ground truth keypoints, shape (N_kpts_in_batch, N_kpts_per_object, kpts_dim).
            batch_idx (torch.Tensor): Batch index tensor for keypoints, shape (N_kpts_in_batch, 1).
            stride_tensor (torch.Tensor): Stride tensor for anchors, shape (N_anchors, 1).
            target_bboxes (torch.Tensor): Ground truth boxes in (x1, y1, x2, y2) format, shape (BS, N_anchors, 4).
            pred_kpts (torch.Tensor): Predicted keypoints, shape (BS, N_anchors, N_kpts_per_object, kpts_dim).

        Returns:
            kpts_loss (torch.Tensor): The keypoints loss.
            kpts_obj_loss (torch.Tensor): The keypoints object loss.
        """
        batch_idx = batch_idx.flatten()
        batch_size = len(masks)

        # Find the maximum number of keypoints in a single image
        max_kpts = torch.unique(batch_idx, return_counts=True)[1].max()

        # Create a tensor to hold batched keypoints
        batched_keypoints = torch.zeros(
            (batch_size, max_kpts, keypoints.shape[1], keypoints.shape[2]), device=keypoints.device
        )

        # TODO: any idea how to vectorize this?
        # Fill batched_keypoints with keypoints based on batch_idx
        for i in range(batch_size):
            keypoints_i = keypoints[batch_idx == i]
            batched_keypoints[i, : keypoints_i.shape[0]] = keypoints_i

        # Expand dimensions of target_gt_idx to match the shape of batched_keypoints
        target_gt_idx_expanded = target_gt_idx.unsqueeze(-1).unsqueeze(-1)

        # Use target_gt_idx_expanded to select keypoints from batched_keypoints
        selected_keypoints = batched_keypoints.gather(
            1, target_gt_idx_expanded.expand(-1, -1, keypoints.shape[1], keypoints.shape[2])
        )

        # Divide coordinates by stride
        selected_keypoints /= stride_tensor.view(1, -1, 1, 1)

        kpts_loss = 0
        kpts_obj_loss = 0

        if masks.any():
            gt_kpt = selected_keypoints[masks]
            area = xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)
            pred_kpt = pred_kpts[masks]
            kpt_mask = gt_kpt[..., 2] != 0 if gt_kpt.shape[-1] == 3 else torch.full_like(gt_kpt[..., 0], True)
            kpts_loss = self.keypoint_loss(pred_kpt, gt_kpt, kpt_mask, area)  # pose loss

            if pred_kpt.shape[-1] == 3:
                kpts_obj_loss = self.bce_pose(pred_kpt[..., 2], kpt_mask.float())  # keypoint obj loss

        return kpts_loss, kpts_obj_loss


class v8ClassificationLoss:
    """Criterion class for computing training losses."""

    def __call__(self, preds, batch):
        """Compute the classification loss between predictions and true labels."""
        preds = preds[1] if isinstance(preds, (list, tuple)) else preds
        loss = F.cross_entropy(preds, batch["cls"], reduction="mean")
        loss_items = loss.detach()
        return loss, loss_items


class v8OBBLoss(v8DetectionLoss):
    """Calculates losses for object detection, classification, and box distribution in rotated YOLO models."""

    def __init__(self, model):
        """Initializes v8OBBLoss with model, assigner, and rotated bbox loss; note model must be de-paralleled."""
        super().__init__(model)
        self.assigner = RotatedTaskAlignedAssigner(topk=10, num_classes=self.nc, alpha=0.5, beta=6.0)
        self.bbox_loss = RotatedBboxLoss(self.reg_max).to(self.device)

    def preprocess(self, targets, batch_size, scale_tensor):
        """Preprocesses the target counts and matches with the input batch size to output a tensor."""
        if targets.shape[0] == 0:
            out = torch.zeros(batch_size, 0, 6, device=self.device)
        else:
            i = targets[:, 0]  # image index
            _, counts = i.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), 6, device=self.device)
            for j in range(batch_size):
                matches = i == j
                if n := matches.sum():
                    bboxes = targets[matches, 2:]
                    bboxes[..., :4].mul_(scale_tensor)
                    out[j, :n] = torch.cat([targets[matches, 1:2], bboxes], dim=-1)
        return out

    def __call__(self, preds, batch):
        """Calculate and return the loss for the YOLO model."""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats, pred_angle = preds if isinstance(preds[0], list) else preds[1]
        batch_size = pred_angle.shape[0]  # batch size, number of masks, mask height, mask width
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        # b, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_angle = pred_angle.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # targets
        try:
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"].view(-1, 5)), 1)
            rw, rh = targets[:, 4] * imgsz[0].item(), targets[:, 5] * imgsz[1].item()
            targets = targets[(rw >= 2) & (rh >= 2)]  # filter rboxes of tiny size to stabilize training
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 5), 2)  # cls, xywhr
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        except RuntimeError as e:
            raise TypeError(
                "ERROR ❌ OBB dataset incorrectly formatted or not a OBB dataset.\n"
                "This error can occur when incorrectly training a 'OBB' model on a 'detect' dataset, "
                "i.e. 'yolo train model=yolo11n-obb.pt data=dota8.yaml'.\nVerify your dataset is a "
                "correctly formatted 'OBB' dataset using 'data=dota8.yaml' "
                "as an example.\nSee https://docs.ultralytics.com/datasets/obb/ for help."
            ) from e

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri, pred_angle)  # xyxy, (b, h*w, 4)

        bboxes_for_assigner = pred_bboxes.clone().detach()
        # Only the first four elements need to be scaled
        bboxes_for_assigner[..., :4] *= stride_tensor
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            bboxes_for_assigner.type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            target_bboxes[..., :4] /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
        else:
            loss[0] += (pred_angle * 0).sum()

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)

    def bbox_decode(self, anchor_points, pred_dist, pred_angle):
        """
        Decode predicted object bounding box coordinates from anchor points and distribution.

        Args:
            anchor_points (torch.Tensor): Anchor points, (h*w, 2).
            pred_dist (torch.Tensor): Predicted rotated distance, (bs, h*w, 4).
            pred_angle (torch.Tensor): Predicted angle, (bs, h*w, 1).

        Returns:
            (torch.Tensor): Predicted rotated bounding boxes with angles, (bs, h*w, 5).
        """
        if self.use_dfl:
            b, a, c = pred_dist.shape  # batch, anchors, channels
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
        return torch.cat((dist2rbox(pred_dist, pred_angle, anchor_points), pred_angle), dim=-1)


class E2EDetectLoss:
    """Criterion class for computing training losses."""

    def __init__(self, model):
        """Initialize E2EDetectLoss with one-to-many and one-to-one detection losses using the provided model."""
        self.one2many = v8DetectionLoss(model, tal_topk=10)
        self.one2one = v8DetectionLoss(model, tal_topk=1)

    def __call__(self, preds, batch):
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size."""
        preds = preds[1] if isinstance(preds, tuple) else preds
        one2many = preds["one2many"]
        loss_one2many = self.one2many(one2many, batch)
        one2one = preds["one2one"]
        loss_one2one = self.one2one(one2one, batch)
        return loss_one2many[0] + loss_one2one[0], loss_one2many[1] + loss_one2one[1]


# ================================================================================================================================
from typing import Optional, Tuple, List
from .utils import weighted_loss


@weighted_loss
def knowledge_distillation_kl_div_loss(pred,
                                       soft_label,
                                       T: int,
                                       detach_target: bool = True):
    r"""Loss function for knowledge distilling using KL divergence.

    Args:
        pred (Tensor): Predicted logits with shape (N, n + 1).
        soft_label (Tensor): Target logits with shape (N, N + 1).
        T (int): Temperature for distillation.
        detach_target (bool): Remove soft_label from automatic differentiation

    Returns:
        Tensor: Loss tensor with shape (N,).
    """
    assert pred.size() == soft_label.size()
    target = F.softmax(soft_label / T, dim=1)
    if detach_target:
        target = target.detach()

    kd_loss = F.kl_div(
        F.log_softmax(pred / T, dim=1), target, reduction='none').mean(1) * (T * T)

    return kd_loss


class KnowledgeDistillationKLDivLoss(nn.Module):
    """Loss function for knowledge distilling using KL divergence.

    Args:
        reduction (str): Options are `'none'`, `'mean'` and `'sum'`.
        loss_weight (float): Loss weight of current loss.
        T (int): Temperature for distillation.
    """

    def __init__(self,
                 reduction: str = 'mean',
                 loss_weight: float = 1.0,
                 T: int = 10) -> None:
        super().__init__()
        assert T >= 1
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.T = T
    

    def forward(self,
                pred: torch.Tensor,
                soft_label: torch.Tensor,
                weight: Optional[torch.Tensor] = None,
                avg_factor: Optional[int] = None,
                reduction_override: Optional[str] = None) -> torch.Tensor:
        """Forward function.

        Args:
            pred (Tensor): Predicted logits with shape (N, n + 1).
            soft_label (Tensor): Target logits with shape (N, N + 1).
            weight (Tensor, optional): The weight of loss for each
                prediction. Defaults to None.
            avg_factor (int, optional): Average factor that is used to average
                the loss. Defaults to None.
            reduction_override (str, optional): The reduction method used to
                override the original reduction method of the loss.
                Defaults to None.

        Returns:
            Tensor: Loss tensor.
        """
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        loss_kd = self.loss_weight * knowledge_distillation_kl_div_loss(
                                        pred,
                                        soft_label,
                                        weight,
                                        reduction=reduction,
                                        avg_factor=avg_factor,
                                        T=self.T
                                    )
        return loss_kd



from typing import Tuple

def generate_gaussian_targets_dynamic(
    gt_labels: torch.Tensor,      # Shape: (B, N)
    gt_bboxes: torch.Tensor,      # Shape: (B, N, 4) in xyxy format
    mask_gt: torch.Tensor,        # Shape: (B, N) boolean mask
    stride_tensor: torch.Tensor,  # Shape: (8400,) or (8400, 1)
    num_classes: int = 85,
    radius: int = 3,
    device: torch.device = torch.device('cuda'),
    gt_target_scores=None,
    gt_target_bboxes=None,
    gt_fg_mask=None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates Gaussian targets (or hard targets if radius=0) and corresponding bounding boxes.
    
    Returns:
        targets: (B, Total_Anchors, Num_Classes) - Classification scores
        target_bboxes: (B, Total_Anchors, 4) - Bounding box coordinates (xyxy) assigned to anchors
    """
    batch_size = gt_labels.shape[0]
    total_anchors = stride_tensor.shape[0]
    
    # Ensure stride_tensor is flattened
    stride_tensor = stride_tensor.reshape(-1)
    
    # -------------------------------------------------------------
    # 1. Infer Layer Configurations from Stride Tensor
    # -------------------------------------------------------------
    unique_strides, counts = torch.unique_consecutive(stride_tensor, return_counts=True)
    
    layer_configs = []
    current_offset = 0
    
    for stride_val, count in zip(unique_strides, counts):
        stride = int(stride_val.item())
        n_anchors = int(count.item())
        
        # Infer width/height (Assuming square grid)
        w = int(n_anchors ** 0.5)
        h = w 
        
        layer_configs.append({
            'stride': stride,
            'w': w,
            'h': h,
            'offset': current_offset
        })
        current_offset += n_anchors

    # -------------------------------------------------------------
    # 2. Prepare Tensors & Kernel
    # -------------------------------------------------------------
    targets = gt_target_scores if gt_target_scores is not None \
                               else torch.zeros((batch_size, total_anchors, num_classes), device=device)
    target_bboxes = gt_target_bboxes if gt_target_bboxes is not None \
                                     else torch.zeros((batch_size, total_anchors, 4), device=device)
    if gt_fg_mask is not None:
        _fg_mask = gt_fg_mask
    
    if radius > 0:
        sigma = radius / 3.0
        range_t = torch.arange(-radius, radius + 1, device=device)
        xx, yy = torch.meshgrid(range_t, range_t, indexing='xy')
        kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    else:
        # Case radius=0: Single point hard target
        kernel = torch.ones((1, 1), device=device)

    # -------------------------------------------------------------
    # 3. Splatter Gaussian & Boxes
    # -------------------------------------------------------------
    for b in range(batch_size):
        valid_mask = mask_gt[b].squeeze().bool()

        if valid_mask.sum() == 0:
            continue
            
        b_boxes  = gt_bboxes[b][valid_mask]
        b_labels = gt_labels[b][valid_mask].long()
        
        # Calculate Box Centers
        try:
            if len(b_boxes) > 0:
                cx_real = (b_boxes[:, 0] + b_boxes[:, 2]) / 2
                cy_real = (b_boxes[:, 1] + b_boxes[:, 3]) / 2
            else:
                continue
        except:
            continue

        for config in layer_configs:
            s = config['stride']
            w, h = config['w'], config['h']
            offset = config['offset']
            
            # Project centers
            gx = (cx_real / s).long()
            gy = (cy_real / s).long()
            
            # Filter valid objects
            valid_objs = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
            if not valid_objs.any():
                continue
                
            # Loop over valid objects
            for i in torch.where(valid_objs)[0]:
                obj_gx = gx[i]
                obj_gy = gy[i]
                class_id = b_labels[i]

                # --- Bounding & Clipping Logic ---
                l = max(0, obj_gx - radius)
                r = min(w, obj_gx + radius + 1)
                t = max(0, obj_gy - radius)
                bottom = min(h, obj_gy + radius + 1)

                # Kernel Coordinates
                k_l = l - (obj_gx - radius)
                k_r = (2 * radius + 1) - ((obj_gx + radius + 1) - r)
                k_t = t - (obj_gy - radius)
                k_b = (2 * radius + 1) - ((obj_gy + radius + 1) - bottom)

                # Slicing
                cur_kernel = kernel[k_t:k_b, k_l:k_r]
                
                # Index Calculation
                y_grid, x_grid = torch.meshgrid(
                    torch.arange(t, bottom, device=device),
                    torch.arange(l, r, device=device),
                    indexing='ij'
                )
                
                flat_indices = offset + (y_grid * w) + x_grid
                flat_indices = flat_indices.flatten()
                
                # --- UPDATE TARGETS ---
                
                # 1. Update Classification (Gaussian Heatmap)
                cur_vals = cur_kernel.flatten()
                current_map_vals = targets[b, flat_indices, class_id]
                new_vals = torch.max(current_map_vals, cur_vals)
                targets[b, flat_indices, class_id] = new_vals
                
                # 2. Update Bounding Boxes (Hard Assignment)
                # Assign the GT box coordinates to every anchor in the Gaussian patch.
                # Note: If multiple objects overlap, the last one processed 'wins' the box assignment.
                target_bboxes[b, flat_indices, :] = b_boxes[i]
                if _fg_mask is not None:
                    _fg_mask[b, flat_indices] = 1.0

    return targets, target_bboxes, _fg_mask


def generate_4point_targets_dynamic(
    gt_labels: torch.Tensor,      # Shape: (B, N)
    gt_bboxes: torch.Tensor,      # Shape: (B, N, 4) in xyxy format
    mask_gt: torch.Tensor,        # Shape: (B, N) boolean mask
    stride_tensor: torch.Tensor,  # Shape: (8400,) or (8400, 1)
    num_classes: int = 85,
    device: torch.device = torch.device('cuda'),
    gt_target_scores=None,
    gt_target_bboxes=None,
    gt_fg_mask=None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    
    batch_size = gt_labels.shape[0]
    stride_tensor = stride_tensor.reshape(-1)
    total_anchors = stride_tensor.shape[0]
    
    # -------------------------------------------------------------
    # 1. Infer Layer Configurations from Stride Tensor
    # -------------------------------------------------------------
    unique_strides, counts = torch.unique_consecutive(stride_tensor, return_counts=True)
    
    layer_configs = []
    current_offset = 0
    
    for stride_val, count in zip(unique_strides, counts):
        stride = int(stride_val.item())
        n_anchors = int(count.item())
        
        w = int(n_anchors ** 0.5)
        h = w 
        
        layer_configs.append({
            'stride': stride,
            'w': w,
            'h': h,
            'offset': current_offset
        })
        current_offset += n_anchors

    # -------------------------------------------------------------
    # 2. Prepare Tensors
    # -------------------------------------------------------------
    targets = gt_target_scores if gt_target_scores is not None \
                               else torch.zeros((batch_size, total_anchors, num_classes), device=device)
    target_bboxes = gt_target_bboxes if gt_target_bboxes is not None \
                                     else torch.zeros((batch_size, total_anchors, 4), device=device)
    
    _fg_mask = gt_fg_mask if gt_fg_mask is not None \
                          else torch.zeros((batch_size, total_anchors), device=device)

    # -------------------------------------------------------------
    # 3. 4-Point Bilinear Assignment 
    # -------------------------------------------------------------
    for b in range(batch_size):
        # Handle cases where mask_gt might have an extra dimension
        valid_mask = mask_gt[b].squeeze(-1).bool() if mask_gt.dim() > 2 else mask_gt[b].bool()

        if valid_mask.sum() == 0:
            continue
            
        b_boxes  = gt_bboxes[b][valid_mask]
        b_labels = gt_labels[b][valid_mask].long()
        
        # Calculate Box Centers
        try:
            cx_real = (b_boxes[:, 0] + b_boxes[:, 2]) / 2
            cy_real = (b_boxes[:, 1] + b_boxes[:, 3]) / 2
        except:
            continue

        for config in layer_configs:
            s = config['stride']
            w, h = config['w'], config['h']
            offset = config['offset']
            
            # Continuous coordinates on the feature map
            fx = cx_real / s
            fy = cy_real / s
            
            # Integer coordinates for the 4-point square (top-left, top-right, bottom-left, bottom-right)
            x1 = fx.long()
            y1 = fy.long()
            x2 = x1 + 1
            y2 = y1 + 1
            
            # Fractional offsets for bilinear weight distribution
            dx = fx - x1.float()
            dy = fy - y1.float()
            
            # Confidence weights for the 4 points
            w_tl = (1.0 - dx) * (1.0 - dy)
            w_tr = dx * (1.0 - dy)
            w_bl = (1.0 - dx) * dy
            w_br = dx * dy
            
            # Stack corners for iteration: Shape (N, 4)
            xs = torch.stack([x1, x2, x1, x2], dim=1)
            ys = torch.stack([y1, y1, y2, y2], dim=1)
            weights = torch.stack([w_tl, w_tr, w_bl, w_br], dim=1)
            
            # Update targets
            for i in range(len(fx)):
                class_id = b_labels[i]
                bbox = b_boxes[i]
                
                for pt in range(4):
                    px = xs[i, pt]
                    py = ys[i, pt]
                    weight = weights[i, pt]
                    
                    # Boundary check
                    if 0 <= px < w and 0 <= py < h :
                        flat_idx = offset + (py * w) + px
                        
                        # 1. Update Classification (Max pooling for overlapping assignments)
                        targets[b, flat_idx, class_id] = torch.max(targets[b, flat_idx, class_id], weight)
                        
                        # 2. Update Bounding Boxes (Hard Assignment for the assigned nodes)
                        target_bboxes[b, flat_idx, :] = bbox
                        _fg_mask[b, flat_idx] = 1.0

    return targets, target_bboxes, _fg_mask


class SemiSupervisedLoss(nn.Module):
    """
    Semi-supervised learning loss components.
    
    Implements various pseudo-labeling and consistency regularization strategies
    for unlabeled data in semi-supervised object detection.
    """
    
    def __init__(
        self,
        device: torch.device,
        confidence_threshold: float = 0.7,
        consistency_weight: float = 1.0,
        pseudo_label_weight: float = 1.0,
        use_ema: bool = True,
        hyp=None
    ):
        """
        Initialize semi-supervised loss.
        
        Args:
            device: Device for tensor operations
            confidence_threshold: Minimum confidence for pseudo-labels
            consistency_weight: Weight for consistency loss
            pseudo_label_weight: Weight for pseudo-label loss
            use_ema: Whether to use EMA teacher for pseudo-labeling
        """
        super().__init__()
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.consistency_weight = consistency_weight
        self.pseudo_label_weight = pseudo_label_weight
        self.use_ema = use_ema
        
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.mse = nn.MSELoss(reduction="none")

        self.hyp = hyp
    
    def generate_pseudo_sahi_labels(
        self,
        teacher_scores: torch.Tensor,
        teacher_bboxes: torch.Tensor,
        confidence_threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate pseudo-labels from teacher predictions.
        
        Args:
            teacher_scores: Teacher model class predictions (B, N, C)
            teacher_bboxes: Teacher model bbox predictions (B, N, 4)
            confidence_threshold: Override default confidence threshold
            
        Returns:
            Tuple of (pseudo_labels, pseudo_bboxes, confidence_mask)
        """
        # threshold = confidence_threshold or self.confidence_threshold
        
        # Get confident predictions
        batch_size = teacher_scores.size(0)
       
        teacher_probs = teacher_scores
        max_probs, pseudo_labels = teacher_probs.max(dim=-1) # max in classes dimension 
        threshold = max_probs.mean(dim=-1) + 1.019 * max_probs.std(dim=-1) # mean in anchors dimension
        threshold = torch.clamp(threshold, max=0.6) # set the max threshold as 0.6
        low_threshold = max_probs.mean(dim=-1) - 1.219 * max_probs.std(dim=-1)
        
        confidence_mask = max_probs > threshold[:, None].expand(batch_size, max_probs.size(-1))
        background_mask = max_probs < low_threshold[:, None].expand(batch_size, max_probs.size(-1))
        
        return pseudo_labels, teacher_bboxes, teacher_probs, confidence_mask, background_mask, max_probs
    

    def generate_pseudo_labels(
        self,
        teacher_scores: torch.Tensor,
        teacher_bboxes: torch.Tensor,
        confidence_threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate pseudo-labels from teacher predictions.
        
        Args:
            teacher_scores: Teacher model class predictions (B, N, C)
            teacher_bboxes: Teacher model bbox predictions (B, N, 4)
            confidence_threshold: Override default confidence threshold
            
        Returns:
            Tuple of (pseudo_labels, pseudo_bboxes, confidence_mask)
        """
        # threshold = confidence_threshold or self.confidence_threshold
        
        # Get confident predictions
        batch_size = teacher_scores.size(0)
       
        teacher_probs = teacher_scores
        
        max_probs, pseudo_labels = teacher_probs.max(dim=-1) # max in classes dimension 
        threshold = max_probs.mean(dim=-1) + 1.019 * max_probs.std(dim=-1) # mean in anchors dimension
        threshold = torch.clamp(threshold, max=0.6) # set the max threshold as 0.6
        low_threshold = max_probs.mean(dim=-1) - 1.219 * max_probs.std(dim=-1)
        
        confidence_mask = max_probs > threshold[:, None].expand(batch_size, max_probs.size(-1))
        background_mask = max_probs < low_threshold[:, None].expand(batch_size, max_probs.size(-1))
        
        return pseudo_labels, teacher_bboxes, teacher_probs, confidence_mask, background_mask, max_probs
    
    def consistency_loss(
        self,
        student_scores: torch.Tensor,
        teacher_scores: torch.Tensor,
        student_bboxes: torch.Tensor,
        teacher_bboxes: torch.Tensor,
        confidence_mask: Optional[torch.Tensor] = None,
        background_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute consistency loss between student and teacher predictions.
        
        Args:
            student_scores: Student class predictions (B, N, C)
            teacher_scores: Teacher class predictions (B, N, C)
            student_bboxes: Student bbox predictions (B, N, 4)
            teacher_bboxes: Teacher bbox predictions (B, N, 4)
            confidence_mask: Mask for confident predictions (B, N)
            background_mask: Mask for background predictions (B, N)
            
        Returns:
            Consistency loss tensor
        """
        if not confidence_mask.any():
            return torch.tensor(0.0, device=self.device)
        
        # Classification consistency
        if background_mask is not None:
            objects_mask = confidence_mask | background_mask
        else:
            objects_mask = confidence_mask

        cls_loss = torch.mean(
            (student_scores[objects_mask] - teacher_scores[objects_mask].detach()).pow(2).float()
        ) * self.hyp.cls

        # Bbox regression consistency
        # bbox_loss = F.smooth_l1_loss(
        #     student_bboxes[confidence_mask],
        #     teacher_bboxes[confidence_mask].detach(),
        #     reduction='mean'
        # ) * self.hyp.box

        # consistency_loss = self.consistency_weight * (cls_loss + bbox_loss)
        # consistency_loss = torch.nan_to_num(consistency_loss, nan=0.0)
        _consistency_loss = self.consistency_weight * cls_loss
        return _consistency_loss
    
    def pseudo_label_loss(
        self,
        student_scores: torch.Tensor,
        student_bboxes: torch.Tensor,
        pseudo_labels: torch.Tensor,
        pseudo_bboxes: torch.Tensor,
        pseudo_probs: torch.Tensor,
        confidence_mask: torch.Tensor,
        stride_tensor: torch.Tensor,
        background_mask: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute pseudo-label supervision loss.
        
        Args:
            student_scores: Student class predictions (B, N, C)
            student_bboxes: Student bbox predictions (B, N, 4)
            pseudo_labels: Generated pseudo-labels (B, N)
            pseudo_bboxes: Teacher bbox predictions (B, N, 4)
            pseudo_probs: Teacher classes probabilities (B, N, C)
            confidence_mask: Mask for confident predictions (B, N)
            background_mask: Mask for confident predictions (B, N)
            
        Returns:
            Tuple of (classification_loss, bbox_loss)
        """
        if background_mask is not None:
            objects_mask = confidence_mask | background_mask
        else:
            objects_mask = confidence_mask
        
        if not objects_mask.any():
            return torch.tensor(0.0, device=self.device), torch.tensor(0.0, device=self.device)
        pseudo_bboxes /= stride_tensor
        pseudo_probs = pseudo_probs[objects_mask]
        target_scores_sum = max(pseudo_probs.sum(), 1)

        # num_classes = student_scores.shape[-1]
        # pseudo_labels_onehot = F.one_hot(
        #     pseudo_labels[objects_mask].long(), num_classes
        # ).float()
        cls_loss = self.bce(
            student_scores[objects_mask],
            pseudo_probs
        ).sum() * self.hyp.cls / target_scores_sum
       
        iou = bbox_iou(student_bboxes[objects_mask], pseudo_bboxes[objects_mask].detach(), xywh=False, CIoU=True)
        bbox_loss = ((1.0 - iou)).sum() * self.hyp.box / target_scores_sum 
        return self.pseudo_label_weight * cls_loss, self.pseudo_label_weight * bbox_loss

    def pseudo_label_sahi_loss(
        self,
        student_scores: torch.Tensor,
        student_bboxes: torch.Tensor,
        pseudo_labels: torch.Tensor,
        pseudo_bboxes: torch.Tensor,
        pseudo_probs: torch.Tensor,
        confidence_mask: torch.Tensor,
        background_mask: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        # 1. Mask cho Classification (Gồm cả chắc chắn CÓ và chắc chắn KHÔNG)
        if background_mask is not None:
            objects_mask = confidence_mask | background_mask
        else:
            objects_mask = confidence_mask

        if not objects_mask.any():
            return torch.tensor(0.0, device=self.device), torch.tensor(0.0, device=self.device)
        
        # --- TÍNH CLS LOSS TRÊN OBJECTS_MASK (FG + BG) ---
        pseudo_probs_masked = pseudo_probs[objects_mask]
        
        target_scores_sum = max(pseudo_probs_masked.sum(), 1) # Sum này vẫn ổn vì vùng BG prob rất nhỏ

        cls_loss = self.bce(
            student_scores[objects_mask],
            pseudo_probs_masked
        ).sum() * self.hyp.cls / target_scores_sum

        # --- TÍNH BBOX LOSS TRÊN CONFIDENCE_MASK (CHỈ FG) ---
        # Kiểm tra xem có anchor FG nào không trước khi tính IoU
        
        if confidence_mask.any():
            iou = bbox_iou(
                student_bboxes[confidence_mask], 
                pseudo_bboxes[confidence_mask].detach(), 
                xywh=False, 
                CIoU=True
            )
            # Tổng chia cho target_scores_sum để scale tương đương với cls_loss
            bbox_loss = ((1.0 - iou)).sum() * self.hyp.box / target_scores_sum 
        else:
            bbox_loss = torch.tensor(0.0, device=self.device)
        # print(f"Consistency Loss - CLS: {cls_loss.item():.4f}, BBox: {bbox_loss.item():.4f}")
        # exit()
        return self.pseudo_label_weight * cls_loss, self.pseudo_label_weight * bbox_loss


class PrototypeContrastiveLoss(nn.Module):
    """
    Prototype Contrastive Loss for per-bounding-box embeddings.

    For each embedding z_i with label y_i the loss is:
        L = -log[ exp(z_i · proto_{y_i} / τ) / Σ_c exp(z_i · proto_c / τ) ]

    Per-class prototypes are kept as a non-gradient buffer and updated
    after each forward pass with an EMA:
        proto_c ← momentum * proto_c + (1 - momentum) * mean_batch(z | label==c)

    Args:
        nc        (int):   Number of classes.
        proj_dim  (int):   Embedding dimension (default 128).
        tau       (float): Temperature (default 0.07).
        momentum  (float): EMA coefficient for prototype update (default 0.99).
        device:            Torch device.
    """

    def __init__(self, nc: int, proj_dim: int = 128, tau: float = 0.07,
                 momentum: float = 0.99, device=None):
        super().__init__()
        self.nc = nc
        self.tau = tau
        self.momentum = momentum
        # Non-trainable prototypes: shape [nc, proj_dim], L2-normalised
        proto_init = F.normalize(torch.randn(nc, proj_dim), dim=1)
        self.register_buffer("prototypes", proto_init.to(device) if device else proto_init)

    # ------------------------------------------------------------------
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor,
                tau: float = None):
        """
        Args:
            embeddings: [N, proj_dim] — L2-normalised per-bbox embeddings
            labels:     [N]           — integer class indices in [0, nc)
            tau:        optional temperature override (used for annealing schedule)
        Returns:
            scalar loss, updated prototypes are stored in self.prototypes
        """
        if embeddings.shape[0] == 0:
            return embeddings.sum() * 0.0          # safe no-op

        effective_tau = tau if tau is not None else self.tau
        embeddings = embeddings.float()
        # ---------- EMA prototype update (no gradient) ----------
        with torch.no_grad():
            for c in labels.unique():
                mask = labels == c
                mean_emb = F.normalize(embeddings[mask].mean(0).detach(), dim=0)
                self.prototypes[c] = F.normalize(
                    self.momentum * self.prototypes[c] + (1 - self.momentum) * mean_emb,
                    dim=0,
                )
        # ---------- contrastive loss ----------
        # sim: [N, nc]
        protos = F.normalize(self.prototypes.detach(), dim=1)   # [nc, proj_dim]
        sim = embeddings @ protos.T / effective_tau              # [N, nc]
        return F.cross_entropy(sim, labels.long())


# ---------------------------------------------------------------------------

class v8ERDDetectionLoss:
    """Enhanced object detection loss with knowledge distillation and semi-supervised learning support."""

    def __init__(
        self,
        model,
        add_on_indexes: Optional[List[int]] = None,
        ignore_distill_indexes: Optional[List[int]] = None,
        tal_topk: int = 10,
        nc_origin: int = 80,
        t_stride: Optional[torch.Tensor] = None,
        # Semi-supervised parameters
        do_ssl: bool = False,
        ssl_classes: Optional[List[int]] = None,
        ssl_confidence_threshold: float = 0.7,
        ssl_consistency_weight: float = 1.0,
        ssl_pseudo_label_weight: float = 1.0,
        warm_up_ssl_epoch: int = 15,
        # Contrastive parameters
        do_contrastive: bool = False,
        contrastive_tau: float = 0.07,
        contrastive_proj_dim: int = 128,
    ):
        """
        Initialize the ERD detection loss.

        Args:
            model: The detection model (must be de-paralleled)
            add_on_indexes: Indices of add-on classes for ERD
            ignore_distill_indexes: Indices of classes to ignore during distillation
            tal_topk: Top-k parameter for task-aligned assigner
            nc_origin: Original number of classes (for teacher model)
            t_stride: Teacher model strides
            do_ssl: Enable semi-supervised learning
            ssl_confidence_threshold: Confidence threshold for pseudo-labels
            ssl_consistency_weight: Weight for consistency loss
            ssl_pseudo_label_weight: Weight for pseudo-label loss
        """
        device = next(model.parameters()).device
        h = model.args
        m = model.model[-1]  # Detect() module

        # Core attributes
        self.device = device
        self.hyp = h
        self.stride = m.stride
        self.nc = m.nc
        self.no = m.nc + m.reg_max * 4
        self.reg_max = m.reg_max
        self.use_dfl = m.reg_max > 1

        # Teacher model attributes
        self.nc_origin = nc_origin
        
        self.t_no = nc_origin + m.reg_max * 4
        self.t_stride = t_stride
        # ERD and distillation indices
        self.add_on_indexes = add_on_indexes or []
        self.ignore_distill_indexes = ignore_distill_indexes or []
        # fixing......
        self.t_ssl = 86 + m.reg_max * 4  # Total teacher output channels for SSL
        self.distill_indexes = self._compute_distill_indexes()

        # Loss components
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.assigner = TaskAlignedAssigner(
            topk=tal_topk, num_classes=self.nc, alpha=0.5, beta=6.0
        )
        self.bbox_loss = BboxLoss(m.reg_max).to(device)
        self.proj = torch.arange(m.reg_max, dtype=torch.float, device=device)

        # Knowledge distillation losses
        self.kdl = KnowledgeDistillationKLDivLoss(
            loss_weight=self.hyp.kl_box, T=10
        ).to(device)
        
        # Semi-supervised learning
        self.do_ssl = do_ssl # use_semi_supervised
        if self.do_ssl:
            self.ssl_loss = SemiSupervisedLoss(
                device=device,
                confidence_threshold=ssl_confidence_threshold,
                consistency_weight=ssl_consistency_weight,
                pseudo_label_weight=ssl_pseudo_label_weight,
                hyp=self.hyp
            )
            self.ssl_classes = ssl_classes if ssl_classes is not None else self.add_on_indexes

            self.warm_up_ssl_epoch = warm_up_ssl_epoch

        # Contrastive learning
        self.do_contrastive = do_contrastive
        if self.do_contrastive:
            self.contrastive_loss_fn = PrototypeContrastiveLoss(
                nc=self.nc,
                proj_dim=contrastive_proj_dim,
                tau=contrastive_tau,          # final / minimum τ
                momentum=0.99,
                device=device,
            )
            # Reference to the model's contrastive projection heads
            # (set by DetectionModelErd, gives access without storing the whole model)
            self._contrastive_heads = getattr(model, "contrastive_heads", None)
            self.contrastive_topk = max(int(getattr(self.hyp, "contrastive_topk", 32)), 0)
            self.contrastive_roi_size = max(int(getattr(self.hyp, "contrastive_roi_size", 3)), 1)
            self.contrastive_sampling_ratio = max(int(getattr(self.hyp, "contrastive_sampling_ratio", 1)), 0)
            # Warm-up: skip contrastive loss for the first N epochs while prototypes
            # converge from random initialisation.  Then ramp weight linearly.
            self.contrastive_warmup = int(getattr(self.hyp, "contrastive_warmup", 5))
            self.contrastive_ramp   = int(getattr(self.hyp, "contrastive_ramp",   10))
            # Temperature annealing: start from tau_init (warm), decay to tau (sharp)
            self.contrastive_tau_init = float(getattr(self.hyp, "contrastive_tau_init", 0.5))

    def _compute_distill_indexes(self) -> torch.Tensor:
        """Compute indices for distillation (excluding ignored classes)."""
        return torch.tensor(
            [i for i in range(self.nc_origin) if i not in self.ignore_distill_indexes],
            dtype=torch.long,
        )

    def _contrastive_schedule(self, epoch: int):
        """
        Return (effective_weight, effective_tau) for the current epoch.

        Weight schedule — three phases:
            epoch < warmup             → weight = 0  (skip, prototypes too noisy)
            warmup ≤ epoch < warmup+ramp → linear ramp 0 → hyp.contrastive
            epoch ≥ warmup+ramp        → weight = hyp.contrastive (full)

        Temperature schedule — cosine decay from tau_init → tau:
            τ(t) = tau + 0.5*(tau_init - tau)*(1 + cos(π * t / ramp))
            where t = clamp(epoch - warmup, 0, ramp)
            This gives a smooth warm τ at epoch==warmup, decaying to final τ.

        Args:
            epoch: current training epoch (0-indexed)
        Returns:
            (weight, tau) both as plain Python floats
        """
        import math
        base_w   = float(getattr(self.hyp, "contrastive", 0.1))
        tau_min  = self.contrastive_loss_fn.tau        # final sharp τ (e.g. 0.07)
        tau_init = self.contrastive_tau_init           # warm τ at start (e.g. 0.5)
        warmup   = self.contrastive_warmup
        ramp     = max(self.contrastive_ramp, 1)

        # --- weight ---
        if epoch < warmup:
            weight = 0.0
        elif epoch < warmup + ramp:
            weight = base_w * (epoch - warmup) / ramp
        else:
            weight = base_w

        # --- temperature ---
        t = max(0, min(epoch - warmup, ramp))
        tau = tau_min + 0.5 * (tau_init - tau_min) * (1.0 + math.cos(math.pi * t / ramp))

        return weight, tau

    def preprocess(
        self, targets: torch.Tensor, batch_size: int, scale_tensor: torch.Tensor
    ) -> torch.Tensor:
        """
        Preprocess targets to match batch size.

        Args:
            targets: Target tensor with image indices, class labels, and bboxes
            batch_size: Number of images in batch
            scale_tensor: Scaling factors for bbox coordinates

        Returns:
            Preprocessed targets tensor of shape (batch_size, max_targets, 5)
        """
        if targets.shape[0] == 0:
            return torch.zeros(batch_size, 0, 5, device=self.device)

        i = targets[:, 0]  # image index
        _, counts = i.unique(return_counts=True)
        counts = counts.to(dtype=torch.int32)
        out = torch.zeros(batch_size, counts.max(), 5, device=self.device)

        for j in range(batch_size):
            matches = i == j
            n = matches.sum()
            if n:
                out[j, :n] = targets[matches, 1:]

        out[..., 1:5] = xywh2xyxy(out[..., 1:5].mul_(scale_tensor))
        return out

    def merge_and_nms_slices(
        self, 
        t_pred_scores: torch.Tensor,   # [N, A, num_classes]
        t_pred_bboxes: torch.Tensor,   # [N, A, 4] (x1, y1, x2, y2)
        offsets: list,                 # [(x, y), ...] length N
        iou_threshold: float = 0.25,
        conf_threshold: float = 0.25
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Gộp các mảnh cắt, tịnh tiến tọa độ và chạy NMS toàn cục.
        """
        N, A, num_classes = t_pred_scores.shape
        device = t_pred_bboxes.device
        
        # 1. Chuyển offsets thành tensor [N, 1, 2] để broadcast
        # offsets: (x, y) -> bboxes cần cộng (x, y, x, y)
        offsets_tensor = torch.tensor(offsets, device=device, dtype=torch.float32).unsqueeze(1) # [N, 1, 2]

        # 2. Tịnh tiến Bboxes
        # Cộng x vào index 0,2 và y vào index 1,3
        shifted_bboxes = t_pred_bboxes.clone()
        shifted_bboxes[..., [0, 2]] += offsets_tensor[..., 0:1] # cộng dx
        shifted_bboxes[..., [1, 3]] += offsets_tensor[..., 1:2] # cộng dy

        # 3. Tịnh tiến Anchors
    

        # 4. Trải phẳng (Flatten) để chuẩn bị cho NMS
        flat_bboxes = shifted_bboxes.view(-1, 4)      # [N*A, 4]
        flat_scores = t_pred_scores.view(-1, num_classes) # [N*A, num_classes]
    

        # 5. Chạy NMS (Non-Maximum Suppression)
        # Lấy score cao nhất trong các class cho mỗi anchor
        max_scores, labels = torch.max(flat_scores, dim=1)
        # Lọc bớt các box có score quá thấp trước khi chạy NMS để tăng tốc
        valid_mask = max_scores > conf_threshold
        
        curr_bboxes = flat_bboxes[valid_mask]
        curr_scores = max_scores[valid_mask]
        
        # Thực hiện NMS
        # Lưu ý: Nếu muốn NMS theo từng class (class-aware), hãy dùng torchvision.ops.batched_nms
        keep = nms(curr_bboxes, curr_scores, iou_threshold)

        # 6. Trích xuất kết quả sau NMS
        # Lấy index thực tế từ flat tensor
        final_indices = torch.where(valid_mask)[0][keep]
        

        # Trả về kết quả dưới dạng Batch=1 để tương thích với code inference của bạn
        return (
            flat_scores[final_indices].float(), 
            flat_bboxes[final_indices].float(), 
            labels[final_indices]
        )

    def bbox_decode(
        self, anchor_points: torch.Tensor, pred_dist: torch.Tensor
    ) -> torch.Tensor:
        """
        Decode predicted bounding boxes from anchor points and distribution.

        Args:
            anchor_points: Anchor points (h*w, 2)
            pred_dist: Predicted distribution (bs, h*w, reg_max*4)

        Returns:
            Decoded bounding boxes in xyxy format
        """
        if self.use_dfl:
            b, a, c = pred_dist.shape
            pred_dist = (
                pred_dist.view(b, a, 4, c // 4)
                .softmax(3)
                .matmul(self.proj.type(pred_dist.dtype))
            )
        return dist2bbox(pred_dist, anchor_points, xywh=False)


    def _prepare_predictions(
        self, feats: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Prepare and format predictions from feature maps.

        Args:
            feats: List of feature maps from model

        Returns:
            Tuple of (pred_scores, pred_distri, pred_bboxes, anchor_points, stride_tensor, imgsz)
        """
        # Split predictions into distribution and scores

    
        pred_distri, pred_scores = torch.cat(
            [xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2
        ).split((self.reg_max * 4, self.nc), 1)

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        # Create anchor points
        dtype = pred_scores.dtype
        imgsz = (
            torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype)
            * self.stride[0]
        )
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)
        # Decode bboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        return pred_scores, pred_distri, pred_bboxes, anchor_points, stride_tensor, imgsz

    def _prepare_ssl_predictions(
        self, feats: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Prepare and format predictions from feature maps.

        Args:
            feats: List of feature maps from model

        Returns:
            Tuple of (pred_scores, pred_distri, pred_bboxes, anchor_points, stride_tensor, imgsz)
        """
        # Split predictions into distribution and scores

    
        pred_distri, pred_scores = torch.cat(
            [xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2
        ).split((self.reg_max * 4, 86), 1)

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        # Create anchor points
        dtype = pred_scores.dtype
        imgsz = (
            torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype)
            * self.stride[0]
        )
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)
        # Decode bboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        return pred_scores, pred_distri, pred_bboxes, anchor_points, stride_tensor, imgsz
    
    def _prepare_targets(
        self, batch: dict, batch_size: int, imgsz: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Prepare and preprocess ground truth targets.

        Args:
            batch: Batch dictionary containing targets
            batch_size: Number of images in batch
            imgsz: Image size tensor

        Returns:
            Tuple of (gt_labels, gt_bboxes, mask_gt)
        """
        targets = torch.cat(
            (
                batch["batch_idx"].view(-1, 1),
                batch["cls"].view(-1, 1),
                batch["bboxes"],
            ),
            1,
        )
        targets = self.preprocess(
            targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]]
        )
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0)

        return gt_labels, gt_bboxes, mask_gt

    def _compute_detection_loss(
        self,
        pred_scores: torch.Tensor,
        pred_distri: torch.Tensor,
        pred_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        stride_tensor: torch.Tensor,
        fg_mask: torch.Tensor,
        ssl_mask: torch.Tensor = None,
        epoch: int = -1
    ) -> torch.Tensor:
        """
        Compute detection loss (classification + bbox + DFL).

        Args:
            pred_scores: Predicted class scores
            pred_distri: Predicted distributions
            pred_bboxes: Predicted bounding boxes
            target_scores: Target scores from assigner
            target_bboxes: Target bounding boxes
            anchor_points: Anchor points
            stride_tensor: Stride tensor
            fg_mask: Foreground mask

        Returns:
            Loss tensor with components [box, cls, dfl]
        """
        loss = torch.zeros(3, device=self.device)

        _epoch_target_indexes = self.ssl_classes if ((epoch > -1) and (epoch + 1 <= self.warm_up_ssl_epoch)) else self.add_on_indexes  
        erd_pred_scores   = pred_scores[:, :, _epoch_target_indexes]
        erd_target_scores = target_scores[:, :, _epoch_target_indexes]
        target_scores_sum = max(erd_target_scores.sum(), 1)

        # Classification loss
        # During warm-up, bypass the SSL mask. Since classes are trained via independent 
        # Binary Cross Entropy, masking would ignore non-target classes. We must 
        # retain these negative samples to ensure the model learns to suppress them 
        # (classify as background) rather than just learning the positive class.
        if ssl_mask is not None:
            bce = self.bce(
                erd_pred_scores[ssl_mask[:, :, _epoch_target_indexes]], 
                erd_target_scores[ssl_mask[:, :, _epoch_target_indexes]].to(pred_scores.dtype)
            )
            # bce = bce * ssl_mask[:, :, _epoch_target_indexes].to(bce.dtype)
        else:
            bce = self.bce(erd_pred_scores, erd_target_scores.to(pred_scores.dtype))

        loss[1] = (
            bce.sum() / target_scores_sum
        )

        # Bounding box loss
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes,
                erd_target_scores,
                target_scores_sum,
                fg_mask,
            )

        # Apply loss gains
        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl

        return loss

    def _extract_teacher_predictions(
        self, t_preds: tuple, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract and process teacher model predictions.

        Args:
            t_preds: Teacher model predictions
            batch_size: Batch size

        Returns:
            Tuple of (t_pred_scores, t_pred_distri, t_pred_bboxes, t_anchor_points)
        """
        t_feats = t_preds[1] if isinstance(t_preds, tuple) else t_preds
         # Debug: Check shape of teacher features
        # Split teacher predictions
        t_pred_distri, t_pred_scores = torch.cat(
            [xi.view(t_feats[0].shape[0], self.t_no, -1) for xi in t_feats], 2
        ).split((self.reg_max * 4, self.nc_origin), 1)

        # Select distillation classes
        t_pred_scores = t_pred_scores.permute(0, 2, 1).contiguous()[
            :, :, self.distill_indexes
        ]
        t_pred_distri = t_pred_distri.permute(0, 2, 1).contiguous()

        # Decode teacher bboxes
        t_anchor_points, t_stride_tensor = make_anchors(t_feats, self.t_stride, 0.5)
        t_pred_bboxes = self.bbox_decode(t_anchor_points, t_pred_distri)
        t_pred_bboxes = t_pred_bboxes * t_stride_tensor

        return t_pred_scores, t_pred_distri, t_pred_bboxes, t_anchor_points


    def _extract_ssl_teacher_predictions(
        self, t_preds: tuple, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract and process teacher model predictions.

        Args:
            t_preds: Teacher model predictions
            batch_size: Batch size

        Returns:
            Tuple of (t_pred_scores, t_pred_distri, t_pred_bboxes, t_anchor_points)
        """
        t_feats = t_preds[1] if isinstance(t_preds, tuple) else t_preds
         # Debug: Check shape of teacher features
        # Split teacher predictions
        # fixing .... (86)
        t_pred_distri, t_pred_scores = torch.cat(
            [xi.view(t_feats[0].shape[0], self.t_ssl, -1) for xi in t_feats], 2
        ).split((self.reg_max * 4, 86), 1)

        # Select distillation classes
        t_pred_scores = t_pred_scores.permute(0, 2, 1).contiguous()
        # [
        #     :, :, self.distill_indexes
        # ]
        t_pred_distri = t_pred_distri.permute(0, 2, 1).contiguous()

        # Decode teacher bboxes
        t_anchor_points, t_stride_tensor = make_anchors(t_feats, self.t_stride, 0.5)
        t_pred_bboxes = self.bbox_decode(t_anchor_points, t_pred_distri)
        t_pred_bboxes = t_pred_bboxes * t_stride_tensor

        return t_pred_scores, t_pred_distri, t_pred_bboxes, t_anchor_points


    def _select_valid_teacher_boxes(
        self, t_pred_scores: torch.Tensor, t_pred_bboxes: torch.Tensor, batch_size: int
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Select valid teacher boxes based on confidence threshold.

        Args:
            t_pred_scores: Teacher prediction scores
            t_pred_bboxes: Teacher bounding boxes
            batch_size: Batch size

        Returns:
            Tuple of (topk_t_bbox_inds, topk_t_bbox_preds_nms_idx)
        """
        t_pred_scores = t_pred_scores[:, :, self.ssl_classes]
        t_cls_conf = t_pred_scores.sigmoid()
        max_cls_conf, _ = t_cls_conf.max(dim=-1)
        # print()
        # Dynamic threshold
       
        cls_thr = max_cls_conf.mean(dim=-1) + 2.09 * max_cls_conf.std(dim=-1)
        t_bbox_valid_mask = max_cls_conf > cls_thr[:, None]
        t_bbox_valid_mask = max_cls_conf > cls_thr[:, None].expand(
            batch_size, max_cls_conf.size(-1)
        )
        
        # Get top-k valid boxes
        topk_t_bbox_inds = [
            t_bbox_valid_mask[i].nonzero(as_tuple=False).squeeze(1)
            for i in range(batch_size)
        ]

        # Apply NMS
        topk_t_bbox_preds_nms_idx = [
            nms(
                t_pred_bboxes[i, topk_t_bbox_inds[i]],
                max_cls_conf[i, topk_t_bbox_inds[i]],
                iou_threshold=self.hyp.iou,
            )[: self.hyp.max_det]
            for i in range(batch_size)
        ]

        return topk_t_bbox_inds, topk_t_bbox_preds_nms_idx

    def _compute_distillation_loss(
        self,
        pred_scores: torch.Tensor,
        pred_distri: torch.Tensor,
        t_pred_scores: torch.Tensor,
        t_pred_distri: torch.Tensor,
        topk_t_bbox_inds: List[torch.Tensor],
        topk_t_bbox_preds_nms_idx: List[torch.Tensor],
        batch_size: int,
    ) -> torch.Tensor:
        """
        Compute knowledge distillation loss.

        Args:
            pred_scores: Student prediction scores
            pred_distri: Student distributions
            t_pred_scores: Teacher prediction scores
            t_pred_distri: Teacher distributions
            topk_t_bbox_inds: Indices of valid teacher boxes
            topk_t_bbox_preds_nms_idx: Indices after NMS
            batch_size: Batch size

        Returns:
            Distillation loss tensor [kl_box, cls_distill]
        """
        distill_loss = torch.zeros(2, device=self.device)

        # Select student scores for distillation classes
        s_pred_scores = pred_scores[:, :, : self.nc_origin][:, :, self.distill_indexes]

        # Classification distillation
        topk_s_pred_scores = [
            s_pred_scores[i, topk_t_bbox_inds[i]] for i in range(batch_size)
        ]
        topk_t_pred_scores = [
            t_pred_scores[i, topk_t_bbox_inds[i]] for i in range(batch_size)
        ]

        for i in range(batch_size):
            distill_loss[1] += (
                self.hyp.distill_weight
                * self.hyp.cls_distill
                * torch.mean(
                    (topk_s_pred_scores[i] - topk_t_pred_scores[i]).pow(2).float()
                )
                / batch_size
            )

        # Bounding box distillation
        nms_topk_t_bbox_distri = [
            t_pred_distri[i, topk_t_bbox_inds[i]][topk_t_bbox_preds_nms_idx[i]]
            for i in range(batch_size)
        ]
        nms_topk_s_bbox_distri = [
            pred_distri[i, topk_t_bbox_inds[i]][topk_t_bbox_preds_nms_idx[i]]
            for i in range(batch_size)
        ]

        for i in range(batch_size):
            s_topk_bbox_corner = nms_topk_s_bbox_distri[i].reshape(-1, self.reg_max)
            t_topk_bbox_corner = nms_topk_t_bbox_distri[i].reshape(-1, self.reg_max)

            # Compute weights from student predictions
            weight_targets = (
                topk_s_pred_scores[i]
                .reshape(-1, self.distill_indexes.size(0))
                .detach()
                .sigmoid()
            )
            weight_targets = weight_targets.max(dim=1)[0][
                topk_t_bbox_preds_nms_idx[i]
            ]

            distill_loss[0] += (
                self.hyp.distill_weight
                * self.kdl(
                    s_topk_bbox_corner,
                    t_topk_bbox_corner,
                    weight=weight_targets[:, None].expand(-1, 4).reshape(-1),
                    avg_factor=4.0,
                )
                * self.hyp.box
            )

        return distill_loss


    def move_boxes(
        xyxy: npt.NDArray[np.float64], offset: npt.NDArray[np.int32]
    ) -> npt.NDArray[np.float64]:
        """
        Parameters:
            xyxy: An array of shape `(n, 4)` containing the
                bounding boxes coordinates in format `[x1, y1, x2, y2]`
            offset: An array of shape `(2,)` containing offset values in format
                is `[dx, dy]`.

        Returns:
            Repositioned bounding boxes.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> xyxy = np.array([
            ...     [10, 10, 20, 20],
            ...     [30, 30, 40, 40]
            ... ])
            >>> offset = np.array([5, 5])
            >>> sv.move_boxes(xyxy=xyxy, offset=offset)
            array([[15, 15, 25, 25],
                [35, 35, 45, 45]])

            ```
        """
        return xyxy + np.hstack([offset, offset])


    def merge_sv(self, t_scores, t_bboxes, offsets, iou_threshold=0.5):
        """
        t_scores: [N, A, num_classes] (Logits/Scores từ Teacher)
        t_bboxes: [N, A, 4] (x1, y1, x2, y2)
        offsets: np.ndarray từ bước 1
        """
        detections_list = []
        target_classes = torch.tensor([82, 83, 84, 85], device=t_scores.device)
        for i, offset in enumerate(offsets):
            # 1. Lấy kết quả của mảnh thứ i
            scores_i = t_scores[i].sigmoid()
            conf_i, class_i = scores_i.max(dim=-1)
            
            # Lọc sơ bộ để giảm tải (ví dụ conf > 0.1)
            conf_mask = conf_i > 0.25
            class_mask = torch.isin(class_i, target_classes)
            
            # Kết hợp 2 mask bằng toán tử & (AND)
            mask = conf_mask & class_mask
            if not mask.any(): continue
            
            # 2. Tạo đối tượng sv.Detections cho từng mảnh
            # Chuyển tensor sang numpy vì sv.Detections làm việc trên numpy
            dets = sv.Detections(
                xyxy=t_bboxes[i, mask].cpu().numpy(),
                confidence=conf_i[mask].cpu().numpy(),
                class_id=class_i[mask].cpu().numpy()
            )
            dets.xyxy = move_boxes(dets.xyxy, offset[:2])
            detections_list.append(dets)

        # 4. Gộp tất cả mảnh (Detections.merge là hàm cực mạnh của sv)
        merged_detections = sv.Detections.merge(detections_list)
        
        # 5. Chạy NMS chuẩn của supervision
        return merged_detections.with_nms(threshold=iou_threshold)

    def merge_slices_supervision_style(self, boxes: torch.Tensor, scores: torch.Tensor, offsets: list, iou_threshold: float = 0.5):
        """
        Gộp kết quả của B mảnh cắt về 1 ảnh gốc và chạy NMS toàn cục.
        
        Args:
            boxes: Tensor shape [B, N, 4] (Tọa độ x1, y1, x2, y2 của B mảnh)
            scores: Tensor shape [B, N, C_need] (Điểm phân bố cho từng class)
            offsets: List B tuple tọa độ cắt [(dx1, dy1), (dx2, dy2), ...]
            iou_threshold: Ngưỡng IoU để xóa hộp trùng lặp (thường 0.45 - 0.6)
            
        Returns:
            final_boxes: Tensor shape [K, 4] (K là số lượng hộp sau Global NMS)
            final_scores: Tensor shape [K] (Điểm tự tin cao nhất)
            final_classes: Tensor shape [K] (Nhãn của class)
        """
        device = boxes.device
        B, N, C = scores.shape
        
        # 1. TRÍCH XUẤT NHÃN VÀ ĐIỂM CAO NHẤT
        # torch.max dọc theo chiều cuối cùng (dim=-1) trả về (values, indices)
        max_scores, class_ids = torch.max(scores.sigmoid(), dim=-1) # Cả hai đều có shape: [B, N]
        
        # 2. TỊNH TIẾN TỌA ĐỘ (SHIFT)
        # Biến đổi offsets thành tensor [B, 1, 4] chứa (dx, dy, dx, dy)
        offset_tensor = torch.tensor(offsets, device=device, dtype=torch.float32).view(B, 1, 2)
        offset_bboxes = offset_tensor.repeat(1, 1, 2)
        
        # Cộng tọa độ tịnh tiến
        shifted_boxes = boxes + offset_bboxes # Shape: [B, N, 4]
        
        # 3. ĐẬP PHẲNG (FLATTEN) ĐỂ GỘP B MẢNH
        shifted_boxes = shifted_boxes.view(-1, 4) # Shape: [B*N, 4]
        max_scores = max_scores.view(-1)          # Shape: [B*N]
        class_ids = class_ids.view(-1)            # Shape: [B*N]
        
        # --- Bước lọc rác (Quan trọng) ---
        # Trong trường hợp tensor bị pad số 0 hoặc box có điểm quá thấp
        valid_mask = max_scores > 0.25 # Lọc bỏ các box có confidence dưới 5%
        shifted_boxes = shifted_boxes[valid_mask]
        max_scores = max_scores[valid_mask]
        class_ids = class_ids[valid_mask]
        
        # 4. GLOBAL NMS (Loại bỏ trùng lặp ở vùng Overlap)
        # batched_nms sẽ NMS độc lập cho từng class, tránh việc box Người xóa nhầm box Xe
        keep_indices = torchvision.ops.batched_nms(
            boxes=shifted_boxes,
            scores=max_scores,
            idxs=class_ids,
            iou_threshold=iou_threshold
        )
        # Lấy ra kết quả xịn nhất cuối cùng
        final_boxes = shifted_boxes[keep_indices]
        final_scores = max_scores[keep_indices]
        final_classes = class_ids[keep_indices]
        
        return final_boxes, final_scores, final_classes
    

    def debug_draw_on_infer_tensor(self, infer_img_tensor, bboxes, scores, classes, counter=0, count_batch = 0):
        # 1. Lấy ảnh đầu tiên trong batch và ép về uint8 (0-255)
        img_1280 = (infer_img_tensor.detach().cpu() * 255).to(torch.uint8)
        
        # 2. Lấy boxes và scores của ảnh đầu tiên
        boxes_1280 = bboxes.detach().cpu()
        scores_1280 = scores.detach().cpu()
        classes_1280 = classes.detach().cpu()
        # 3. Lọc box tử tế
        # print(classes_1280.shape)
        mask = scores_1280 > 0.5
        # print(mask.shape)
        boxes_1280 = boxes_1280[mask]
        scores_1280 = scores_1280[mask]
        
        classes_1280 = classes_1280[mask]
        # exit()
        if len(boxes_1280) > 0:  
            # keep_indices = batched_nms(
            #     boxes_1280, 
            #     scores_1280, 
            #     classes_1280, 
            #     iou_threshold=0.45 
            # )
            
            # boxes_1280 = boxes_1280[keep_indices]
            # scores_1280 = scores_1280[keep_indices]
            # classes_1280 = classes_1280[keep_indices]   
            labels_str = [f"{int(c.item())}: {s.item():.2f}" for c, s in zip(classes_1280, scores_1280)]
            result_img = draw_bounding_boxes(img_1280, boxes_1280, labels_str, colors="green", width=5)
            
            # Lưu ra ổ cứng
            img_cv2 = result_img.permute(1, 2, 0).numpy()
            img_cv2 = cv2.cvtColor(img_cv2, cv2.COLOR_RGB2BGR)
            # print(counter[0].split('/')[-1],'================')
            # exit()
            # print(f"../pseudo_images/{counter.split('/')[-1]}")
            cv2.imwrite(f"../pseudo_images/{counter.split('/')[-1]}_{count_batch}.jpg", img_cv2)
            cv2.imwrite(f"../pseudo_images/{counter.split('/')[-1].replace('.jpg', '_1280.jpg')}", self.tensor_to_cv2(img_1280))
            print("Đã lưu ảnh debug trên nền tensor 1280 gốc!")

    def tensor_to_cv2(self, tensor_img):
        # 1. Đẩy về CPU và lật trục từ [C, H, W] sang [H, W, C]
        img_hwc = tensor_img.cpu().permute(1, 2, 0).numpy()
        
        # 2. Đảm bảo kiểu dữ liệu là uint8 (0-255)
        if img_hwc.dtype != np.uint8: 
            img_hwc = img_hwc.astype(np.uint8)
            
        # 3. Đổi hệ màu từ RGB (PyTorch) sang BGR (OpenCV)
        img_bgr = cv2.cvtColor(img_hwc, cv2.COLOR_RGB2BGR)
        
        return img_bgr

    def __call__(
        self,
        preds: tuple,
        img: torch.Tensor,
        t_preds: Optional[tuple] = None,
        ssl_t_preds: Optional[tuple] = None,
        batch: dict = None,
        offsets: Optional[List[Tuple[int, int]]] = None,
        slices_per_image: Optional[List[int]] = None,
        sahi: Boolean = False,
        epoch: int = -1,
        fpn_feats=None,                              # list[Tensor] pre-Detect FPN maps for contrastive loss
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate total loss, handling Standard, Distillation, and Semi-Supervised (SSL) modes.
        """
        # 1. Prepare Student Predictions
        feats = preds[1] if isinstance(preds, tuple) else preds
        
        (
            pred_scores, pred_distri, pred_bboxes,
            anchor_points, stride_tensor, imgsz,
        ) = self._prepare_predictions(feats)
        batch_size = pred_scores.shape[0]

        # 2. Prepare Targets & Assignments
        gt_labels, gt_bboxes, mask_gt = self._prepare_targets(batch, batch_size, imgsz)
        # self.assigner.beta = 6.0
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels, gt_bboxes, mask_gt,
        )
        
        mask_0 = fg_mask[0].bool()
        
        # # print(fg_mask_0.shape, mask_0.shape )
        # # exit()
        # pred_bboxes_absolute = pred_bboxes.detach() * stride_tensor
        # stu_scores = pred_scores[:, :, self.ssl_classes].sigmoid()[0][mask_0]
        # scores = stu_scores.max(dim=-1).values
        # stu_bboxes = pred_bboxes_absolute[0][mask_0]
        # labels_stu = stu_scores.argmax(dim=-1)
        # print(labels_stu)
        # # print(stu_scores.shape)
        # # print(pred_bboxes[0][mask_0].shape)
        # # exit()
        
        # self.debug_draw_on_infer_tensor(
        #     infer_img_tensor=batch['img'], # Thay bằng biến chứa ảnh đầu vào của bạn nếu tên khác
        #     bboxes=stu_bboxes,
        #     scores= scores,
        #     classes=labels_stu,
        #     counter = 'b/b.jpg'
        # )
        # exit()
        # 3. Initialize Loss Containers (Zero-filled)
        # Shapes: Distill (2: kl_box, cls_distill), SSL (3: consist, pseudo_cls, pseudo_box)
        distill_loss = torch.zeros(2, device=self.device)
        ssl_loss = torch.zeros(3, device=self.device)
        ssl_loss_mask = None

        # 4. Compute Distillation & SSL Losses
        if t_preds is not None:
            # A. Distillation Logic
            t_scores, t_distri, t_bboxes, t_anchors = self._extract_teacher_predictions(t_preds, batch_size)
            topk_t_inds, topk_t_nms_idx = self._select_valid_teacher_boxes(t_scores, t_bboxes, batch_size)

            distill_loss = self._compute_distillation_loss(
                pred_scores, pred_distri,
                t_scores, t_distri,
                topk_t_inds, topk_t_nms_idx, batch_size,
            )

            # B. SSL Logic (Nested: requires teacher context)
            if (ssl_t_preds is not None):
                if (epoch + 1 < self.warm_up_ssl_epoch):
                    # IN FEW FIRST EPOCHS: Only keep gradient for anchors that have at least
                    # ONE positive target within the semi-supervised classes.
                    # hard_target_scores, hard_target_bboxes, hard_fg_mask = generate_gaussian_targets_dynamic(
                    #                         gt_labels, gt_bboxes, mask_gt, stride_tensor,
                    #                         self.nc, radius=0, device=target_scores.device,
                    #                         gt_target_scores=target_scores, 
                    #                         gt_target_bboxes=target_bboxes, 
                    #                         gt_fg_mask=fg_mask)
                    hard_target_scores, hard_target_bboxes, hard_fg_mask = generate_4point_targets_dynamic(
                                            gt_labels, gt_bboxes, mask_gt, stride_tensor,
                                            self.nc, device=target_scores.device,
                                            gt_target_scores=target_scores, 
                                            gt_target_bboxes=target_bboxes, 
                                            gt_fg_mask=fg_mask)
                    target_scores = hard_target_scores
                    target_bboxes = hard_target_bboxes
                    fg_mask       = hard_fg_mask


                if (epoch + 1 > self.warm_up_ssl_epoch):
                    n_slices = ssl_t_preds[1].shape[0]  # total slices across all images
                    ssl_t_scores, ssl_t_distri, ssl_t_bboxes, ssl_t_anchor = self._extract_ssl_teacher_predictions(ssl_t_preds, n_slices)

                    # Split flat slice tensors back into per-image groups
                    n_images = len(slices_per_image)
                    slice_splits = torch.split(ssl_t_scores, slices_per_image, dim=0)
                    bbox_splits  = torch.split(ssl_t_bboxes,  slices_per_image, dim=0)

                    stud_scores_ssl = pred_scores[:, :, self.ssl_classes]
                    max_objects = 100
                    device = pred_scores.device

                    all_pseudo_boxes = torch.zeros((n_images, max_objects, 4), device=device)
                    all_pseudo_lbls  = torch.zeros((n_images, max_objects, 1), device=device)

                    for img_i in range(n_images):
                        # Per-image slice tensors: [N_slices_i, A, C]
                        img_t_scores = slice_splits[img_i]
                        img_t_bboxes = bbox_splits[img_i]
                        n_img_slices = img_t_scores.shape[0]

                        # Select valid anchors + NMS per slice, then merge across slices
                        topk_t_inds, topk_t_nms_idx = self._select_valid_teacher_boxes(img_t_scores, img_t_bboxes, n_img_slices)
                        topk_scores = [img_t_scores[s, topk_t_inds[s]][topk_t_nms_idx[s]] for s in range(n_img_slices)]
                        topk_bboxes = [img_t_bboxes[s, topk_t_inds[s]][topk_t_nms_idx[s]] for s in range(n_img_slices)]

                        # merge_sv expects [N_slices, K, C] padded tensors — pad here
                        topk_scores_padded = pad_sequence(topk_scores, batch_first=True, padding_value=-5.0)
                        topk_bboxes_padded = pad_sequence(topk_bboxes, batch_first=True, padding_value=-5.0)

                        detection = self.merge_sv(topk_scores_padded, topk_bboxes_padded, offsets)
                        det_conf   = torch.from_numpy(detection.confidence).to(device)
                        det_bboxes = torch.from_numpy(detection.xyxy).to(device)
                        det_cls    = torch.from_numpy(detection.class_id).to(device)

                        N = det_bboxes.shape[0]
                        limit = min(N, max_objects)
                        all_pseudo_boxes[img_i, :limit] = det_bboxes[:limit].float()
                        all_pseudo_lbls[img_i, :limit, 0] = det_cls[:limit].float()

                    mask_gt = all_pseudo_boxes.sum(2, keepdim=True).gt_(0)

                    target_ssl_labels, target_ssl_bboxes, target_ssl_scores, fg_ssl_mask, _ = self.assigner(
                        pred_scores.detach().sigmoid(),
                        (pred_bboxes.detach() * stride_tensor).type(all_pseudo_boxes.dtype),
                        anchor_points * stride_tensor,
                        all_pseudo_lbls, all_pseudo_boxes, mask_gt,
                    )

                    target_ssl_scores = target_ssl_scores[:, :, self.ssl_classes]

                    pseudo_lbls, pseudo_boxes, scores, conf_mask, background_mask, max_probs = self.ssl_loss.generate_pseudo_labels(
                        target_ssl_scores, target_ssl_bboxes, target_ssl_labels
                    )

                    ssl_loss[1], ssl_loss[2] = self.ssl_loss.pseudo_label_loss(
                        stud_scores_ssl, pred_bboxes,
                        target_ssl_labels, target_ssl_bboxes, target_ssl_scores, conf_mask, stride_tensor, background_mask
                    )

                    # Confidence mask now will contain both foreground and background objects
                    conf_mask = conf_mask | background_mask

                    # Create a mask where we have a pseudo-label BUT no ground truth (target is background)
                    # This ensures we don't accidentally erase real Ground Truth labels if we have a mixed batch.
                    # 1. Define the condition (Shape: B x A x 1)
                    # Identifies anchors where we want to neutralize ALL ssl classes
                    neutralize_anchor = conf_mask.unsqueeze(-1) & \
                                        (target_scores[:, :, self.ssl_classes] < 0.011).all(dim=-1, keepdim=True)

                    # 2. Initialize output mask (All True)
                    ssl_loss_mask = torch.ones_like(target_scores, dtype=torch.bool)

                    # 3. Apply to SSL classes
                    # Expand (B, x A x 1) -> (B x A x K) to match the slice
                    # We use ~neutralize_anchor because we want True (keep) where neutralize is False
                    ssl_loss_mask[:, :, self.ssl_classes] = ~neutralize_anchor.expand(-1, -1, len(self.ssl_classes))
                else:
                    ssl_loss_mask = torch.zeros_like(target_scores, dtype=torch.bool)

                    # -------------------------------------------------------
                    # WARM-UP MODE (No Teacher): Image-Level Filtering
                    # -------------------------------------------------------
                    # If image 'i' has a label of class c -> Set entire mask for image 'i' at class c to 1.0 (True)
                    # If image 'j' has no label -> Leave mask as 0.0 (False)
                    has_positive_ssl_target = (target_scores[:, :, self.ssl_classes] > 0.011).any(dim=1, keepdim=True)
                    
                    # # -------------------------------------------------------
                    # # ANCHOR-LEVEL MASKING: Only Train on Positive + Safe Background
                    # # -------------------------------------------------------
                    # # CONSERVATIVE - Only positive anchors
                    # # This is safest for partially labeled data
                    # has_positive_ssl_target = (target_scores[:, :, self.ssl_classes] > 0.1).any(dim=-1, keepdim=True)  # (B, A)

                    mask_broadcaster = has_positive_ssl_target.expand(-1, target_scores.shape[1], len(self.ssl_classes))
                    with torch.no_grad():
                        curr_probs = torch.sigmoid(pred_scores[:, :, self.ssl_classes])
                    max_probs, _ = curr_probs.max(dim=-1) # max in classes dimension 
                    threshold = max_probs.mean(dim=-1) + 2.119 * max_probs.std(dim=-1) # mean in anchors dimension; 2.119
                    is_risky_bg = \
                        (target_scores[:, :, self.ssl_classes] < 0.011).all(dim=-1, keepdim=True) & \
                        (max_probs > threshold[:, None].expand(batch_size, max_probs.size(-1)))[..., None]
                    
                    ssl_loss_mask[:, :, self.ssl_classes] = mask_broadcaster & (~is_risky_bg)

        # 5. Compute Main Detection Loss
        # Note: Uses `pred_scores` which may have been mutated by the SSL block above
        
        detect_loss = self._compute_detection_loss(
            pred_scores, pred_distri, pred_bboxes,
            target_scores, target_bboxes,
            anchor_points, stride_tensor, fg_mask,
            ssl_mask=ssl_loss_mask,
            epoch=epoch
        )

        if not self.do_ssl:
            loss = torch.cat([detect_loss, distill_loss])
            if not self.do_contrastive:
                return loss.sum() * batch_size, loss.detach()
            c_weight, c_tau = self._contrastive_schedule(epoch)
            if c_weight > 0.0 and fpn_feats is not None:
                c_loss_val = self._compute_contrastive_loss(fpn_feats, batch, tau=c_tau)
                # Guard: NaN/Inf can occur if the MLP outputs a zero-norm vector
                # in the very first steps after warmup — clamp to safe zero instead.
                if not torch.isfinite(c_loss_val):
                    c_loss_val = torch.tensor(0.0, device=self.device)
            else:
                # warmup phase: skip computation entirely (0 × NaN = NaN otherwise)
                c_loss_val = torch.tensor(0.0, device=self.device)
            contrastive_item = torch.tensor([c_loss_val.detach()], device=self.device)
            total_loss = loss.sum() * batch_size + c_weight * c_loss_val
            return total_loss, torch.cat([loss, contrastive_item]).detach()

        # 6. Aggregate & Return
        # Full loss vector: [box, cls, dfl, kl_box, cls_distill, ssl_const, ssl_cls, ssl_box, (contrast)]
        full_loss = torch.cat([detect_loss, distill_loss, ssl_loss])
        if not self.do_contrastive:
            return full_loss.sum() * batch_size, full_loss.detach()

        c_weight, c_tau = self._contrastive_schedule(epoch)
        if c_weight > 0.0 and fpn_feats is not None:
            c_loss_val = self._compute_contrastive_loss(fpn_feats, batch, tau=c_tau)
            # Guard: NaN/Inf can occur if the MLP outputs a zero-norm vector
            # in the very first steps after warmup — clamp to safe zero instead.
            if not torch.isfinite(c_loss_val):
                c_loss_val = torch.tensor(0.0, device=self.device)
        else:
            # warmup phase: skip computation entirely (0 × NaN = NaN otherwise)
            c_loss_val = torch.tensor(0.0, device=self.device)
        contrastive_item = torch.tensor([c_loss_val.detach()], device=self.device)
        total_loss = full_loss.sum() * batch_size + c_weight * c_loss_val

        return total_loss, torch.cat([full_loss, contrastive_item]).detach()

    # ------------------------------------------------------------------
    def _compute_contrastive_loss(self, fpn_feats, batch, tau: float = None) -> torch.Tensor:
        """
        Extract one feature vector per GT bbox via center-point sampling on the
        FPN feature map, then compute the Prototype Contrastive Loss.

        Replaces the previous RoI-Align approach with a single tensor gather:
            col = int(cx / stride),  row = int(cy / stride)
            feat_vec = feat[batch_idx, :, row, col]   # shape [C]

        This is native to YOLO's design — the responsible grid cell IS the cell
        whose center is closest to the object center, so sampling there gives
        exactly the feature that the Detect head uses for that object.

        FPN level assignment (derived from self.stride, e.g. [8, 16, 32]):
            threshold[i] = stride[i+1] × 6
            max(w,h) <  stride[1]×6  →  level 0 / stride[0]  (P3, small objects)
            max(w,h) <  stride[2]×6  →  level 1 / stride[1]  (P4, medium objects)
            max(w,h) >= stride[2]×6  →  level 2 / stride[2]  (P5, large objects)

        Args:
            fpn_feats: list of 3 raw FPN tensors (detached), full channel count
                       [(B,256,H/8,W/8), (B,512,H/16,W/16), (B,1024,H/32,W/32)]
            batch:     training batch dict (keys: img, cls, bboxes, batch_idx)
            tau:       optional temperature override from annealing schedule
        Returns:
            scalar contrastive loss (differentiable through ContrastiveHead MLPs)
        """
        if fpn_feats is None or self._contrastive_heads is None:
            return torch.tensor(0.0, device=self.device, requires_grad=False)

        feat_device = fpn_feats[0].device
        gt_cls    = batch["cls"].view(-1).long().to(feat_device)          # [N_gt]
        gt_bboxes = batch["bboxes"].to(feat_device)                       # [N_gt, 4] norm xywh
        batch_idx = batch["batch_idx"].view(-1).long().to(feat_device)    # [N_gt]

        if gt_cls.shape[0] == 0:
            return torch.tensor(0.0, device=self.device, requires_grad=False)

        img_h, img_w = batch["img"].shape[-2:]

        # Object center and size in pixels
        cx = gt_bboxes[:, 0] * img_w    # [N_gt]
        cy = gt_bboxes[:, 1] * img_h
        pw = gt_bboxes[:, 2] * img_w
        ph = gt_bboxes[:, 3] * img_h

        max_side = torch.max(pw, ph)

        # Use model strides directly — avoids hardcoding [8, 16, 32] and
        # automatically adapts if the model uses different stride values.
        strides = [int(s) for s in self.stride.tolist()]   # e.g. [8, 16, 32]

        # Threshold between level i and i+1 = stride[i+1] × 6
        # This ensures each assigned bbox covers ~6–12 cells on its feature map:
        #   stride[1]×6 = 16×6 = 96   (P3 → P4 boundary)
        #   stride[2]×6 = 32×6 = 192  (P4 → P5 boundary)
        # The logic is gap-free: <96 → P3, [96,192) → P4, ≥192 → P5
        thresholds = [strides[i + 1] * 6 for i in range(len(strides) - 1)]

        all_embeddings, all_labels = [], []

        for lvl, (feat, stride) in enumerate(zip(fpn_feats, strides)):
            # ── FPN level assignment ──────────────────────────────────────
            if lvl == 0:   mask = max_side < thresholds[0]
            elif lvl == 1: mask = (max_side >= thresholds[0]) & (max_side < thresholds[1])
            else:          mask = max_side >= thresholds[1]

            if mask.sum() == 0:
                continue

            # Optional topk cap per level to bound memory
            selected = mask.nonzero(as_tuple=False).squeeze(1)
            if self.contrastive_topk and selected.numel() > self.contrastive_topk:
                selected = selected[: self.contrastive_topk]

            feat_h, feat_w = feat.shape[2], feat.shape[3]

            # ── Center-point sampling (replaces RoI-Align) ───────────────
            # Map object center from pixel space to feature-map grid coords
            col = (cx[selected] / stride).long().clamp(0, feat_w - 1)  # [M]
            row = (cy[selected] / stride).long().clamp(0, feat_h - 1)  # [M]
            bi  = batch_idx[selected]                                    # [M]

            # Single gather: no pooling, no interpolation — O(M·C) memory
            feat_vecs = feat[bi, :, row, col]                            # [M, C]

            # ── Project to shared embedding space via MLP head ───────────
            embeddings = self._contrastive_heads[lvl](feat_vecs)         # [M, proj_dim]
            all_embeddings.append(embeddings)
            all_labels.append(gt_cls[selected])

        if not all_embeddings:
            return torch.tensor(0.0, device=self.device, requires_grad=False)

        embeddings = torch.cat(all_embeddings, dim=0)   # [N_total, proj_dim]
        labels     = torch.cat(all_labels,     dim=0)   # [N_total]
        return self.contrastive_loss_fn(embeddings, labels, tau=tau)


class v8ERDSegmentationLoss(v8ERDDetectionLoss):
    """Enhanced segmentation loss with knowledge distillation support."""

    def __init__(
        self,
        model,
        add_on_indexes: Optional[List[int]] = None,
        ignore_distill_indexes: Optional[List[int]] = None,
        tal_topk: int = 10,
        nc_origin: int = 80,
        t_stride: Optional[torch.Tensor] = None,
    ):
        """Initialize segmentation loss with overlap mask setting."""
        super().__init__(
            model, add_on_indexes, ignore_distill_indexes, tal_topk, nc_origin, t_stride
        )
        self.overlap = model.args.overlap_mask

    @staticmethod
    def single_mask_loss(
        gt_mask: torch.Tensor,
        pred: torch.Tensor,
        proto: torch.Tensor,
        xyxy: torch.Tensor,
        area: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute instance segmentation loss for a single image.

        Args:
            gt_mask: Ground truth mask (n, H, W)
            pred: Predicted mask coefficients (n, 32)
            proto: Prototype masks (32, H, W)
            xyxy: Ground truth bounding boxes in xyxy format (n, 4)
            area: Area of each ground truth bbox (n,)

        Returns:
            Mask loss tensor
        """
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)
        loss = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        return (crop_mask(loss, xyxy).mean(dim=(1, 2)) / area).sum()

    def calculate_segmentation_loss(
        self,
        fg_mask: torch.Tensor,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        target_bboxes: torch.Tensor,
        batch_idx: torch.Tensor,
        proto: torch.Tensor,
        pred_masks: torch.Tensor,
        imgsz: torch.Tensor,
        overlap: bool,
    ) -> torch.Tensor:
        """
        Calculate instance segmentation loss.

        Args:
            fg_mask: Binary tensor indicating positive anchors (BS, N_anchors)
            masks: Ground truth masks (BS, H, W) or (BS, ?, H, W)
            target_gt_idx: GT object indices for each anchor (BS, N_anchors)
            target_bboxes: GT bounding boxes (BS, N_anchors, 4)
            batch_idx: Batch indices (N_labels, 1)
            proto: Prototype masks (BS, 32, H, W)
            pred_masks: Predicted masks (BS, N_anchors, 32)
            imgsz: Image size (2,)
            overlap: Whether masks overlap

        Returns:
            Segmentation loss tensor
        """
        _, _, mask_h, mask_w = proto.shape
        loss = 0

        # Normalize bboxes
        target_bboxes_normalized = target_bboxes / imgsz[[1, 0, 1, 0]]
        marea = xyxy2xywh(target_bboxes_normalized)[..., 2:].prod(2)
        mxyxy = target_bboxes_normalized * torch.tensor(
            [mask_w, mask_h, mask_w, mask_h], device=proto.device
        )

        for i, (fg_mask_i, target_gt_idx_i, pred_masks_i, proto_i, mxyxy_i, marea_i, masks_i) in enumerate(
            zip(fg_mask, target_gt_idx, pred_masks, proto, mxyxy, marea, masks)
        ):
            if fg_mask_i.any():
                mask_idx = target_gt_idx_i[fg_mask_i]

                if overlap:
                    gt_mask = (masks_i == (mask_idx + 1).view(-1, 1, 1)).float()
                else:
                    gt_mask = masks[batch_idx.view(-1) == i][mask_idx]

                loss += self.single_mask_loss(
                    gt_mask,
                    pred_masks_i[fg_mask_i],
                    proto_i,
                    mxyxy_i[fg_mask_i],
                    marea_i[fg_mask_i],
                )
            else:
                # Prevent unused gradient errors
                loss += (proto * 0).sum() + (pred_masks * 0).sum()

        return loss / fg_mask.sum()

    def _compute_segmentation_loss(
        self,
        fg_mask: torch.Tensor,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        target_bboxes: torch.Tensor,
        batch_idx: torch.Tensor,
        proto: torch.Tensor,
        pred_masks: torch.Tensor,
        imgsz: torch.Tensor,
    ) -> torch.Tensor:
        """Compute segmentation loss with downsampling if needed."""
        _, _, mask_h, mask_w = proto.shape

        if tuple(masks.shape[-2:]) != (mask_h, mask_w):
            masks = F.interpolate(masks[None], (mask_h, mask_w), mode="nearest")[0]

        return self.calculate_segmentation_loss(
            fg_mask,
            masks,
            target_gt_idx,
            target_bboxes,
            batch_idx,
            proto,
            pred_masks,
            imgsz,
            self.overlap,
        )

    def _compute_mask_distillation_loss(
        self,
        pred_masks: torch.Tensor,
        proto: torch.Tensor,
        t_pred_masks: torch.Tensor,
        t_proto: torch.Tensor,
        topk_t_bbox_inds: List[torch.Tensor],
        batch_size: int,
    ) -> torch.Tensor:
        """
        Compute mask distillation loss.

        Args:
            pred_masks: Student mask predictions
            proto: Student prototypes
            t_pred_masks: Teacher mask predictions
            t_proto: Teacher prototypes
            topk_t_bbox_inds: Valid teacher box indices
            batch_size: Batch size

        Returns:
            Mask distillation loss
        """
        mask_distill_loss = 0

        for i in range(batch_size):
            # Generate masks from prototypes
            t_masks = torch.einsum("in,nhw->ihw", t_pred_masks[i], t_proto[i])
            s_masks = torch.einsum("in,nhw->ihw", pred_masks[i], proto[i])

            # Select valid masks
            topk_t_masks = t_masks[topk_t_bbox_inds[i]]
            topk_s_masks = s_masks[topk_t_bbox_inds[i]]

            mask_distill_loss += (
                self.hyp.distill_weight
                * torch.mean((topk_t_masks - topk_s_masks).pow(2).float())
                / batch_size
            )

        return mask_distill_loss

    def __call__(
        self, preds: tuple, t_preds: Optional[tuple], batch: dict
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate total segmentation loss.

        Args:
            preds: Student model predictions
            t_preds: Teacher model predictions (None during validation)
            batch: Batch dictionary

        Returns:
            Tuple of (total_loss, loss_items)
        """
        # Extract predictions
        feats, pred_masks, proto = preds if len(preds) == 3 else preds[1]
        batch_size, _, mask_h, mask_w = proto.shape

        (
            pred_scores,
            pred_distri,
            pred_bboxes,
            anchor_points,
            stride_tensor,
            imgsz,
        ) = self._prepare_predictions(feats)

        pred_masks = pred_masks.permute(0, 2, 1).contiguous()

        # Prepare targets with error handling
        try:
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat(
                (batch_idx, batch["cls"].view(-1, 1), batch["bboxes"]), 1
            )
            targets = self.preprocess(
                targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]]
            )
            gt_labels, gt_bboxes = targets.split((1, 4), 2)
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        except RuntimeError as e:
            raise TypeError(
                "ERROR ❌ segment dataset incorrectly formatted or not a segment dataset.\n"
                "This error can occur when incorrectly training a 'segment' model on a 'detect' dataset, "
                "i.e. 'yolo train model=yolo11n-seg.pt data=coco8.yaml'.\n"
                "Verify your dataset is a correctly formatted 'segment' dataset using 'data=coco8-seg.yaml' "
                "as an example.\nSee https://docs.ultralytics.com/datasets/segment/ for help."
            ) from e

        # Task-aligned assignment
        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        # Initialize loss [box, seg, cls, dfl, kl_box, cls_distill, mask_distill]
        loss = torch.zeros(7, device=self.device)

        # Select add-on classes
        erd_pred_scores = pred_scores[:, :, self.add_on_indexes]
        erd_target_scores = target_scores[:, :, self.add_on_indexes]
        target_scores_sum = max(erd_target_scores.sum(), 1)

        # Classification loss
        loss[2] = (
            self.bce(erd_pred_scores, erd_target_scores.to(pred_scores.dtype)).sum()
            / target_scores_sum
        )

        if fg_mask.sum():
            # Bounding box loss
            loss[0], loss[3] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
            )

            # Segmentation loss
            masks = batch["masks"].to(self.device).float()
            loss[1] = self._compute_segmentation_loss(
                fg_mask,
                masks,
                target_gt_idx,
                target_bboxes,
                batch_idx,
                proto,
                pred_masks,
                imgsz,
            )
        else:
            # Prevent unused gradient errors
            loss[1] += (proto * 0).sum() + (pred_masks * 0).sum()

        # Apply loss gains
        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.box
        loss[2] *= self.hyp.cls
        loss[3] *= self.hyp.dfl

        # Add distillation loss if teacher available
        if t_preds is not None:
            # Extract teacher predictions
            t_feats, t_pred_masks, t_proto = (
                t_preds if len(t_preds) == 3 else t_preds[1]
            )
            t_pred_scores, t_pred_distri, t_pred_bboxes, _ = (
                self._extract_teacher_predictions((None, t_feats), batch_size)
            )
            t_pred_masks = t_pred_masks.permute(0, 2, 1).contiguous()

            # Select valid teacher boxes
            topk_t_bbox_inds, topk_t_bbox_preds_nms_idx = (
                self._select_valid_teacher_boxes(
                    t_pred_scores, t_pred_bboxes, batch_size
                )
            )

            # Compute distillation losses
            distill_loss = self._compute_distillation_loss(
                pred_scores,
                pred_distri,
                t_pred_scores,
                t_pred_distri,
                topk_t_bbox_inds,
                topk_t_bbox_preds_nms_idx,
                batch_size,
            )

            loss[4] = distill_loss[0]  # KL box loss
            loss[5] = distill_loss[1]  # Classification distillation

            # Mask distillation
            loss[6] = self._compute_mask_distillation_loss(
                pred_masks, proto, t_pred_masks, t_proto, topk_t_bbox_inds, batch_size
            )

        return loss.sum() * batch_size, loss.detach()
