import torch
import numpy as np
import supervision as sv
from supervision.utils.image import get_image_resolution_wh

# Giả sử img_tensor là [1, 3, H, W]
def slice_to_batch_sv(img_tensor, slice_wh=1280, overlap_wh=200):
    _, C, H, W = img_tensor.shape
    resolution_wh = (W, H)
    
    # Gọi trực tiếp hàm ẩn của supervision để lấy offsets chuẩn
    # Hàm này trả về np.ndarray [N, 4] dạng (x_min, y_min, x_max, y_max)
    offsets = sv.InferenceSlicer._generate_offset(
        resolution_wh=resolution_wh,
        slice_wh=(slice_wh, slice_wh),
        overlap_wh=(overlap_wh, overlap_wh)
    )
    
    slices = []
    for offset in offsets:
        x1, y1, x2, y2 = offset
        # Cắt trực tiếp trên tensor (nhanh hơn cắt trên numpy/cv2)
        slices.append(img_tensor[:, :, y1:y2, x1:x2])
        
    return torch.cat(slices, dim=0), offsets


def merge_sv(t_scores, t_bboxes, offsets, iou_threshold=0.5):
    """
    t_scores: [N, A, num_classes] (Logits/Scores từ Teacher)
    t_bboxes: [N, A, 4] (x1, y1, x2, y2)
    offsets: np.ndarray từ bước 1
    """
    detections_list = []
    
    for i, offset in enumerate(offsets):
        # 1. Lấy kết quả của mảnh thứ i
        scores_i = t_scores[i].sigmoid()
        conf_i, class_i = scores_i.max(dim=-1)
        
        # Lọc sơ bộ để giảm tải (ví dụ conf > 0.1)
        mask = conf_i > 0.1
        if not mask.any(): continue
        
        # 2. Tạo đối tượng sv.Detections cho từng mảnh
        # Chuyển tensor sang numpy vì sv.Detections làm việc trên numpy
        dets = sv.Detections(
            xyxy=t_bboxes[i, mask].cpu().numpy(),
            confidence=conf_i[mask].cpu().numpy(),
            class_id=class_i[mask].cpu().numpy()
        )
        
        # 3. Dùng hàm move_detections của sv để đưa về tọa độ ảnh gốc
        # offset[:2] chính là [dx, dy]
        dets = sv.detection.core.move_detections(dets, offset[:2])
        detections_list.append(dets)

    # 4. Gộp tất cả mảnh (Detections.merge là hàm cực mạnh của sv)
    merged_detections = sv.Detections.merge(detections_list)
    
    # 5. Chạy NMS chuẩn của supervision
    return merged_detections.with_nms(threshold=iou_threshold)

