import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List

class ImageBatchSlicer:
    def __init__(self, slice_size: int = 640, overlap_ratio: float = 0.2):
        self.slice_size = slice_size
        self.overlap_ratio = overlap_ratio

    def _compute_axis_starts(self, image_size: int, slice_size: int, stride: int) -> List[int]:
        """Logic lấy từ supervision: Đảm bảo bao phủ toàn bộ ảnh và khớp mép cuối."""
        if image_size <= slice_size:
            return [0]

        last_start = image_size - slice_size
        # np.arange không bao gồm stop, nên chúng ta lấy đến trước last_start
        starts = np.arange(0, last_start, stride).tolist()
        
        # Nếu chưa có starts hoặc start cuối cùng chưa chạm tới mép phải/dưới, thêm last_start
        if not starts or starts[-1] != last_start:
            starts.append(last_start)
        return starts

    def slice_image_to_batch(
        self, 
        image_tensor: torch.Tensor
    ) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        """
        Cắt image_tensor [1, C, H, W] thành batch [N, C, S, S]
        Trả về: (batched_slices, offsets_xy)
        """
        B, C, H, W = image_tensor.shape
        assert B == 1, "Slicer chỉ hỗ trợ input với batch_size = 1 (1 ảnh lớn)."

        overlap_px = int(self.slice_size * self.overlap_ratio)
        stride = self.slice_size - overlap_px

        # 1. Tính toán tọa độ bắt đầu theo logic của supervision
        y_starts = self._compute_axis_starts(H, self.slice_size, stride)
        x_starts = self._compute_axis_starts(W, self.slice_size, stride)

        slices = []
        offsets = []

        # 2. Thực hiện cắt (Slicing)
        for y in y_starts:
            for x in x_starts:
                # Trích xuất vùng ảnh [1, C, S, S]
                # Nhờ logic _compute_axis_starts, y+slice_size luôn <= H
                slice_tensor = image_tensor[:, :, y : y + self.slice_size, x : x + self.slice_size]
                
                # Trong trường hợp ảnh cực nhỏ (nhỏ hơn slice_size), vẫn cần pad
                if slice_tensor.shape[2] < self.slice_size or slice_tensor.shape[3] < self.slice_size:
                    pad_h = self.slice_size - slice_tensor.shape[2]
                    pad_w = self.slice_size - slice_tensor.shape[3]
                    slice_tensor = F.pad(slice_tensor, (0, pad_w, 0, pad_h), mode='constant', value=0.0)

                slices.append(slice_tensor)
                # Offset lưu theo định dạng (x, y) để dễ cộng vào bboxes sau này
                offsets.append((x, y))

        # 3. Gộp thành tensor lớn [N, C, slice_size, slice_size]
        batched_slices = torch.cat(slices, dim=0)

        return batched_slices, offsets