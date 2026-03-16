from ultralytics import YOLO

if __name__ == "__main__":
    # pseudo_images/fire_000445_9.jpg
    model = YOLO("sahi_weights/train62/weights/last.pt")
    # pseudo_images/fire_images (1183)_1280.jpg
    # pseudo_images/fire_000445_1280.jpg
    # a = ['../pseudo_images/fire_000445_1.jpg', '../pseudo_images/fire_000445_2.jpg', '../pseudo_images/fire_000445_3.jpg', '../pseudo_images/fire_000445_4.jpg', '../pseudo_images/fire_000445_5.jpg', '../pseudo_images/fire_000445_6.jpg', '../pseudo_images/fire_000445_7.jpg', '../pseudo_images/fire_000445_8.jpg', '../pseudo_images/fire_000445_9.jpg']
    model("../yolo_erd/ROI.mp4", classes=[80, 81, 82, 83, 84, 85], imgsz=1280, save=True, device=0, agnostic_nms=True, project = 'save_weights', conf = 0.25)
    # model('../pseudo_images/fire_000445_1280.jpg', classes=[80, 81, 82, 83, 84, 85], imgsz=640, save=True, device=0, agnostic_nms=False, project = 'save_weights', conf = 0.01)
    # all_class/valid/images/mm_000340_jpg.rf.5f47e3ad7bf9e756861937c47dd259e2.jpg
    # pseudo_images/fire_001606_1280.jpg
    