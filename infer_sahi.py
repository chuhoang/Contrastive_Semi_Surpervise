import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO


# if __name__ == "__main__":
#     model = YOLO("../erd_seq_fire_smoke_hel.pt")

#     model("ROI.mp4", classes=[80, 81, 82, 83, 84, 85], imgsz=1280, save=True, device=0, agnostic_nms=True)


# --------- Config ---------
# pseudo_images/mm_part2_000785_jpg.rf.a23e0be72ca51fa396baaa24407b5714.jpg
# pseudo_images/mm_PartB_00526_jpg.rf.454de6e3673f3d05fb75c8b23736f8b5.jpg
# pseudo_images/fire_images (444).jpg
# pseudo_images/fire_sm_000081_1280.jpg
# pseudo_images/mm_PartB_00993_jpg.rf.f75b450cc4676f72b72d606f18dee2aa.jpg
# pseudo_images/fire_001875.jpg
# pseudo_images/mm_part2_001140_jpg.rf.23bd748619a5e66694b6dcd2f26f9fe6_1280.jpg
# pseudo_images/mm_PartA_00505_jpg.rf.5bf48d33ac991048f33ff0336e7078b6_1280.jpg
# pseudo_images/fire_images (1970).jpg
VIDEO_PATH = "../yolo_erd/ROI.mp4"  # input video
MODEL_PATH = "sahi_weights/train62/weights/last.pt"         # YOLO model
# MODEL_PATH = 'human_crowed_m_85cls.pt'
CONF = 0.25
IOU = 0.4
IMG_SIZE = 640
SHOW = True
SAVE_OUTPUT = True
OUTPUT_PATH = "save_weights/ROI_semi_1280.avi"
# --------------------------
# model = YOLO(MODEL_PATH)
# print(model.names)
# re = model.predict(source = VIDEO_PATH, imgsz = 640, conf= CONF, save = True, classes = [0])

def main() -> None:
    model = YOLO(MODEL_PATH)
    # print(model.names,'===========')
    def callback(image_slice: np.ndarray) -> sv.Detections:
        result = model(image_slice, imgsz=IMG_SIZE, conf=CONF, iou=IOU, verbose=False, classes=[80, 81, 82, 83, 84, 85], agnostic_nms=True)[0]
        return sv.Detections.from_ultralytics(result)

    slicer = sv.InferenceSlicer(callback=callback)
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)
    # frame = cv2.imread(VIDEO_PATH)
    # detections = slicer(frame)
    # labels = [
    #     f"{model.names[class_id]} {confidence:.2f}"
    #     for class_id, confidence in zip(detections.class_id, detections.confidence)
    # ]
    # annotated = box_annotator.annotate(scene=frame, detections=detections)
    # annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
    # cv2.imwrite("a.jpg", annotated)
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if SAVE_OUTPUT:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (1920, 1080))
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        count += 1
        frame = cv2.resize(frame, (1920, 1080))
        detections = slicer(frame)
        labels = [
            f"{model.names[class_id]} {confidence:.2f}"
            for class_id, confidence in zip(detections.class_id, detections.confidence)
        ]
        annotated = box_annotator.annotate(scene=frame, detections=detections)
        annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

        # if SHOW:
        #     cv2.imshow("YOLO Slicer", annotated)
        #     if cv2.waitKey(1) & 0xFF == ord("q"):
        #         break

        if writer is not None:
            writer.write(annotated)

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
