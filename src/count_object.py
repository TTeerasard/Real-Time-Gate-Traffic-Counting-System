import cv2
from ultralytics import solutions


cap = cv2.VideoCapture(r"D:\footage\cam\G2.mp4")
w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))

region_points = [(200, 240), (500, 240), (1400, 500), (260, 700)]

counter = solutions.ObjectCounter(
    show=False,
    region=region_points,
    model=r"D:\project\yolo\model.pt",
    classes=[0, 1]
)

while cap.isOpened():
    success, im0 = cap.read()
    if not success:
        print("ERROR")
        break
    im0 = counter.count(im0)


    cv2.imshow("Real-Time Object Counting", im0)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
