import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # try CAP_DSHOW on Windows
if not cap.isOpened():
    print("❌ Camera failed to open")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to read frame")
        break
    cv2.imshow("Camera Test", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
