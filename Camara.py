import cv2
from ultralytics import YOLO

model = YOLO("best.pt")

cap = cv2.VideoCapture(0)  # 0 = cámara principal

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1) # Voltear la imagen horizontalmente   
    # Detectar objetos en el frame
    results = model(frame)

    # Mostrar el frame con las detecciones
    annotated_frame = results[0].plot()

    cv2.imshow("YOLOv8 - Detección en tiempo real", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27: #detener con tecla Esc
        break

cap.release()
cv2.destroyAllWindows()
