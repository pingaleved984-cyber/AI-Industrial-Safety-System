import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not open camera.")
    exit()

success, frame = camera.read()

if success:
    print("Frame captured successfully!")
    print("Frame shape:", frame.shape)
    print("Frame data type:", frame.dtype)
else:
    print("Could not capture frame.")

camera.release()