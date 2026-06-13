import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

cap = cv2.VideoCapture(0)

canvas = None
prev_x, prev_y = 0, 0

while True:
    success, img = cap.read()

    img = cv2.flip(img, 1)

    if canvas is None:
        canvas = np.full_like(img, (0, 0, 0))

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    if result.multi_hand_landmarks:

        for hand_landmarks in result.multi_hand_landmarks:

            h, w, c = img.shape

            x = int(hand_landmarks.landmark[8].x * w)
            y = int(hand_landmarks.landmark[8].y * h)

            cv2.circle(img, (x, y), 10, (0, 0, 255), -1)

            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = x, y

            cv2.line(canvas, (prev_x, prev_y), (x, y), (0, 0, 120), 5)

            prev_x, prev_y = x, y

    else:
        prev_x, prev_y = 0, 0

    final = cv2.addWeighted(img, 0.4, canvas, 1, 0)

    cv2.imshow("Air Drawing", final)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()