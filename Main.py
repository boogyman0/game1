import cv2
import mediapipe as mp
import socket

# --- ตั้งค่า UDP ---
# Port 5052 สำหรับส่ง "ข้อมูลตำแหน่ง"
UDP_IP_POS = "127.0.0.1"
UDP_PORT_POS = 5052
sock_pos = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
serverAddressPort_pos = (UDP_IP_POS, UDP_PORT_POS)

# Port 5053 สำหรับส่ง "ข้อมูลวิดีโอ" (Port ใหม่)
UDP_IP_IMG = "127.0.0.1"
UDP_PORT_IMG = 5053
sock_img = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
serverAddressPort_img = (UDP_IP_IMG, UDP_PORT_IMG)


# --- ตั้งค่า MediaPipe และกล้อง (เหมือนเดิม) ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 400
cap = cv2.VideoCapture(0)
cap.set(3, CAMERA_WIDTH)
cap.set(4, CAMERA_HEIGHT)

print(f"🚀 เริ่มส่งข้อมูลตำแหน่งไปที่ Port {UDP_PORT_POS}")
print(f"🎬 เริ่มสตรีมวิดีโอไปที่ Port {UDP_PORT_IMG}")


while True:
    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    all_hands_data = []
    if results.multi_hand_landmarks:
        for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            hand_label = results.multi_handedness[hand_idx].classification[0].label
            index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            cx = int(index_finger_tip.x * CAMERA_WIDTH)
            cy = int(index_finger_tip.y * CAMERA_HEIGHT)
            hand_data = f"{hand_label}:{cx},{cy}"
            all_hands_data.append(hand_data)
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            cv2.putText(img, hand_label, (cx - 30, cy - 20), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)

    # --- ส่งข้อมูลตำแหน่ง (เหมือนเดิม) ---
    if all_hands_data:
        final_data_string = ";".join(all_hands_data)
        sock_pos.sendto(str.encode(final_data_string), serverAddressPort_pos)

    # --- ส่วนใหม่: ส่งข้อมูลวิดีโอ ---
    # 1. บีบอัดภาพปัจจุบันให้เป็น .jpg
    # สามารถปรับค่า quality (0-100) เพื่อลดขนาดข้อมูลได้ถ้าเน็ตเวิร์คช้า
    _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 50])

    # 2. ส่งข้อมูลภาพผ่าน UDP
    # UDP มีขนาด packet limit (~65k bytes), jpg ที่บีบอัดแล้วมักจะมีขนาดเล็กพอ
    sock_img.sendto(buffer, serverAddressPort_img)
    print(all_hands_data)

    # เราไม่จำเป็นต้องใช้ cv2.imshow() แล้ว เพราะจะไปดูภาพใน Unity แทน
    # cv2.imshow("Sender", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()