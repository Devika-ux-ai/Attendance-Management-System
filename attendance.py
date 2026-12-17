
import cv2
import face_recognition
import pickle
import pandas as pd
import os
from datetime import datetime

# Load encoded faces
with open("encodings.pickle", "rb") as f:
    data = pickle.load(f)

# Attendance file
file = "attendance.csv"

if not os.path.exists(file):
    df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df.to_csv(file, index=False)

# Start camera
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Resize frame
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

    rgb_frame = cv2.cvtColor(
        small_frame, cv2.COLOR_BGR2RGB
    )

    # Detect faces
    locations = face_recognition.face_locations(rgb_frame)
    encodings = face_recognition.face_encodings(
        rgb_frame, locations
    )

    for encoding, location in zip(encodings, locations):

        matches = face_recognition.compare_faces(
            data["encodings"], encoding, tolerance=0.5
        )

        name = "Unknown"

        distances = face_recognition.face_distance(
            data["encodings"], encoding
        )

        if len(distances) > 0:
            best_match = distances.argmin()

            if matches[best_match]:
                name = data["names"][best_match]

        # Attendance for registered employees only
        if name != "Unknown":

            now = datetime.now()
            date = now.strftime("%Y-%m-%d")
            time = now.strftime("%H:%M:%S")

            df = pd.read_csv(file)

            already_marked = (
                (df["Name"] == name) &
                (df["Date"] == date)
            ).any()

            if not already_marked:

                new_row = pd.DataFrame([{
                    "Name": name,
                    "Date": date,
                    "Time": time
                }])

                df = pd.concat(
                    [df, new_row],
                    ignore_index=True
                )

                df.to_csv(file, index=False)

                print(name, "Attendance Marked")

        # Draw rectangle
        top, right, bottom, left = location

        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            color,
            2
        )

        cv2.putText(
            frame,
            name,
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow("Employee Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()   