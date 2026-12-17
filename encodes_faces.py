import face_recognition
import os
import pickle

path = "image"

known_encodings = []
known_names = []

for file in os.listdir(path):

    img_path = os.path.join(path, file)

    if file.lower().endswith((".jpg", ".jpeg", ".png")):

        image = face_recognition.load_image_file(img_path)

        encodings = face_recognition.face_encodings(image)

        if len(encodings) > 0:
            known_encodings.append(encodings[0])

            name = os.path.splitext(file)[0]
            known_names.append(name)

data = {
    "encodings": known_encodings,
    "names": known_names
}

with open("encodings.pickle", "wb") as f:
    pickle.dump(data, f)

print("Face Encoding Completed!")
print("Names:", known_names)
print("Total faces:", len(known_encodings))