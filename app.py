import face_recognition

# Load the images
image_tharu = face_recognition.load_image_file(r"C:\Face Recognition\tharu photo.jpg")
image_tharuni = face_recognition.load_image_file(r"C:\Face Recognition\THARUNI PHOTO.jpg")
image_neha = face_recognition.load_image_file(r"C:\Face Recognition\NEHA PHOTO.jpg")

# Get the face encodings
encoding_tharu = face_recognition.face_encodings(image_tharu)[0]
encoding_tharuni = face_recognition.face_encodings(image_tharuni)[0]
encoding_neha = face_recognition.face_encodings(image_neha)[0]

# Compare faces
result1 = face_recognition.compare_faces([encoding_tharu], encoding_tharuni)
result2 = face_recognition.compare_faces([encoding_tharu], encoding_neha)

# Print results
print("✅ Comparing THARU vs THARUNI:", "Match ✅" if result1[0] else "No Match ❌")
print("✅ Comparing THARU vs NEHA:", "Match ✅" if result2[0] else "No Match ❌")
