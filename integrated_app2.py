from ultralytics import YOLO
from flask import Flask, render_template, request, redirect, url_for, send_from_directory,Response,jsonify
import os
import cv2
import numpy as np
import pickle
import paddle.inference as paddle_infer
import pyttsx3
import time



app = Flask(__name__)


face_cache = {}
cache_lifetime = 5 

def clear_cache():
    """Clears faces from the cache that were detected more than 'cache_lifetime' seconds ago."""
    current_time = time.time()
    # Remove cache entries older than the specified lifetime
    keys_to_remove = [key for key, timestamp in face_cache.items() if current_time - timestamp > cache_lifetime]
    
    for key in keys_to_remove:
        del face_cache[key]



HAARCASCADE_PATH = os.path.join("models","haarcascade_frontalface_default.xml")
face_detector = cv2.CascadeClassifier(HAARCASCADE_PATH)

def preprocess_face(face_img, target_size=(112, 112)):
    # Resize to the expected input size of the model
    face_img = cv2.resize(face_img, target_size)
    # Convert from BGR to RGB
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    # Normalize pixel values to [0, 1]
    face_img = face_img.astype("float32") / 255.0
    # Change image shape from HWC to CHW
    face_img = face_img.transpose((2, 0, 1))
    # Add a batch dimension
    face_img = np.expand_dims(face_img, axis=0)
    return face_img
def get_embedding(face_input, predictor):
    input_names = predictor.get_input_names()
    input_tensor = predictor.get_input_handle(input_names[0])
    input_tensor.copy_from_cpu(face_input)
    predictor.run()
    output_names = predictor.get_output_names()
    output_tensor = predictor.get_output_handle(output_names[0])
    embedding = output_tensor.copy_to_cpu()
    return embedding

def load_predictor(model_dir="mobileface_v1.0_infer"):
    model_file = os.path.join("models",model_dir, "inference.pdmodel")
    params_file = os.path.join("models",model_dir, "inference.pdiparams")
    config = paddle_infer.Config(model_file, params_file)
    config.disable_gpu()  # Use CPU; change if you have GPU available
    predictor = paddle_infer.create_predictor(config)
    return predictor
def create_face_database(image_folder="images", pickle_file="face_database.pkl", predictor=None):
    face_db = {}
    image_folder=os.path.join("static",image_folder)
    pickle_file=os.path.join("static","pickles",pickle_file)
    for image_name in os.listdir(image_folder):
        image_path = os.path.join(image_folder, image_name)
        img = cv2.imread(image_path)
        if img is None:
            print(f"Could not read {image_name}. Skipping.")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces) == 0:
            print(f"No face detected in {image_name}. Skipping.")
            continue
        # Assume the first detected face is the target face
        (x, y, w, h) = faces[0]
        face_roi = img[y:y+h, x:x+w]
        face_preprocessed = preprocess_face(face_roi)
        embedding = get_embedding(face_preprocessed, predictor)
        # Use the filename (without extension) as the unique identifier
        name = os.path.splitext(image_name)[0]
        face_db[name] = embedding
        print(f"Processed {image_name} and added to database.")
    
    with open(pickle_file, "wb") as f:
        pickle.dump(face_db, f)
    print(f"Face database saved to {pickle_file}")



# Path to store images
IMAGE_FOLDER = 'static/images'
app.config['UPLOAD_FOLDER'] = IMAGE_FOLDER

# Ensure the folder exists
os.makedirs(IMAGE_FOLDER, exist_ok=True)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/start_recognition')
def start_recognition():
    predictor = load_predictor("mobileface_v1.0_infer")
    pkl=os.path.join("static","pickles","face_database.pkl")
    with open(pkl, "rb") as f:
        face_db = pickle.load(f)
    realtime_recognition(predictor, face_db, threshold=0.5)



    return "Face Recognition Started"

@app.route('/manage_images', methods=['GET', 'POST'])
def manage_images():
    images = os.listdir(app.config['UPLOAD_FOLDER'])

    return render_template('manage_images.html', images=images)

@app.route('/upload_image', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        return redirect(url_for('manage_images'))

    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('manage_images'))

    file.save(os.path.join(app.config['UPLOAD_FOLDER'], file.filename))
    return redirect(url_for('manage_images'))

@app.route('/delete_image/<filename>', methods=['POST'])
def delete_image(filename):
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if os.path.exists(file_path):
        os.remove(file_path)
    return redirect(url_for('manage_images'))

@app.route('/create_embeddings', methods=['POST'])
def create_embeddings():
    predictor = load_predictor("mobileface_v1.0_infer")
    create_face_database(image_folder="images", pickle_file="face_database.pkl", predictor=predictor)
    return "Embeddings created for all images!"



def cosine_similarity(emb1, emb2):
    emb1 = emb1.flatten()
    emb2 = emb2.flatten()
    dot_product = np.dot(emb1, emb2)
    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)
    return dot_product / (norm1 * norm2)

def realtime_recognition(predictor, face_db, threshold=0.5):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    engine = pyttsx3.init()  # Initialize text-to-speech engine
    engine.setProperty('rate', 150)  # Set speaking speed

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        
        for (x, y, w, h) in faces:
            face_roi = frame[y:y+h, x:x+w]
            face_preprocessed = preprocess_face(face_roi)
            embedding = get_embedding(face_preprocessed, predictor)
            
            best_score = -1
            best_name = "Unknown"
            
            for name, db_emb in face_db.items():
                sim = cosine_similarity(embedding, db_emb)
                if sim > best_score:
                    best_score = sim
                    best_name = name
            
            if best_score < threshold:
                best_name = "Unknown"
            
            # Clear old cache entries before processing the current face
            clear_cache()

            # Handle signals based on detected face and cache state
            if best_name == "Unknown":
                # If the cache contains no known faces, trigger "Unknown face detected"
                if not any(person != "Unknown" for person in face_cache.values()):
                    engine.say("Unknown face detected")
                    engine.runAndWait()
            else:
                # Handle known face detection
                if best_name not in face_cache:
                    engine.say(f"Detected {best_name}")
                    engine.runAndWait()

            # Update the cache with the new face and current timestamp
            face_cache[best_name] = time.time()

            # Draw a rectangle and label the face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            label = f"{best_name} ({best_score:.2f})"
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        cv2.imshow("Real-time Face Recognition", frame)
        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()



@app.route('/object_detection')
def object_detection():
    engine = pyttsx3.init()
    engine.setProperty("rate", 150)  # Adjust speed of speech

    # Introduction message
    intro_message = "Welcome to lightweight object detection. Starting detection now."
    engine.say(intro_message)
    engine.runAndWait()

    # Load the pre-trained YOLOv8 model
    model = YOLO("yolov8n.pt")

    # Open webcam
    cap = cv2.VideoCapture(0)

    # Store last announced object to avoid repetition
    last_announced = None
    last_announcement_time = 0
    detected_objects = set()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Perform object detection
        results = model(frame)

        detected_objects.clear()  # Reset detected objects for each frame

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box coordinates
                label = result.names[int(box.cls[0])]  # Object name
                confidence = float(box.conf[0])  # Confidence score

                detected_objects.add(label)  # Store object name

                # Draw bounding box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {confidence:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Announce detected objects (avoid repeating the same object continuously)
        current_time = time.time()
        if detected_objects and (detected_objects != last_announced or current_time - last_announcement_time > 5):
            announcement = "Detected " + ", ".join(detected_objects)
            engine.say(announcement)
            engine.runAndWait()
            last_announced = detected_objects
            last_announcement_time = current_time

        # Show the output frame
        cv2.imshow("YOLOv8 Object Detection", frame)

        # Exit on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

    # Optionally, return a response (e.g., a JSON message)
    return jsonify({"status": "Detection completed"})


if __name__ == '__main__':
    app.run(debug=True)
