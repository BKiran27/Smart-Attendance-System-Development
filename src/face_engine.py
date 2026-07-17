import os
import urllib.request
import cv2
import numpy as np

# Model download URLs
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

class FaceEngine:
    def __init__(self):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.models_dir = os.path.join(project_root, "models")
        
        # Download models if they don't exist
        self.yunet_path, self.sface_path = self._download_models()
        
        # Initialize YuNet Detector
        # Note: input_size is a placeholder, will be set per frame
        self.detector = cv2.FaceDetectorYN.create(
            model=self.yunet_path,
            config="",
            input_size=(320, 320),
            score_threshold=0.9,
            nms_threshold=0.3,
            top_k=5000,
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU
        )
        
        # Initialize SFace Recognizer
        self.recognizer = cv2.FaceRecognizerSF.create(
            model=self.sface_path,
            config="",
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU
        )
        
        # Store current input size to avoid setting it unnecessarily
        self.current_input_size = (320, 320)

    def _download_models(self):
        os.makedirs(self.models_dir, exist_ok=True)
        yunet_path = os.path.join(self.models_dir, "face_detection_yunet_2023mar.onnx")
        sface_path = os.path.join(self.models_dir, "face_recognition_sface_2021dec.onnx")
        
        # Use a user-agent to avoid HTTP 403 Forbidden errors if github blocks raw requests
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
        urllib.request.install_opener(opener)
        
        if not os.path.exists(yunet_path):
            print(f"Downloading YuNet to {yunet_path}...")
            urllib.request.urlretrieve(YUNET_URL, yunet_path)
            print("YuNet downloaded successfully.")
            
        if not os.path.exists(sface_path):
            print(f"Downloading SFace to {sface_path}...")
            urllib.request.urlretrieve(SFACE_URL, sface_path)
            print("SFace downloaded successfully.")
            
        return yunet_path, sface_path

    def detect_faces(self, frame):
        """
        Detects faces in a frame using YuNet.
        Returns:
            faces: numpy array where each row represents a face (bounding box + landmarks + confidence),
                   or None if no faces detected.
        """
        h, w = frame.shape[:2]
        if self.current_input_size != (w, h):
            self.detector.setInputSize((w, h))
            self.current_input_size = (w, h)
            
        retval, faces = self.detector.detect(frame)
        if retval > 0 and faces is not None:
            return faces
        return None

    def extract_embedding(self, frame, face_box_landmarks):
        """
        Aligns a detected face and extracts its 128-dimensional embedding.
        Args:
            frame: Raw BGR frame.
            face_box_landmarks: A single row from the faces array returned by detect_faces.
        Returns:
            embedding: 128D numpy array of float32, or None if extraction fails.
        """
        try:
            # Align face using landmarks
            aligned_face = self.recognizer.alignCrop(frame, face_box_landmarks)
            # Extract features
            embedding = self.recognizer.feature(aligned_face)
            # Return flattened 1D array
            return embedding[0]
        except Exception as e:
            print(f"Error extracting face embedding: {e}")
            return None

    def match_face(self, query_embedding, enrolled_students, threshold=0.363):
        """
        Compares a query embedding with enrolled student embeddings.
        Args:
            query_embedding: 128-D numpy array.
            enrolled_students: List of student dicts from get_enrolled_students().
            threshold: Cosine similarity threshold (default 0.363).
        Returns:
            match: The matching student dict, or None if no match.
            score: The highest match score.
        """
        if not enrolled_students:
            return None, 0.0
            
        best_match = None
        best_score = -1.0
        
        q_feat = query_embedding.reshape(1, -1)
        
        for student in enrolled_students:
            student_embs = student['embedding'] # Shape (N, 128)
            student_max_score = -1.0
            
            # Loop over all N samples for this student
            for i in range(student_embs.shape[0]):
                sample_feat = student_embs[i].reshape(1, -1)
                score = self.recognizer.match(q_feat, sample_feat, cv2.FaceRecognizerSF_FR_COSINE)
                if score > student_max_score:
                    student_max_score = score
                    
            if student_max_score > best_score:
                best_score = student_max_score
                best_match = student
                
        if best_score >= threshold:
            return best_match, best_score
            
        return None, best_score

    def get_aligned_face(self, frame, face_box_landmarks):
        """
        Aligns and crops a face from the frame.
        Returns:
            aligned_face: BGR image array (112x112), or None if it fails.
        """
        try:
            return self.recognizer.alignCrop(frame, face_box_landmarks)
        except Exception as e:
            print(f"Error aligning face for profile picture: {e}")
            return None
