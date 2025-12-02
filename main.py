import cv2
import numpy as np
import pickle
import os
from datetime import datetime, timedelta
from collections import defaultdict
import json

class AttendanceSystem:
    def __init__(self, encodings_file="face_encodings.pkl", attendance_file="attendance.json"):
        self.encodings_file = encodings_file
        self.attendance_file = attendance_file
        self.known_face_encodings = []
        self.known_face_names = []
        
        # Load DNN face detector (more accurate than Haar Cascade)
        self.detector = cv2.dnn.readNetFromCaffe(
            'deploy.prototxt',
            'res10_300x300_ssd_iter_140000.caffemodel'
        )
        
        # Load face recognition model
        self.recognizer = cv2.dnn.readNetFromTorch('openface_nn4.small2.v1.t7')
        
        self.load_encodings()
        
        # Attentiveness tracking
        self.face_tracking = defaultdict(lambda: {
            'total_frames': 0,
            'attentive_frames': 0,
            'last_seen': None,
            'first_seen': None,
            'marked_present': False
        })
        
        # Settings
        self.attentiveness_threshold = 0.7  # 70% attentiveness required
        self.presence_threshold = 10  # frames before marking present
        
    def load_encodings(self):
        """Load known face encodings from file"""
        if os.path.exists(self.encodings_file):
            with open(self.encodings_file, 'rb') as f:
                data = pickle.load(f)
                self.known_face_encodings = data['encodings']
                self.known_face_names = data['names']
            print(f"Loaded {len(self.known_face_names)} known faces")
        else:
            print("No existing encodings found. Start by registering faces.")
    
    def save_encodings(self):
        """Save face encodings to file"""
        data = {
            'encodings': self.known_face_encodings,
            'names': self.known_face_names
        }
        with open(self.encodings_file, 'wb') as f:
            pickle.dump(data, f)
        print(f"Saved encodings for {len(self.known_face_names)} faces")
    
    def compute_face_encoding(self, face_img):
        """Compute deep learning-based face encoding"""
        # Prepare the face for the model (96x96 input size)
        blob = cv2.dnn.blobFromImage(face_img, 1.0/255, (96, 96), (0, 0, 0), swapRB=True, crop=False)
        self.recognizer.setInput(blob)
        encoding = self.recognizer.forward()
        return encoding.flatten()
    
    def compare_faces(self, encoding1, encoding2, threshold=0.6):
        """Compare two face encodings using Euclidean distance"""
        # Calculate Euclidean distance
        distance = np.linalg.norm(encoding1 - encoding2)
        # Lower distance means more similar (convert to similarity score)
        similarity = 1 / (1 + distance)
        return similarity > threshold, similarity
    
    def detect_faces_dnn(self, frame):
        """Detect faces using DNN detector"""
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
        self.detector.setInput(blob)
        detections = self.detector.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.5:  # Confidence threshold
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")
                # Ensure coordinates are within frame bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 and y2 > y1:
                    faces.append((x1, y1, x2-x1, y2-y1))
        return faces
    
    def register_face(self, frame, name):
        """Register a new face from the current frame"""
        faces = self.detect_faces_dnn(frame)
        
        if len(faces) == 0:
            print("No face detected!")
            return False
        
        if len(faces) > 1:
            print("Multiple faces detected! Please ensure only one person is visible.")
            return False
        
        # Extract face ROI and compute encoding
        x, y, w, h = faces[0]
        face_roi = frame[y:y+h, x:x+w]
        
        if face_roi.size == 0:
            print("Invalid face region!")
            return False
            
        encoding = self.compute_face_encoding(face_roi)
        
        # Check if face already exists with stricter threshold
        for known_encoding, known_name in zip(self.known_face_encodings, self.known_face_names):
            is_match, similarity = self.compare_faces(encoding, known_encoding, threshold=0.7)
            if is_match:
                print(f"Face already registered as {known_name} (similarity: {similarity:.2f})")
                return False
        
        self.known_face_encodings.append(encoding)
        self.known_face_names.append(name)
        self.save_encodings()
        
        print(f"Successfully registered {name}")
        return True
    
    def check_attentiveness(self, face_location, frame_shape):
        """
        Check if person is attentive based on face size and position
        Face should be visible and reasonably sized (person is looking at screen)
        """
        top, right, bottom, left = face_location
        face_height = bottom - top
        face_width = right - left
        frame_height, frame_width = frame_shape[:2]
        
        # Face should be at least 10% of frame height (not too far)
        # and not more than 80% (not too close/weird angle)
        size_ratio = face_height / frame_height
        is_good_size = 0.1 < size_ratio < 0.8
        
        # Face should be roughly in the upper 2/3 of frame (person sitting upright)
        face_center_y = (top + bottom) / 2
        is_good_position = face_center_y < frame_height * 0.67
        
        return is_good_size and is_good_position
    
    def mark_attendance(self, name):
        """Mark attendance in the attendance file"""
        today = datetime.now().strftime("%Y-%m-%d")
        time_now = datetime.now().strftime("%H:%M:%S")
        
        # Load existing attendance
        attendance_data = {}
        if os.path.exists(self.attendance_file):
            with open(self.attendance_file, 'r') as f:
                attendance_data = json.load(f)
        
        # Create date entry if not exists
        if today not in attendance_data:
            attendance_data[today] = {}
        
        # Mark attendance if not already marked
        if name not in attendance_data[today]:
            attendance_data[today][name] = {
                'time_in': time_now,
                'status': 'present'
            }
            
            # Save to file
            with open(self.attendance_file, 'w') as f:
                json.dump(attendance_data, f, indent=4)
            
            print(f"✓ Marked {name} present at {time_now}")
            return True
        return False
    
    def process_frame(self, frame):
        """Process a frame for face recognition and attentiveness tracking"""
        # Detect faces using DNN
        faces = self.detect_faces_dnn(frame)
        
        for (x, y, w, h) in faces:
            name = "Unknown"
            best_similarity = 0
            
            # Try to recognize face if we have known faces
            if len(self.known_face_encodings) > 0:
                face_roi = frame[y:y+h, x:x+w]
                
                if face_roi.size == 0:
                    continue
                    
                current_encoding = self.compute_face_encoding(face_roi)
                
                # Compare with all known faces
                for idx, known_encoding in enumerate(self.known_face_encodings):
                    is_match, similarity = self.compare_faces(current_encoding, known_encoding, threshold=0.6)
                    if is_match and similarity > best_similarity:
                        best_similarity = similarity
                        name = self.known_face_names[idx]
            
            # Track attentiveness for known faces
            if name != "Unknown":
                is_attentive = self.check_attentiveness((y, x+w, y+h, x), frame.shape)
                
                # Update tracking
                self.face_tracking[name]['total_frames'] += 1
                if is_attentive:
                    self.face_tracking[name]['attentive_frames'] += 1
                
                self.face_tracking[name]['last_seen'] = datetime.now()
                
                if self.face_tracking[name]['first_seen'] is None:
                    self.face_tracking[name]['first_seen'] = datetime.now()
                
                # Mark present after threshold
                if (self.face_tracking[name]['total_frames'] >= self.presence_threshold and 
                    not self.face_tracking[name]['marked_present']):
                    if self.mark_attendance(name):
                        self.face_tracking[name]['marked_present'] = True
            
            # Draw box
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Draw label
            cv2.rectangle(frame, (x, y+h - 35), (x+w, y+h), color, cv2.FILLED)
            
            # Calculate attentiveness
            if name != "Unknown" and self.face_tracking[name]['total_frames'] > 0:
                attentiveness = (self.face_tracking[name]['attentive_frames'] / 
                               self.face_tracking[name]['total_frames'] * 100)
                label = f"{name} ({attentiveness:.0f}%)"
            else:
                label = name
            
            cv2.putText(frame, label, (x + 6, y+h - 6), 
                       cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        
        return frame
    
    def get_statistics(self):
        """Get attendance and attentiveness statistics"""
        stats = {}
        for name, data in self.face_tracking.items():
            if data['total_frames'] > 0:
                attentiveness = (data['attentive_frames'] / data['total_frames'] * 100)
                stats[name] = {
                    'attentiveness': f"{attentiveness:.1f}%",
                    'present': data['marked_present'],
                    'total_frames': data['total_frames']
                }
        return stats


def main():
    url = "http://192.168.100.2:8080/video"
    cap = cv2.VideoCapture(url)
    
    if not cap.isOpened():
        print(f"Error: Cannot open video stream at {url}")
        print("Check if:")
        print("1. The IP camera app is running")
        print("2. The device is on the same network")
        print("3. The IP address and port are correct")
        exit()
    
    print("Connection successful! Starting video feed...")
    print("\nControls:")
    print("  R - Register new face")
    print("  S - Show statistics")
    print("  ESC - Exit")
    print("\n")
    
    system = AttendanceSystem()
    registration_mode = False
    
    while True:
        ret, frame = cap.read()
        
        if not ret or frame is None:
            print("Failed to grab frame")
            break
        
        # Resize for display
        frame = cv2.resize(frame, (1280, 720))
        
        if registration_mode:
            # Show registration instructions
            cv2.putText(frame, "REGISTRATION MODE", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(frame, "Press SPACE to capture, ESC to cancel", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Classroom Attendance System", frame)
            
            key = cv2.waitKey(1)
            if key == 32:  # Space bar
                name = input("Enter student name: ")
                if system.register_face(frame, name):
                    print("Registration successful!")
                registration_mode = False
            elif key == 27:  # ESC
                registration_mode = False
                print("Registration cancelled")
        else:
            # Normal processing mode
            frame = system.process_frame(frame)
            
            # Display info
            cv2.putText(frame, f"Known Faces: {len(system.known_face_names)}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "Press R to register, S for stats, ESC to exit", (10, 690), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow("Classroom Attendance System", frame)
            
            key = cv2.waitKey(1)
            if key == 27:  # ESC
                break
            elif key == ord('r') or key == ord('R'):
                registration_mode = True
            elif key == ord('s') or key == ord('S'):
                print("\n=== Current Statistics ===")
                stats = system.get_statistics()
                if stats:
                    for name, data in stats.items():
                        status = "✓ Present" if data['present'] else "- Not marked"
                        print(f"{name}: {data['attentiveness']} attentive | {status}")
                else:
                    print("No data yet")
                print("=" * 30 + "\n")
    
    # Print final statistics
    print("\n=== Final Statistics ===")
    stats = system.get_statistics()
    if stats:
        for name, data in stats.items():
            status = "✓ Present" if data['present'] else "- Not marked"
            print(f"{name}: {data['attentiveness']} attentive | {status}")
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
