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
        # Handle case where encoding2 is a list of encodings (multi-sample)
        if isinstance(encoding2, list):
            # Compare against all samples and take the best match
            best_similarity = 0
            for sample in encoding2:
                distance = np.linalg.norm(encoding1 - sample)
                similarity = 1 / (1 + distance)
                if similarity > best_similarity:
                    best_similarity = similarity
            return best_similarity > threshold, best_similarity
        else:
            # Single encoding comparison
            distance = np.linalg.norm(encoding1 - encoding2)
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
                    faces.append((x1, y1, x2-x1, y2-y1, confidence))
        return faces
    
    def draw_sci_fi_box(self, frame, x, y, w, h, progress, color=(0, 255, 255)):
        """Draw sci-fi style scanning box with animated elements"""
        # Corner length
        corner_len = 30
        thickness = 3
        
        # Draw corner brackets
        # Top-left
        cv2.line(frame, (x, y), (x + corner_len, y), color, thickness)
        cv2.line(frame, (x, y), (x, y + corner_len), color, thickness)
        
        # Top-right
        cv2.line(frame, (x + w, y), (x + w - corner_len, y), color, thickness)
        cv2.line(frame, (x + w, y), (x + w, y + corner_len), color, thickness)
        
        # Bottom-left
        cv2.line(frame, (x, y + h), (x + corner_len, y + h), color, thickness)
        cv2.line(frame, (x, y + h), (x, y + h - corner_len), color, thickness)
        
        # Bottom-right
        cv2.line(frame, (x + w, y + h), (x + w - corner_len, y + h), color, thickness)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_len), color, thickness)
        
        # Scanning line animation
        scan_y = int(y + (h * progress))
        cv2.line(frame, (x, scan_y), (x + w, scan_y), color, 2)
        
        # Add glow effect
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
        cv2.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)
        
        # Hexagon pattern on corners
        for corner_x, corner_y in [(x, y), (x+w, y), (x, y+h), (x+w, y+h)]:
            cv2.circle(frame, (corner_x, corner_y), 5, color, -1)
    
    def draw_sci_fi_text(self, frame, text, position, font_scale=0.8, color=(0, 255, 255), glow=True):
        """Draw text with sci-fi glow effect"""
        font = cv2.FONT_HERSHEY_DUPLEX
        thickness = 2
        
        if glow:
            # Draw glow
            for offset in range(3, 0, -1):
                glow_color = tuple([int(c * 0.3) for c in color])
                cv2.putText(frame, text, position, font, font_scale, glow_color, thickness + offset)
        
        # Draw main text
        cv2.putText(frame, text, position, font, font_scale, color, thickness)
    
    def register_face_multi_frame(self, cap, name, num_frames=30):
        """Register a face by capturing multiple frames with sci-fi animation"""
        encodings = []
        frames_captured = 0
        scan_stage = 0
        
        print(f"\n{'='*60}")
        print(f"  BIOMETRIC REGISTRATION PROTOCOL INITIATED")
        print(f"  Subject: {name.upper()}")
        print(f"  Required samples: {num_frames}")
        print(f"{'='*60}\n")
        print("Instructions:")
        print("  - Keep your face centered in the frame")
        print("  - Slowly turn your head left and right")
        print("  - Maintain different expressions")
        print("  - Press ESC to cancel\n")
        
        stage_messages = [
            "INITIALIZING BIOMETRIC SCAN...",
            "ANALYZING FACIAL STRUCTURE...",
            "MAPPING FEATURE POINTS...",
            "CAPTURING NEURAL SIGNATURE...",
            "FINALIZING BIOMETRIC PROFILE..."
        ]
        
        while frames_captured < num_frames:
            ret, frame = cap.read()
            if not ret:
                print("Failed to capture frame")
                return False
            
            frame = cv2.resize(frame, (1280, 720))
            display_frame = frame.copy()
            
            # Detect faces
            faces = self.detect_faces_dnn(frame)
            
            if len(faces) == 0:
                self.draw_sci_fi_text(display_frame, "[!] NO SUBJECT DETECTED", (50, 100), 1.2, (0, 0, 255))
                self.draw_sci_fi_text(display_frame, "Position face within scanning area", (50, 150), 0.7, (100, 100, 255))
            elif len(faces) > 1:
                self.draw_sci_fi_text(display_frame, "[!] MULTIPLE SUBJECTS DETECTED", (50, 100), 1.2, (0, 165, 255))
                self.draw_sci_fi_text(display_frame, "Ensure only one person is visible", (50, 150), 0.7, (100, 200, 255))
            else:
                x, y, w, h, confidence = faces[0]
                
                # Calculate progress
                progress = frames_captured / num_frames
                
                # Update stage message
                scan_stage = int(progress * len(stage_messages))
                if scan_stage >= len(stage_messages):
                    scan_stage = len(stage_messages) - 1
                
                # Draw sci-fi scanning box
                self.draw_sci_fi_box(display_frame, x, y, w, h, progress, (0, 255, 255))
                
                # Extract and encode face
                face_roi = frame[y:y+h, x:x+w]
                if face_roi.size > 0:
                    encoding = self.compute_face_encoding(face_roi)
                    encodings.append(encoding)
                    frames_captured += 1
                
                # Display status
                self.draw_sci_fi_text(display_frame, stage_messages[scan_stage], (50, 100), 1.0, (0, 255, 255))
                
                # Progress bar
                bar_width = 600
                bar_height = 30
                bar_x, bar_y = 50, 650
                
                # Bar background
                cv2.rectangle(display_frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
                cv2.rectangle(display_frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (0, 255, 255), 2)
                
                # Progress fill with gradient effect
                progress_width = int(bar_width * progress)
                if progress_width > 0:
                    cv2.rectangle(display_frame, (bar_x, bar_y), (bar_x + progress_width, bar_y + bar_height), (0, 255, 255), -1)
                
                # Progress text
                progress_text = f"{int(progress * 100)}% [{frames_captured}/{num_frames}]"
                self.draw_sci_fi_text(display_frame, progress_text, (bar_x + bar_width + 20, bar_y + 22), 0.7, (0, 255, 255))
                
                # Confidence indicator
                conf_text = f"CONFIDENCE: {confidence:.2%}"
                self.draw_sci_fi_text(display_frame, conf_text, (x, y - 10), 0.6, (0, 255, 0))
                
                # Subject info
                self.draw_sci_fi_text(display_frame, f"SUBJECT: {name.upper()}", (50, 50), 0.8, (0, 255, 255))
            
            # Display frame
            cv2.imshow("Classroom Attendance System", display_frame)
            
            key = cv2.waitKey(1)
            if key == 27:  # ESC
                print("\n[!] Registration cancelled by user")
                return False
        
        # Registration complete animation
        print("\n[✓] Registration sequence complete - displaying confirmation...")
        animation_frames = 0
        while True:
            ret, frame = cap.read()
            if ret:
                frame = cv2.resize(frame, (1280, 720))
                display_frame = frame.copy()
                
                # Add dark overlay for better contrast
                overlay = display_frame.copy()
                cv2.rectangle(overlay, (0, 0), (1280, 720), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.6, display_frame, 0.4, 0, display_frame)
                
                # Animated grid background
                grid_color = (0, 80, 80)
                for i in range(0, 1280, 40):
                    alpha = 0.3 + 0.2 * np.sin(animation_frames * 0.1 + i * 0.01)
                    color = tuple([int(c * alpha) for c in grid_color])
                    cv2.line(display_frame, (i, 0), (i, 720), color, 1)
                for i in range(0, 720, 40):
                    alpha = 0.3 + 0.2 * np.sin(animation_frames * 0.1 + i * 0.01)
                    color = tuple([int(c * alpha) for c in grid_color])
                    cv2.line(display_frame, (0, i), (1280, i), color, 1)
                
                # Rotating hexagon in background
                center = (640, 200)
                radius = 80 + 10 * np.sin(animation_frames * 0.1)
                hex_points = []
                for i in range(6):
                    angle = (animation_frames * 0.02 + i * 60) * np.pi / 180
                    x = int(center[0] + radius * np.cos(angle))
                    y = int(center[1] + radius * np.sin(angle))
                    hex_points.append([x, y])
                hex_points = np.array(hex_points, np.int32)
                cv2.polylines(display_frame, [hex_points], True, (0, 255, 255), 2)
                
                # Inner rotating circle
                inner_radius = 50 - 5 * np.sin(animation_frames * 0.15)
                cv2.circle(display_frame, center, int(inner_radius), (0, 200, 200), 2)
                
                # Pulsing success circle
                pulse = 0.5 + 0.5 * np.sin(animation_frames * 0.2)
                success_color = tuple([int(c * pulse) for c in (0, 255, 0)])
                cv2.circle(display_frame, center, int(30 + 5 * pulse), success_color, 3)
                
                # Checkmark in center
                check_color = (0, int(255 * pulse), 0)
                cv2.line(display_frame, (615, 200), (630, 215), check_color, 5)
                cv2.line(display_frame, (630, 215), (665, 180), check_color, 5)
                
                # Main title with glow
                title_alpha = 0.7 + 0.3 * np.sin(animation_frames * 0.25)
                title_color = tuple([int(c * title_alpha) for c in (0, 255, 255)])
                
                # Draw decorative lines
                line_y = 300
                for offset in range(3):
                    line_alpha = 0.3 + 0.2 * offset
                    line_color = tuple([int(c * line_alpha) for c in (0, 255, 255)])
                    cv2.line(display_frame, (100, line_y - offset), (1180, line_y - offset), line_color, 1)
                    cv2.line(display_frame, (100, line_y + 100 + offset), (1180, line_y + 100 + offset), line_color, 1)
                
                # Main success message
                self.draw_sci_fi_text(display_frame, "BIOMETRIC REGISTRATION", (320, 330), 1.3, title_color)
                self.draw_sci_fi_text(display_frame, "--- COMPLETE ---", (450, 375), 1.1, (0, 255, 0))
                
                # Subject info box
                box_alpha = 0.5 + 0.2 * np.sin(animation_frames * 0.15)
                box_color = tuple([int(c * box_alpha) for c in (0, 200, 200)])
                cv2.rectangle(display_frame, (200, 430), (1080, 520), box_color, 2)
                cv2.line(display_frame, (200, 455), (1080, 455), box_color, 1)
                
                self.draw_sci_fi_text(display_frame, "SUBJECT IDENTIFICATION", (210, 450), 0.7, (0, 255, 255))
                self.draw_sci_fi_text(display_frame, f"NAME: {name.upper()}", (220, 485), 0.9, (255, 255, 255))
                self.draw_sci_fi_text(display_frame, f"SAMPLES: {len(encodings)} FRAMES", (220, 510), 0.7, (200, 200, 200))
                
                # Status indicators with animated bars
                indicators = [
                    ("FACIAL STRUCTURE", "MAPPED", 100),
                    ("BIOMETRIC DATA", "STORED", 100),
                    ("NEURAL PROFILE", "ACTIVE", 100),
                    ("RECOGNITION", "ENABLED", 100)
                ]
                
                start_y = 550
                for idx, (label, status, percent) in enumerate(indicators):
                    y_pos = start_y + (idx * 35)
                    
                    # Animated appearance
                    if animation_frames > idx * 3:
                        # Label
                        self.draw_sci_fi_text(display_frame, label, (220, y_pos), 0.6, (100, 200, 200))
                        
                        # Progress bar
                        bar_x = 500
                        bar_width = 400
                        bar_height = 15
                        cv2.rectangle(display_frame, (bar_x, y_pos - 15), (bar_x + bar_width, y_pos), (50, 50, 50), -1)
                        cv2.rectangle(display_frame, (bar_x, y_pos - 15), (bar_x + bar_width, y_pos), (0, 200, 200), 1)
                        
                        # Filled portion with gradient
                        fill_width = int(bar_width * (percent / 100))
                        if fill_width > 0:
                            cv2.rectangle(display_frame, (bar_x, y_pos - 15), (bar_x + fill_width, y_pos), (0, 255, 0), -1)
                            # Add glow effect
                            glow_overlay = display_frame.copy()
                            cv2.rectangle(glow_overlay, (bar_x, y_pos - 15), (bar_x + fill_width, y_pos), (0, 255, 200), -1)
                            cv2.addWeighted(glow_overlay, 0.3, display_frame, 0.7, 0, display_frame)
                        
                        # Status text
                        self.draw_sci_fi_text(display_frame, status, (920, y_pos - 3), 0.6, (0, 255, 0))
                
                # Animated corner decorations
                corner_size = 30
                corner_offset = 20
                corner_color = tuple([int(c * (0.5 + 0.5 * np.sin(animation_frames * 0.3))) for c in (0, 255, 255)])
                
                corners = [
                    (corner_offset, corner_offset),  # Top-left
                    (1280 - corner_offset, corner_offset),  # Top-right
                    (corner_offset, 720 - corner_offset),  # Bottom-left
                    (1280 - corner_offset, 720 - corner_offset)  # Bottom-right
                ]
                
                for x, y in corners:
                    if x < 640:  # Left side
                        cv2.line(display_frame, (x, y), (x + corner_size, y), corner_color, 3)
                    else:  # Right side
                        cv2.line(display_frame, (x, y), (x - corner_size, y), corner_color, 3)
                    
                    if y < 360:  # Top
                        cv2.line(display_frame, (x, y), (x, y + corner_size), corner_color, 3)
                    else:  # Bottom
                        cv2.line(display_frame, (x, y), (x, y - corner_size), corner_color, 3)
                
                # Scanning line effect
                scan_y = int((animation_frames * 8) % 720)
                scan_alpha = 0.5 - abs(scan_y - 360) / 720
                if scan_alpha > 0:
                    scan_color = tuple([int(c * scan_alpha) for c in (0, 255, 255)])
                    cv2.line(display_frame, (0, scan_y), (1280, scan_y), scan_color, 2)
                
                # Pulsing "Press any key" with animated arrows
                press_alpha = 0.4 + 0.6 * abs(np.sin(animation_frames * 0.25))
                press_color = tuple([int(c * press_alpha) for c in (0, 255, 255)])
                
                # Animated arrows
                arrow_offset = int(10 * np.sin(animation_frames * 0.2))
                self.draw_sci_fi_text(display_frame, ">>>", (250 - arrow_offset, 680), 0.9, press_color)
                self.draw_sci_fi_text(display_frame, "PRESS ANY KEY TO CONTINUE", (350, 680), 0.9, press_color)
                self.draw_sci_fi_text(display_frame, "<<<", (950 + arrow_offset, 680), 0.9, press_color)
                
                cv2.imshow("Classroom Attendance System", display_frame)
                animation_frames += 1
                
                # Wait for any key press
                if cv2.waitKey(50) != -1:
                    break
            else:
                break
        
        # Average the encodings for robust representation
        if len(encodings) > 0:
            avg_encoding = np.mean(encodings, axis=0)
            
            # Check if face already exists
            for known_encoding, known_name in zip(self.known_face_encodings, self.known_face_names):
                is_match, similarity = self.compare_faces(avg_encoding, known_encoding, threshold=0.7)
                if is_match:
                    print(f"\n[!] Subject already registered as '{known_name}' (similarity: {similarity:.2%})")
                    return False
            
            # Store all individual encodings for better matching
            self.known_face_encodings.append(encodings)  # Store all samples
            self.known_face_names.append(name)
            self.save_encodings()
            
            print(f"\n{'='*60}")
            print(f"  ✓ BIOMETRIC PROFILE CREATED")
            print(f"  Subject: {name.upper()}")
            print(f"  Samples stored: {len(encodings)}")
            print(f"  Status: ACTIVE")
            print(f"{'='*60}\n")
            return True
        
        return False
    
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
        
        for face_data in faces:
            if len(face_data) == 5:
                x, y, w, h, confidence = face_data
            else:
                x, y, w, h = face_data
                confidence = 1.0
                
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
                    is_match, similarity = self.compare_faces(current_encoding, known_encoding, threshold=0.55)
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
    
    def list_registered_faces(self):
        """List all registered faces"""
        if len(self.known_face_names) == 0:
            print("\n[!] No registered faces found\n")
            return
        
        print(f"\n{'='*60}")
        print(f"  REGISTERED BIOMETRIC PROFILES")
        print(f"{'='*60}")
        for idx, name in enumerate(self.known_face_names, 1):
            num_samples = len(self.known_face_encodings[idx-1]) if isinstance(self.known_face_encodings[idx-1], list) else 1
            print(f"  [{idx}] {name} ({num_samples} samples)")
        print(f"{'='*60}\n")
    
    def delete_face(self, identifier):
        """Delete a registered face by name or index"""
        index_to_delete = None
        
        # Check if identifier is a number (index)
        if isinstance(identifier, str) and identifier.isdigit():
            idx = int(identifier) - 1
            if 0 <= idx < len(self.known_face_names):
                index_to_delete = idx
        else:
            # Search by name
            for idx, name in enumerate(self.known_face_names):
                if name.lower() == identifier.lower():
                    index_to_delete = idx
                    break
        
        if index_to_delete is not None:
            deleted_name = self.known_face_names[index_to_delete]
            del self.known_face_names[index_to_delete]
            del self.known_face_encodings[index_to_delete]
            
            # Remove from tracking
            if deleted_name in self.face_tracking:
                del self.face_tracking[deleted_name]
            
            self.save_encodings()
            print(f"\n[✓] Deleted biometric profile: '{deleted_name}'\n")
            return True
        else:
            print(f"\n[!] Profile not found: '{identifier}'\n")
            return False
    
    def rename_face(self, identifier, new_name):
        """Rename a registered face"""
        index_to_rename = None
        
        # Check if identifier is a number (index)
        if isinstance(identifier, str) and identifier.isdigit():
            idx = int(identifier) - 1
            if 0 <= idx < len(self.known_face_names):
                index_to_rename = idx
        else:
            # Search by name
            for idx, name in enumerate(self.known_face_names):
                if name.lower() == identifier.lower():
                    index_to_rename = idx
                    break
        
        if index_to_rename is not None:
            old_name = self.known_face_names[index_to_rename]
            self.known_face_names[index_to_rename] = new_name
            
            # Update tracking
            if old_name in self.face_tracking:
                self.face_tracking[new_name] = self.face_tracking.pop(old_name)
            
            self.save_encodings()
            print(f"\n[✓] Renamed '{old_name}' to '{new_name}'\n")
            return True
        else:
            print(f"\n[!] Profile not found: '{identifier}'\n")
            return False
    
    def delete_all_faces(self):
        """Delete all registered faces"""
        count = len(self.known_face_names)
        self.known_face_names = []
        self.known_face_encodings = []
        self.face_tracking.clear()
        self.save_encodings()
        print(f"\n[✓] Deleted all {count} biometric profiles\n")
    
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


def show_management_menu(system):
    """Show face management menu with sci-fi styling"""
    while True:
        print(f"\n{'='*60}")
        print(f"  BIOMETRIC PROFILE MANAGEMENT SYSTEM")
        print(f"{'='*60}")
        print("  [1] List all registered profiles")
        print("  [2] Delete a profile")
        print("  [3] Rename a profile")
        print("  [4] Delete ALL profiles")
        print("  [5] View attendance records")
        print("  [0] Return to main system")
        print(f"{'='*60}")
        
        choice = input("\nSelect option: ").strip()
        
        if choice == '1':
            system.list_registered_faces()
            input("Press Enter to continue...")
            
        elif choice == '2':
            system.list_registered_faces()
            if len(system.known_face_names) > 0:
                identifier = input("Enter name or number to delete: ").strip()
                if identifier:
                    confirm = input(f"Confirm deletion? (yes/no): ").strip().lower()
                    if confirm in ['yes', 'y']:
                        system.delete_face(identifier)
                    else:
                        print("\n[!] Deletion cancelled\n")
            input("Press Enter to continue...")
            
        elif choice == '3':
            system.list_registered_faces()
            if len(system.known_face_names) > 0:
                identifier = input("Enter name or number to rename: ").strip()
                if identifier:
                    new_name = input("Enter new name: ").strip()
                    if new_name:
                        system.rename_face(identifier, new_name)
                    else:
                        print("\n[!] Rename cancelled - no name provided\n")
            input("Press Enter to continue...")
            
        elif choice == '4':
            if len(system.known_face_names) > 0:
                system.list_registered_faces()
                confirm = input("\nWARNING: Delete ALL profiles? Type 'DELETE ALL' to confirm: ").strip()
                if confirm == 'DELETE ALL':
                    system.delete_all_faces()
                else:
                    print("\n[!] Deletion cancelled\n")
            else:
                print("\n[!] No profiles to delete\n")
            input("Press Enter to continue...")
            
        elif choice == '5':
            if os.path.exists(system.attendance_file):
                with open(system.attendance_file, 'r') as f:
                    attendance_data = json.load(f)
                
                print(f"\n{'='*60}")
                print(f"  ATTENDANCE RECORDS")
                print(f"{'='*60}")
                
                if attendance_data:
                    for date, records in sorted(attendance_data.items()):
                        print(f"\n  Date: {date}")
                        for name, info in records.items():
                            print(f"    - {name}: {info['status']} at {info['time_in']}")
                else:
                    print("  No attendance records found")
                print(f"\n{'='*60}\n")
            else:
                print("\n[!] No attendance file found\n")
            input("Press Enter to continue...")
            
        elif choice == '0':
            print("\n[✓] Returning to main system...\n")
            break
        else:
            print("\n[!] Invalid option\n")

def find_available_camera():
    """
    Try to find an available camera by checking IP camera first,
    then falling back to system cameras (0-5)
    """
    # First try IP camera
    ip_url = "http://192.168.100.2:8080/video"
    print(f"Attempting to connect to IP camera at {ip_url}...")
    cap = cv2.VideoCapture(ip_url)
    
    if cap.isOpened():
        # Verify we can actually read a frame
        ret, frame = cap.read()
        if ret and frame is not None:
            print(f"✓ Connected to IP camera at {ip_url}")
            return cap, "IP Camera"
        cap.release()
    
    print("⚠ IP camera not available, checking for system cameras...")
    
    # Try system cameras (usually 0-5 should be enough)
    for camera_index in range(6):
        print(f"  Checking camera index {camera_index}...")
        cap = cv2.VideoCapture(camera_index)
        
        if cap.isOpened():
            # Set optimal resolution for system cameras
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            
            # Verify we can read a frame
            ret, frame = cap.read()
            if ret and frame is not None:
                # Get actual resolution
                actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"✓ Connected to system camera at index {camera_index}")
                print(f"  Resolution: {actual_width}x{actual_height}")
                return cap, f"Camera {camera_index}"
            cap.release()
    
    # No cameras found
    print("\n✗ Error: No cameras found!")
    print("Troubleshooting:")
    print("  For IP Camera:")
    print("    1. Ensure the IP camera app (e.g., DroidCam, IP Webcam) is running")
    print("    2. Check that the device is on the same network")
    print("    3. Verify the IP address and port are correct")
    print("  For System Cameras:")
    print("    1. Check that a webcam is connected")
    print("    2. Ensure no other application is using the camera")
    print("    3. Check camera permissions in system settings")
    return None, None

def main():
    # Find an available camera
    cap, camera_name = find_available_camera()
    
    if cap is None:
        exit(1)
    
    print(f"\n{'='*60}")
    print(f"  Camera Source: {camera_name}")
    print(f"{'='*60}")
    print("\nControls:")
    print("  R - Register new face")
    print("  M - Manage registered faces")
    print("  S - Show statistics")
    print("  L - List registered faces")
    print("  ESC - Exit")
    print("\n")
    
    system = AttendanceSystem()
    
    while True:
        ret, frame = cap.read()
        
        if not ret or frame is None:
            print("Failed to grab frame")
            break
        
        # Resize for display
        frame = cv2.resize(frame, (1280, 720))
        
        # Normal processing mode
        frame = system.process_frame(frame)
        
        # Display info
        cv2.putText(frame, f"Known Faces: {len(system.known_face_names)}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "R:Register | M:Manage | L:List | S:Stats | ESC:Exit", (10, 690), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow("Classroom Attendance System", frame)
        
        key = cv2.waitKey(1)
        if key == 27:  # ESC
            break
        elif key == ord('r') or key == ord('R'):
            # Start sci-fi registration sequence
            cv2.destroyAllWindows()
            name = input("\nEnter student name: ")
            if name.strip():
                system.register_face_multi_frame(cap, name.strip())
            else:
                print("Registration cancelled - no name provided")
        elif key == ord('m') or key == ord('M'):
            # Open management menu
            cv2.destroyAllWindows()
            show_management_menu(system)
        elif key == ord('l') or key == ord('L'):
            # Quick list of registered faces
            system.list_registered_faces()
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
