import os
import cv2
import numpy as np
import pandas as pd
import re
from datetime import datetime
from PIL import Image, ImageTk, ImageDraw
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import customtkinter as ctk

import src.database as database
from src.face_engine import FaceEngine

# Set design theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class SmartAttendanceApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # Initialize Database & ML Engine
        database.init_db()
        self.face_engine = FaceEngine()
        self.enrolled_students = database.get_enrolled_students()
        
        # Configure Window
        self.title("Smart Attendance System — Face ID")
        self.geometry("1280x780")
        self.resizable(True, True)
        self.minsize(1050, 680)
        
        # State Variables
        self.cap = None
        self.camera_active = False
        self.active_tab = "Real-Time Scanner"
        self.threshold = 0.383  # SFace default threshold for cosine similarity
        self.selected_student_id = None
        
        # Tracking Recognition Throttling
        self.recognition_frame_interval = 10  # Run recognition every 10 frames
        self.frame_counter = 0
        self.last_recognized_faces = []  # Keep track of last recognized bounding boxes and labels
        
        # Create Layout
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        
        # Create Sidebar
        self.create_sidebar()
        
        # Create Main Workspace Content
        self.create_workspace()
        
        # Load Initial Tab
        self.show_tab("Real-Time Scanner")
        
    def create_sidebar(self):
        # Sidebar Frame
        self.sidebar = ctk.CTkFrame(self, width=240, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(7, weight=1)
        
        # Sidebar Title
        self.logo_label = ctk.CTkLabel(
            self.sidebar, 
            text="Smart Face ID", 
            font=ctk.CTkFont(size=22, weight="bold", family="Outfit")
        )
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))
        
        self.sub_logo = ctk.CTkLabel(
            self.sidebar, 
            text="Attendance System", 
            font=ctk.CTkFont(size=12, slant="italic", family="Inter")
        )
        self.sub_logo.grid(row=1, column=0, padx=20, pady=(0, 30))
        
        # Sidebar Buttons
        self.btn_scanner = ctk.CTkButton(
            self.sidebar, text="🎥 Real-Time Scanner", 
            command=lambda: self.show_tab("Real-Time Scanner"),
            anchor="w", height=40, font=ctk.CTkFont(size=14)
        )
        self.btn_scanner.grid(row=2, column=0, padx=15, pady=6, sticky="ew")
        
        self.btn_enroll = ctk.CTkButton(
            self.sidebar, text="👤 Enroll Student", 
            command=lambda: self.show_tab("Enroll Student"),
            anchor="w", height=40, font=ctk.CTkFont(size=14)
        )
        self.btn_enroll.grid(row=3, column=0, padx=15, pady=6, sticky="ew")
        
        self.btn_directory = ctk.CTkButton(
            self.sidebar, text="📁 Student Directory", 
            command=lambda: self.show_tab("Student Directory"),
            anchor="w", height=40, font=ctk.CTkFont(size=14)
        )
        self.btn_directory.grid(row=4, column=0, padx=15, pady=6, sticky="ew")
        
        self.btn_logs = ctk.CTkButton(
            self.sidebar, text="📊 Attendance Logs", 
            command=lambda: self.show_tab("Attendance Logs"),
            anchor="w", height=40, font=ctk.CTkFont(size=14)
        )
        self.btn_logs.grid(row=5, column=0, padx=15, pady=6, sticky="ew")
        
        self.btn_settings = ctk.CTkButton(
            self.sidebar, text="⚙️ Settings & Privacy", 
            command=lambda: self.show_tab("Settings & Privacy"),
            anchor="w", height=40, font=ctk.CTkFont(size=14)
        )
        self.btn_settings.grid(row=6, column=0, padx=15, pady=6, sticky="ew")
        
        # Footer / Theme Theme Settings
        self.theme_label = ctk.CTkLabel(self.sidebar, text="Appearance Mode:", anchor="w")
        self.theme_label.grid(row=8, column=0, padx=20, pady=(10, 0), sticky="ew")
        
        self.theme_menu = ctk.CTkOptionMenu(
            self.sidebar, values=["Dark", "Light", "System"],
            command=self.change_appearance_mode_event
        )
        self.theme_menu.grid(row=9, column=0, padx=20, pady=(5, 20), sticky="ew")
        
    def create_workspace(self):
        self.workspace = ctk.CTkFrame(self, fg_color="transparent")
        self.workspace.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        self.workspace.grid_rowconfigure(0, weight=1)
        self.workspace.grid_columnconfigure(0, weight=1)
        
        # Create different views
        self.frames = {}
        self.frames["Real-Time Scanner"] = self.create_scanner_frame()
        self.frames["Enroll Student"] = self.create_enroll_frame()
        self.frames["Student Directory"] = self.create_directory_frame()
        self.frames["Attendance Logs"] = self.create_logs_frame()
        self.frames["Settings & Privacy"] = self.create_settings_frame()
        
    def show_tab(self, tab_name):
        self.active_tab = tab_name
        
        # Visual selection update
        self.btn_scanner.configure(fg_color=("#3B8ED0", "#1F6AA5") if tab_name == "Real-Time Scanner" else "transparent")
        self.btn_enroll.configure(fg_color=("#3B8ED0", "#1F6AA5") if tab_name == "Enroll Student" else "transparent")
        self.btn_directory.configure(fg_color=("#3B8ED0", "#1F6AA5") if tab_name == "Student Directory" else "transparent")
        self.btn_logs.configure(fg_color=("#3B8ED0", "#1F6AA5") if tab_name == "Attendance Logs" else "transparent")
        self.btn_settings.configure(fg_color=("#3B8ED0", "#1F6AA5") if tab_name == "Settings & Privacy" else "transparent")
        
        # Hide all frames and show current
        for name, frame in self.frames.items():
            frame.grid_forget()
            
        self.frames[tab_name].grid(row=0, column=0, sticky="nsew")
        
        # Handle camera start/stop
        if tab_name == "Real-Time Scanner":
            self.stop_camera()
            self.start_camera(self.scanner_camera_label, is_scanner=True)
            self.update_stats()
        elif tab_name == "Enroll Student":
            self.stop_camera()
            self.start_camera(self.enroll_camera_label, is_scanner=False)
        else:
            self.stop_camera()
            
        # Refresh logs database when switching to logs tab
        if tab_name == "Attendance Logs":
            self.load_attendance_table()
            
        # Refresh directory list
        if tab_name == "Student Directory":
            self.reload_directory_list()
            
        # Update settings view
        if tab_name == "Settings & Privacy":
            self.refresh_student_listbox()
            
    def change_appearance_mode_event(self, new_appearance_mode: str):
        ctk.set_appearance_mode(new_appearance_mode)
        
    # ==========================================
    # WEBCAM HANDLERS
    # ==========================================
    def start_camera(self, target_label, is_scanner=True):
        if self.camera_active:
            return
            
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            target_label.configure(text="Error: Could not open camera device.\nPlease verify it is connected and not in use.", image=None)
            return
            
        # Set dimensions for performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        self.camera_active = True
        self.camera_target_label = target_label
        self.is_scanner_mode = is_scanner
        self.frame_counter = 0
        self.last_recognized_faces = []
        
        self.update_webcam_loop()
        
    def stop_camera(self):
        self.camera_active = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
    def update_webcam_loop(self):
        if not self.camera_active or self.cap is None:
            return
            
        ret, frame = self.cap.read()
        if ret:
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Process Frame
            if self.is_scanner_mode:
                processed_frame = self.process_scanner_frame(frame)
            else:
                processed_frame = self.process_enroll_frame(frame)
                
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb_frame)
            
            # Scale to fit label dimensions beautifully
            ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(600, 450))
            
            self.camera_target_label.configure(image=ctk_img, text="")
            self.camera_target_label.image = ctk_img
            
        # Run loop
        self.after(15, self.update_webcam_loop)

    # ==========================================
    # TAB 1: SCANNER PAGE
    # ==========================================
    def create_scanner_frame(self):
        frame = ctk.CTkFrame(self.workspace, fg_color="transparent")
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=3) # Camera feed
        frame.grid_columnconfigure(1, weight=2) # Status/Stats panel
        
        # Left Panel (Webcam)
        cam_panel = ctk.CTkFrame(frame)
        cam_panel.grid(row=0, column=0, padx=(0, 10), pady=0, sticky="nsew")
        cam_panel.grid_rowconfigure(0, weight=1)
        cam_panel.grid_columnconfigure(0, weight=1)
        
        self.scanner_camera_label = ctk.CTkLabel(cam_panel, text="Camera starting...")
        self.scanner_camera_label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        # Right Panel (Details)
        info_panel = ctk.CTkFrame(frame)
        info_panel.grid(row=0, column=1, padx=(10, 0), pady=0, sticky="nsew")
        info_panel.grid_columnconfigure(0, weight=1)
        info_panel.grid_rowconfigure(3, weight=1)
        
        # Page Title
        lbl_title = ctk.CTkLabel(info_panel, text="Real-Time Verification Feed", font=ctk.CTkFont(size=18, weight="bold"))
        lbl_title.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="w")
        
        # Stats Cards Grid
        self.stats_frame = ctk.CTkFrame(info_panel, fg_color="transparent")
        self.stats_frame.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        self.stats_frame.grid_columnconfigure(0, weight=1)
        self.stats_frame.grid_columnconfigure(1, weight=1)
        
        self.card_enrolled = ctk.CTkFrame(self.stats_frame)
        self.card_enrolled.grid(row=0, column=0, padx=(0, 5), pady=0, sticky="nsew")
        self.lbl_enrolled_title = ctk.CTkLabel(self.card_enrolled, text="Total Enrolled", font=ctk.CTkFont(size=12, slant="italic"))
        self.lbl_enrolled_title.pack(pady=(10, 2))
        self.lbl_enrolled_val = ctk.CTkLabel(self.card_enrolled, text="0", font=ctk.CTkFont(size=24, weight="bold"))
        self.lbl_enrolled_val.pack(pady=(0, 10))
        
        self.card_present = ctk.CTkFrame(self.stats_frame)
        self.card_present.grid(row=0, column=1, padx=(5, 0), pady=0, sticky="nsew")
        self.lbl_present_title = ctk.CTkLabel(self.card_present, text="Present Today", font=ctk.CTkFont(size=12, slant="italic"))
        self.lbl_present_title.pack(pady=(10, 2))
        self.lbl_present_val = ctk.CTkLabel(self.card_present, text="0", font=ctk.CTkFont(size=24, weight="bold"))
        self.lbl_present_val.pack(pady=(0, 10))
        
        # System Log Header
        lbl_log_header = ctk.CTkLabel(info_panel, text="Session Events & Activity Log", font=ctk.CTkFont(size=14, weight="bold"))
        lbl_log_header.grid(row=2, column=0, padx=20, pady=(20, 5), sticky="w")
        
        # Console Log textbox
        self.log_textbox = ctk.CTkTextbox(info_panel, font=ctk.CTkFont(family="Consolas", size=12))
        self.log_textbox.grid(row=3, column=0, padx=20, pady=(0, 20), sticky="nsew")
        self.log_textbox.configure(state="disabled")
        
        self.log_event("Smart Attendance System running. Stand in front of camera.")
        
        return frame
        
    def log_event(self, message):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_textbox.configure(state="normal")
        self.log_textbox.insert("end", f"[{timestamp}] {message}\n")
        self.log_textbox.see("end")
        self.log_textbox.configure(state="disabled")
        
    def update_stats(self):
        # Update Enrolled Students count
        total_enrolled = len(self.enrolled_students)
        self.lbl_enrolled_val.configure(text=str(total_enrolled))
        
        # Get count of students present today
        today = datetime.now().strftime("%Y-%m-%d")
        logs = database.get_attendance_logs(date_filter=today)
        # Filter for present or late (exclude manual absent logs)
        present_count = len([l for l in logs if l['status'] != 'Absent'])
        self.lbl_present_val.configure(text=str(present_count))

    def process_scanner_frame(self, frame):
        self.frame_counter += 1
        
        # Run YuNet Detection
        faces = self.face_engine.detect_faces(frame)
        
        if faces is not None:
            # Throttle face recognition to save CPU cycles and prevent GUI freezing
            if self.frame_counter % self.recognition_frame_interval == 0 or len(self.last_recognized_faces) != len(faces):
                current_recognized = []
                for face in faces:
                    x, y, w, h = map(int, face[0:4])
                    
                    # Extract embedding
                    embedding = self.face_engine.extract_embedding(frame, face)
                    
                    if embedding is not None:
                        # Match with database
                        match_student, score = self.face_engine.match_face(embedding, self.enrolled_students, threshold=self.threshold)
                        
                        if match_student:
                            student_id = match_student['student_id']
                            name = match_student['name']
                            
                            # Attempt to mark attendance
                            success, msg = database.mark_attendance(student_id)
                            if success:
                                self.log_event(f"Attendance marked for {name} ({student_id})")
                                self.update_stats()
                                status = "success"
                            else:
                                status = "already_marked"
                            
                            current_recognized.append({
                                'box': (x, y, w, h),
                                'landmarks': face[4:14].astype(int),
                                'label': f"{name} ({score:.2f})",
                                'status': status
                            })
                        else:
                            current_recognized.append({
                                'box': (x, y, w, h),
                                'landmarks': face[4:14].astype(int),
                                'label': f"Unknown",
                                'status': "unknown"
                            })
                    else:
                        current_recognized.append({
                            'box': (x, y, w, h),
                            'landmarks': face[4:14].astype(int),
                            'label': "Aligning...",
                            'status': "aligning"
                        })
                self.last_recognized_faces = current_recognized
                
            # Draw persistent annotations from the last matching cycle
            for r_face in self.last_recognized_faces:
                x, y, w, h = r_face['box']
                landmarks = r_face['landmarks']
                label = r_face['label']
                status = r_face['status']
                
                # Determine colors based on status
                if status == "success":
                    color = (0, 255, 0)       # Green for fresh attendance
                elif status == "already_marked":
                    color = (255, 120, 0)     # Blue/Orange for already checked in
                elif status == "unknown":
                    color = (0, 0, 255)       # Red for unknown face
                else:
                    color = (0, 255, 255)     # Yellow for aligning/detecting
                    
                # Bounding box
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                
                # Draw Landmarks
                for i in range(5):
                    lx, ly = landmarks[2 * i], landmarks[2 * i + 1]
                    cv2.circle(frame, (lx, ly), 3, (255, 255, 255), -1)
                    
                # Label Banner background
                cv2.rectangle(frame, (x, y - 25), (x + w, y), color, cv2.FILLED)
                cv2.putText(frame, label, (x + 5, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            # Clear cache if no faces detected
            self.last_recognized_faces = []
            
        return frame

    # ==========================================
    # TAB 2: ENROLLMENT PAGE
    # ==========================================
    def create_enroll_frame(self):
        frame = ctk.CTkFrame(self.workspace, fg_color="transparent")
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=3) # Camera view
        frame.grid_columnconfigure(1, weight=2) # Forms
        
        # Left Panel (Webcam Feed)
        cam_panel = ctk.CTkFrame(frame)
        cam_panel.grid(row=0, column=0, padx=(0, 10), pady=0, sticky="nsew")
        cam_panel.grid_rowconfigure(0, weight=1)
        cam_panel.grid_columnconfigure(0, weight=1)
        
        self.enroll_camera_label = ctk.CTkLabel(cam_panel, text="Camera starting...")
        self.enroll_camera_label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        # Right Panel (Form)
        form_panel = ctk.CTkFrame(frame)
        form_panel.grid(row=0, column=1, padx=(10, 0), pady=0, sticky="nsew")
        form_panel.grid_columnconfigure(0, weight=1)
        
        # Form Title
        lbl_title = ctk.CTkLabel(form_panel, text="Student Enrollment Profile", font=ctk.CTkFont(size=18, weight="bold"))
        lbl_title.grid(row=0, column=0, padx=20, pady=(20, 20), sticky="w")
        
        # Student ID Entry
        lbl_id = ctk.CTkLabel(form_panel, text="Student ID / Roll No:", font=ctk.CTkFont(size=13, weight="bold"))
        lbl_id.grid(row=1, column=0, padx=20, pady=(5, 2), sticky="w")
        self.entry_id = ctk.CTkEntry(form_panel, placeholder_text="e.g. 2026CS101", height=35)
        self.entry_id.grid(row=2, column=0, padx=20, pady=(0, 12), sticky="ew")
        
        # Name Entry
        lbl_name = ctk.CTkLabel(form_panel, text="Full Name:", font=ctk.CTkFont(size=13, weight="bold"))
        lbl_name.grid(row=3, column=0, padx=20, pady=(5, 2), sticky="w")
        self.entry_name = ctk.CTkEntry(form_panel, placeholder_text="e.g. Basavaraj S", height=35)
        self.entry_name.grid(row=4, column=0, padx=20, pady=(0, 12), sticky="ew")
        
        # Department Entry
        lbl_dept = ctk.CTkLabel(form_panel, text="Department / Major:", font=ctk.CTkFont(size=13, weight="bold"))
        lbl_dept.grid(row=5, column=0, padx=20, pady=(5, 2), sticky="w")
        self.entry_dept = ctk.CTkComboBox(form_panel, values=["Computer Science", "Electrical Eng", "Mechanical Eng", "Data Science", "Physics", "Civil Eng"], height=35)
        self.entry_dept.grid(row=6, column=0, padx=20, pady=(0, 15), sticky="ew")
        
        # Checkbox for Multi-sample Append
        self.chk_append_var = ctk.BooleanVar(value=False)
        self.chk_append = ctk.CTkCheckBox(
            form_panel, text="Add as additional biometric sample (Multi-Sample Accuracy)", 
            variable=self.chk_append_var,
            font=ctk.CTkFont(size=11)
        )
        self.chk_append.grid(row=7, column=0, padx=20, pady=(5, 15), sticky="w")
        
        # Action Buttons
        self.btn_capture = ctk.CTkButton(
            form_panel, text="🎥 Capture & Enroll (Webcam)", 
            command=self.capture_and_enroll,
            height=40, fg_color="#2B7A78", hover_color="#3AAFA9",
            font=ctk.CTkFont(size=13, weight="bold")
        )
        self.btn_capture.grid(row=8, column=0, padx=20, pady=6, sticky="ew")
        
        self.btn_gallery = ctk.CTkButton(
            form_panel, text="📁 Upload Photo from Gallery", 
            command=self.enroll_from_gallery,
            height=40, fg_color="gray30", hover_color="gray40",
            font=ctk.CTkFont(size=13, weight="bold")
        )
        self.btn_gallery.grid(row=9, column=0, padx=20, pady=6, sticky="ew")
        
        # Status Output Banner
        self.enroll_status_label = ctk.CTkLabel(form_panel, text="", font=ctk.CTkFont(size=12))
        self.enroll_status_label.grid(row=10, column=0, padx=20, pady=10, sticky="ew")
        
        return frame

    def process_enroll_frame(self, frame):
        # Draw bounding boxes dynamically to help user position face
        faces = self.face_engine.detect_faces(frame)
        if faces is not None:
            for face in faces:
                x, y, w, h = map(int, face[0:4])
                # Green/Teal bounding box indicating active detection
                cv2.rectangle(frame, (x, y), (x + w, y + h), (200, 200, 0), 2)
                
                # Draw facial landmarks
                for i in range(5):
                    lx, ly = map(int, face[4 + 2*i : 4 + 2*i + 2])
                    cv2.circle(frame, (lx, ly), 3, (255, 255, 255), -1)
                    
        return frame

    def capture_and_enroll(self):
        # Get inputs
        student_id = self.entry_id.get().strip()
        name = self.entry_name.get().strip()
        department = self.entry_dept.get().strip()
        
        if not student_id or not name or not department:
            self.show_enroll_status("Error: All fields are required!", is_error=True)
            return
            
        if self.cap is None or not self.camera_active:
            self.show_enroll_status("Error: Camera feed not active!", is_error=True)
            return
            
        # Capture raw frame
        ret, frame = self.cap.read()
        if not ret:
            self.show_enroll_status("Error: Failed to grab frame from camera!", is_error=True)
            return
            
        frame = cv2.flip(frame, 1) # Match display preview orientation
        
        # Run detection
        faces = self.face_engine.detect_faces(frame)
        if faces is None:
            self.show_enroll_status("Error: No face detected. Position yourself closer.", is_error=True)
            return
        elif len(faces) > 1:
            self.show_enroll_status("Error: Multiple faces detected. Only one person allowed.", is_error=True)
            return
            
        # Extract embedding
        face = faces[0]
        embedding = self.face_engine.extract_embedding(frame, face)
        
        if embedding is None:
            self.show_enroll_status("Error: Failed to extract clean features. Retry.", is_error=True)
            return
            
        # Save to database
        try:
            append_mode = self.chk_append_var.get()
            database.enroll_student(student_id, name, department, embedding, append=append_mode)
            
            # Extract and Save Profile Face Image
            aligned_face = self.face_engine.get_aligned_face(frame, face)
            if aligned_face is not None:
                project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                profiles_dir = os.path.join(project_root, "data", "profiles")
                os.makedirs(profiles_dir, exist_ok=True)
                
                # Write profile picture
                img_path = os.path.join(profiles_dir, f"{student_id}.jpg")
                cv2.imwrite(img_path, aligned_face)
                
            # Reload memory cache
            self.enrolled_students = database.get_enrolled_students()
            
            mode_text = "added additional sample to" if append_mode else "registered"
            self.show_enroll_status(f"Success! {name} ({student_id}) {mode_text} database.", is_error=False)
            
            # Reset Form Fields
            self.entry_id.delete(0, 'end')
            self.entry_name.delete(0, 'end')
            self.chk_append_var.set(False)
            
        except Exception as e:
            self.show_enroll_status(f"Database Error: {e}", is_error=True)

    def enroll_from_gallery(self):
        student_id = self.entry_id.get().strip()
        name = self.entry_name.get().strip()
        department = self.entry_dept.get().strip()
        
        if not student_id or not name or not department:
            self.show_enroll_status("Error: Set ID, Name, and Department first!", is_error=True)
            return
            
        # Open file dialog
        file_path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")],
            title="Upload Student Face Image"
        )
        
        if not file_path:
            return
            
        try:
            # Read image using cv2
            frame = cv2.imread(file_path)
            if frame is None:
                self.show_enroll_status("Error: Could not open selected image file.", is_error=True)
                return
                
            # Resize image if too large (improves stability and speed)
            h, w = frame.shape[:2]
            max_dim = 1200
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                
            # Run detection
            faces = self.face_engine.detect_faces(frame)
            if faces is None:
                self.show_enroll_status("Error: No face detected in uploaded image.", is_error=True)
                return
            elif len(faces) > 1:
                self.show_enroll_status("Error: Multiple faces detected. Use a single face image.", is_error=True)
                return
                
            # Extract embedding
            face = faces[0]
            embedding = self.face_engine.extract_embedding(frame, face)
            
            if embedding is None:
                self.show_enroll_status("Error: Failed to process biometric features.", is_error=True)
                return
                
            # Save to database
            append_mode = self.chk_append_var.get()
            database.enroll_student(student_id, name, department, embedding, append=append_mode)
            
            # Extract and Save Profile Face Image
            aligned_face = self.face_engine.get_aligned_face(frame, face)
            if aligned_face is not None:
                project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                profiles_dir = os.path.join(project_root, "data", "profiles")
                os.makedirs(profiles_dir, exist_ok=True)
                
                # Write profile picture
                img_path = os.path.join(profiles_dir, f"{student_id}.jpg")
                cv2.imwrite(img_path, aligned_face)
                
            # Reload memory cache
            self.enrolled_students = database.get_enrolled_students()
            
            mode_text = "added additional sample to" if append_mode else "registered"
            self.show_enroll_status(f"Success! {name} ({student_id}) {mode_text} database from file.", is_error=False)
            
            # Reset Form Fields
            self.entry_id.delete(0, 'end')
            self.entry_name.delete(0, 'end')
            self.chk_append_var.set(False)
            
        except Exception as e:
            self.show_enroll_status(f"Gallery Error: {e}", is_error=True)

    def show_enroll_status(self, text, is_error=True):
        color = "#FF3B30" if is_error else "#34C759"
        self.enroll_status_label.configure(text=text, text_color=color)

    # ==========================================
    # TAB 3: STUDENT DIRECTORY (NEW PROFILE VIEW)
    # ==========================================
    def create_directory_frame(self):
        frame = ctk.CTkFrame(self.workspace, fg_color="transparent")
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=1) # Search & Scroll Frame
        frame.grid_columnconfigure(1, weight=1) # Profile Detail View
        
        # Left Panel (Student Search & List)
        list_panel = ctk.CTkFrame(frame)
        list_panel.grid(row=0, column=0, padx=(0, 10), pady=0, sticky="nsew")
        list_panel.grid_rowconfigure(1, weight=1)
        list_panel.grid_columnconfigure(0, weight=1)
        
        # Search Entry
        self.dir_search_var = tk.StringVar()
        self.dir_search_var.trace_add("write", lambda *args: self.filter_directory())
        self.dir_search_entry = ctk.CTkEntry(
            list_panel, 
            placeholder_text="🔍 Search student name, ID or department...",
            textvariable=self.dir_search_var,
            height=35
        )
        self.dir_search_entry.grid(row=0, column=0, padx=15, pady=15, sticky="ew")
        
        # Scrollable list for students
        self.scroll_list = ctk.CTkScrollableFrame(list_panel, label_text="Class Roster / Enrolled Directory")
        self.scroll_list.grid(row=1, column=0, padx=15, pady=(0, 15), sticky="nsew")
        
        # Right Panel (Detailed profile view card)
        self.profile_panel = ctk.CTkFrame(frame)
        self.profile_panel.grid(row=0, column=1, padx=(10, 0), pady=0, sticky="nsew")
        self.profile_panel.grid_columnconfigure(0, weight=1)
        self.profile_panel.grid_rowconfigure(5, weight=1)
        
        # Default Profile Header (hidden once selected)
        self.no_profile_lbl = ctk.CTkLabel(
            self.profile_panel, 
            text="Select a student from the directory roster\nto view their full academic biometrics profile.",
            font=ctk.CTkFont(size=14, slant="italic"),
            justify="center"
        )
        self.no_profile_lbl.grid(row=0, column=0, rowspan=6, padx=20, pady=20, sticky="nsew")
        
        # Detailed Widgets (created but initially grid_forget-ed)
        self.profile_card = ctk.CTkFrame(self.profile_panel, fg_color="transparent")
        
        # Profile Picture & Quick Metadata
        self.profile_pic_label = ctk.CTkLabel(self.profile_card, text="", width=150, height=150)
        self.profile_pic_label.grid(row=0, column=0, padx=10, pady=10, rowspan=3, sticky="n")
        
        self.p_name_lbl = ctk.CTkLabel(self.profile_card, text="", font=ctk.CTkFont(size=20, weight="bold"))
        self.p_name_lbl.grid(row=0, column=1, padx=20, pady=(15, 2), sticky="w")
        
        self.p_id_lbl = ctk.CTkLabel(self.profile_card, text="", font=ctk.CTkFont(size=14, slant="italic"))
        self.p_id_lbl.grid(row=1, column=1, padx=20, pady=2, sticky="w")
        
        self.p_dept_lbl = ctk.CTkLabel(self.profile_card, text="", font=ctk.CTkFont(size=13))
        self.p_dept_lbl.grid(row=2, column=1, padx=20, pady=(2, 10), sticky="w")
        
        # Metrics Panel
        self.stats_box = ctk.CTkFrame(self.profile_panel)
        
        self.p_rate_title = ctk.CTkLabel(self.stats_box, text="Attendance Rate:", font=ctk.CTkFont(size=12, weight="bold"))
        self.p_rate_title.grid(row=0, column=0, padx=20, pady=(10, 2), sticky="w")
        
        self.p_rate_val = ctk.CTkLabel(self.stats_box, text="0.0%", font=ctk.CTkFont(size=18, weight="bold"))
        self.p_rate_val.grid(row=0, column=1, padx=20, pady=(10, 2), sticky="e")
        self.stats_box.grid_columnconfigure(1, weight=1)
        
        self.p_progress = ctk.CTkProgressBar(self.stats_box, height=12)
        self.p_progress.grid(row=1, column=0, columnspan=2, padx=20, pady=(2, 12), sticky="ew")
        
        self.p_summary_lbl = ctk.CTkLabel(self.stats_box, text="", font=ctk.CTkFont(size=12))
        self.p_summary_lbl.grid(row=2, column=0, columnspan=2, padx=20, pady=(2, 10), sticky="w")
        
        # Session Logs Header
        self.logs_box_title = ctk.CTkLabel(self.profile_panel, text="Personal Verification History", font=ctk.CTkFont(size=13, weight="bold"))
        
        # TextBox for history (reduced height slightly to fit manual override panel)
        self.p_history_textbox = ctk.CTkTextbox(self.profile_panel, font=ctk.CTkFont(family="Consolas", size=12), height=140)
        
        # Override Box (New Override Panel)
        self.override_box = ctk.CTkFrame(self.profile_panel)
        
        lbl_override = ctk.CTkLabel(self.override_box, text="🔧 Manual Attendance Override", font=ctk.CTkFont(size=12, weight="bold"))
        lbl_override.grid(row=0, column=0, columnspan=3, padx=15, pady=(8, 2), sticky="w")
        
        self.override_date_entry = ctk.CTkEntry(self.override_box, placeholder_text="YYYY-MM-DD", width=110, height=28)
        self.override_date_entry.grid(row=1, column=0, padx=15, pady=(2, 8))
        self.override_date_entry.insert(0, datetime.now().strftime("%Y-%m-%d"))
        
        self.override_status_combo = ctk.CTkComboBox(self.override_box, values=["Present", "Late", "Absent"], width=100, height=28)
        self.override_status_combo.set("Present")
        self.override_status_combo.grid(row=1, column=1, padx=5, pady=(2, 8))
        
        btn_apply_override = ctk.CTkButton(
            self.override_box, text="Save Status", 
            command=self.apply_attendance_override,
            width=80, height=28, fg_color="#1F6AA5", hover_color="#2A82C7"
        )
        btn_apply_override.grid(row=1, column=2, padx=(5, 15), pady=(2, 8))
        
        # Deletion Profile Button
        self.btn_del_profile = ctk.CTkButton(
            self.profile_panel, text="❌ Delete Student Profile & Wipe Biometrics",
            command=self.delete_active_profile,
            fg_color="#A30000", hover_color="#C20000", height=35
        )
        
        return frame

    def get_default_avatar(self):
        # Generate silhouette profile avatar on the fly
        img = Image.new("RGB", (150, 150), color="#1E1E1E")
        draw = ImageDraw.Draw(img)
        # Head shape
        draw.ellipse([45, 25, 105, 85], fill="#4A4A4A")
        # Shoulders shape
        draw.ellipse([20, 95, 130, 160], fill="#4A4A4A")
        return img

    def reload_directory_list(self):
        # Clear roster list
        for child in self.scroll_list.winfo_children():
            child.destroy()
            
        self.enrolled_students = database.get_enrolled_students()
        
        search_query = self.dir_search_var.get().strip().lower()
        
        filtered = []
        for s in self.enrolled_students:
            if not search_query or (
                search_query in s['name'].lower() or 
                search_query in s['student_id'].lower() or
                search_query in s['department'].lower()
            ):
                filtered.append(s)
                
        # Handle empty case
        if not filtered:
            lbl_empty = ctk.CTkLabel(self.scroll_list, text="No students found matching filters.", font=ctk.CTkFont(slant="italic"))
            lbl_empty.pack(pady=20)
            return
            
        # Draw Student Cards
        for s in filtered:
            student_id = s['student_id']
            name = s['name']
            dept = s['department']
            num_samples = s['embedding'].shape[0] # Count number of biometric poses enrolled
            
            # Load cropped face icon
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            icon_path = os.path.join(project_root, "data", "profiles", f"{student_id}.jpg")
            
            if os.path.exists(icon_path):
                pil_icon = Image.open(icon_path)
            else:
                pil_icon = self.get_default_avatar()
                
            # Resize for tiny thumbnail icon
            pil_icon = pil_icon.resize((40, 40), Image.Resampling.LANCZOS)
            ctk_icon = ctk.CTkImage(light_image=pil_icon, dark_image=pil_icon, size=(40, 40))
            
            # Label displays pose sample count for UX feedback
            sample_suffix = f"({num_samples} sample{'s' if num_samples > 1 else ''})"
            card_text = f"{name}\nID: {student_id} | {dept} {sample_suffix}"
            
            # Create Card Button Frame
            card = ctk.CTkButton(
                self.scroll_list, 
                text=card_text,
                image=ctk_icon,
                compound="left",
                anchor="w",
                height=55,
                fg_color="gray20",
                hover_color="gray30",
                command=lambda sid=student_id: self.select_student_directory(sid)
            )
            card.pack(fill="x", padx=5, pady=4)

    def filter_directory(self):
        self.reload_directory_list()

    def select_student_directory(self, student_id):
        self.selected_student_id = student_id
        
        # Find matching student dict in cache
        student = next((s for s in self.enrolled_students if s['student_id'] == student_id), None)
        if not student:
            return
            
        # Hide default instruction label
        self.no_profile_lbl.grid_forget()
        
        # Grid details panel components (including manual overrides panel)
        self.profile_card.grid(row=0, column=0, padx=20, pady=(10, 5), sticky="ew")
        self.stats_box.grid(row=1, column=0, padx=20, pady=5, sticky="ew")
        self.logs_box_title.grid(row=2, column=0, padx=20, pady=(10, 2), sticky="w")
        self.p_history_textbox.grid(row=3, column=0, padx=20, pady=(2, 5), sticky="nsew")
        self.override_box.grid(row=4, column=0, padx=20, pady=5, sticky="ew")
        self.btn_del_profile.grid(row=5, column=0, padx=20, pady=(5, 10), sticky="ew")
        
        # Set Profile Image
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        img_path = os.path.join(project_root, "data", "profiles", f"{student_id}.jpg")
        if os.path.exists(img_path):
            pil_img = Image.open(img_path)
        else:
            pil_img = self.get_default_avatar()
            
        pil_img = pil_img.resize((150, 150), Image.Resampling.LANCZOS)
        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(150, 150))
        self.profile_pic_label.configure(image=ctk_img)
        self.profile_pic_label.image = ctk_img
        
        # Fill Metadata Labels
        self.p_name_lbl.configure(text=student['name'])
        self.p_id_lbl.configure(text=f"Student ID: {student['student_id']}")
        self.p_dept_lbl.configure(text=f"Department: {student['department']}")
        
        # Set override date entry back to today by default
        self.override_date_entry.delete(0, 'end')
        self.override_date_entry.insert(0, datetime.now().strftime("%Y-%m-%d"))
        
        # Fetch stats from DB
        stats = database.get_student_stats(student_id)
        rate = stats['attendance_rate']
        
        self.p_rate_val.configure(text=f"{rate:.1f}%")
        self.p_progress.set(rate / 100.0)
        
        # Color code progress bar
        if rate >= 80:
            self.p_progress.configure(progress_color="#34C759") # Green
        elif rate >= 65:
            self.p_progress.configure(progress_color="#FFCC00") # Yellow
        else:
            self.p_progress.configure(progress_color="#FF3B30") # Red
            
        self.p_summary_lbl.configure(
            text=f"Present for {stats['attended_days']} out of {stats['total_days']} active class sessions."
        )
        
        # Fill Scan history textbox
        self.p_history_textbox.configure(state="normal")
        self.p_history_textbox.delete("0.0", "end")
        
        if stats['history']:
            for h in stats['history']:
                # Draw checkmark or X based on status
                bullet = "✗" if h['status'] == "Absent" else "✓"
                self.p_history_textbox.insert("end", f"{bullet} {h['timestamp']} — STATUS: {h['status']}\n")
        else:
            self.p_history_textbox.insert("end", "No verification scans logged yet.")
            
        self.p_history_textbox.configure(state="disabled")

    def apply_attendance_override(self):
        if not self.selected_student_id:
            return
            
        student_id = self.selected_student_id
        date_str = self.override_date_entry.get().strip()
        status = self.override_status_combo.get().strip()
        
        # Simple date verification format check
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
            messagebox.showerror("Error", "Invalid date format. Please use YYYY-MM-DD.")
            return
            
        try:
            success, msg = database.manual_attendance_override(student_id, date_str, status)
            if success:
                messagebox.showinfo("Override Success", msg)
                self.log_event(f"Manual Override: {msg}")
                # Refresh views immediately
                self.select_student_directory(student_id)
                self.update_stats()
            else:
                messagebox.showerror("Override Error", msg)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save manual attendance: {e}")

    def delete_active_profile(self):
        if not self.selected_student_id:
            return
            
        student_id = self.selected_student_id
        
        confirm = messagebox.askyesno(
            "Confirm Erasure",
            f"Are you sure you want to permanently erase the profile of {student_id}?\n"
            "This will delete their biometrics hash, profile picture, and all attendance log histories."
        )
        
        if confirm:
            try:
                # Delete DB record
                database.delete_student(student_id)
                
                # Delete profile image file
                project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                img_path = os.path.join(project_root, "data", "profiles", f"{student_id}.jpg")
                if os.path.exists(img_path):
                    os.remove(img_path)
                    
                # Clear profile card panel
                self.profile_card.grid_forget()
                self.stats_box.grid_forget()
                self.logs_box_title.grid_forget()
                self.p_history_textbox.grid_forget()
                self.override_box.grid_forget()
                self.btn_del_profile.grid_forget()
                
                # Restore placeholder label
                self.no_profile_lbl.grid(row=0, column=0, rowspan=6, padx=20, pady=20, sticky="nsew")
                self.selected_student_id = None
                
                # Reload caches & display
                self.enrolled_students = database.get_enrolled_students()
                self.reload_directory_list()
                self.update_stats()
                
                messagebox.showinfo("Erasure Complete", f"Successfully wiped biometric profile for {student_id}.")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to delete student record: {e}")

    # ==========================================
    # TAB 4: ATTENDANCE LOGS PAGE
    # ==========================================
    def create_logs_frame(self):
        frame = ctk.CTkFrame(self.workspace, fg_color="transparent")
        frame.grid_rowconfigure(1, weight=1)
        frame.grid_columnconfigure(0, weight=1)
        
        # Control Bar
        control_bar = ctk.CTkFrame(frame)
        control_bar.grid(row=0, column=0, padx=0, pady=(0, 10), sticky="ew")
        
        lbl_filter = ctk.CTkLabel(control_bar, text="Filter by Date (YYYY-MM-DD):", font=ctk.CTkFont(size=12, weight="bold"))
        lbl_filter.grid(row=0, column=0, padx=(15, 5), pady=15, sticky="w")
        
        self.date_combobox = ctk.CTkComboBox(control_bar, values=[], width=150)
        self.date_combobox.grid(row=0, column=1, padx=5, pady=15)
        
        btn_filter = ctk.CTkButton(control_bar, text="Apply Filter", command=self.load_attendance_table, width=100)
        btn_filter.grid(row=0, column=2, padx=5, pady=15)
        
        btn_clear = ctk.CTkButton(control_bar, text="Show All", command=self.clear_logs_filter, fg_color="gray30", hover_color="gray40", width=80)
        btn_clear.grid(row=0, column=3, padx=5, pady=15)
        
        # Right aligned buttons
        control_bar.grid_columnconfigure(4, weight=1)
        
        btn_export = ctk.CTkButton(
            control_bar, text="📥 Export Report", 
            command=self.export_logs_dialog,
            fg_color="#1F6AA5", hover_color="#2A82C7", width=120
        )
        btn_export.grid(row=0, column=5, padx=15, pady=15, sticky="e")
        
        # Styled Treeview for attendance tables
        table_frame = ctk.CTkFrame(frame)
        table_frame.grid(row=1, column=0, padx=0, pady=0, sticky="nsew")
        table_frame.grid_rowconfigure(0, weight=1)
        table_frame.grid_columnconfigure(0, weight=1)
        
        # Create Scrollbars
        tree_scroll_y = ttk.Scrollbar(table_frame)
        tree_scroll_y.grid(row=0, column=1, sticky="ns")
        
        # Setup modern styles for treeview
        style = ttk.Style()
        style.theme_use("clam")
        
        # Configure overall Treeview aesthetics
        style.configure("Treeview", 
                        background="#2D2D2D", 
                        fieldbackground="#2D2D2D", 
                        foreground="white", 
                        rowheight=35,
                        font=("Inter", 11))
                        
        style.configure("Treeview.Heading", 
                        background="#1E1E1E", 
                        foreground="white", 
                        font=("Inter", 12, "bold"),
                        borderwidth=0)
                        
        style.map("Treeview", 
                  background=[("selected", "#1F6AA5")],
                  foreground=[("selected", "white")])
                  
        style.map("Treeview.Heading",
                  background=[("active", "#252526")])
                  
        # Build Treeview widget
        columns = ("log_id", "student_id", "name", "department", "timestamp", "status")
        self.tree = ttk.Treeview(
            table_frame, 
            columns=columns, 
            show="headings", 
            yscrollcommand=tree_scroll_y.set
        )
        self.tree.grid(row=0, column=0, sticky="nsew")
        tree_scroll_y.config(command=self.tree.yview)
        
        # Define Columns
        self.tree.heading("log_id", text="Log ID")
        self.tree.heading("student_id", text="Student ID")
        self.tree.heading("name", text="Full Name")
        self.tree.heading("department", text="Department")
        self.tree.heading("timestamp", text="Scan Timestamp")
        self.tree.heading("status", text="Status")
        
        self.tree.column("log_id", width=80, anchor="center")
        self.tree.column("student_id", width=150, anchor="center")
        self.tree.column("name", width=220, anchor="w")
        self.tree.column("department", width=180, anchor="w")
        self.tree.column("timestamp", width=220, anchor="center")
        self.tree.column("status", width=120, anchor="center")
        
        return frame

    def clear_logs_filter(self):
        self.date_combobox.set("")
        self.load_attendance_table()

    def load_attendance_table(self):
        # Fetch current date filter if any
        selected_date = self.date_combobox.get().strip()
        date_filter = selected_date if selected_date else None
        
        # Get logs from DB
        logs = database.get_attendance_logs(date_filter=date_filter)
        
        # Clear existing table data
        for item in self.tree.get_children():
            self.tree.delete(item)
            
        # Insert records into view
        for l in logs:
            self.tree.insert("", "end", values=(
                l['log_id'],
                l['student_id'],
                l['name'],
                l['department'],
                l['timestamp'],
                l['status']
            ))
            
        # Refresh available dates in combobox
        self.refresh_date_filters(selected_date)

    def refresh_date_filters(self, current_selection):
        # Extract unique dates from attendance database
        all_logs = database.get_attendance_logs()
        unique_dates = sorted(list(set([l['timestamp'].split()[0] for l in all_logs])), reverse=True)
        
        # Add today's date if not in list
        today = datetime.now().strftime("%Y-%m-%d")
        if today not in unique_dates:
            unique_dates.insert(0, today)
            
        self.date_combobox.configure(values=unique_dates)
        if current_selection in unique_dates:
            self.date_combobox.set(current_selection)
        else:
            self.date_combobox.set("")

    def export_logs_dialog(self):
        logs = database.get_attendance_logs()
        if not logs:
            messagebox.showwarning("Export Failed", "There are no attendance records to export.")
            return
            
        df = pd.DataFrame(logs)
        # Rename columns for presentation
        df.columns = ["Record ID", "Student ID", "Full Name", "Department", "Timestamp", "Attendance Status"]
        
        # Open save file dialog
        file_path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel Spreadsheet", "*.xlsx"), ("CSV Text Document", "*.csv")],
            title="Export Attendance Sheet"
        )
        
        if file_path:
            try:
                if file_path.endswith(".csv"):
                    df.to_csv(file_path, index=False)
                else:
                    df.to_excel(file_path, index=False)
                messagebox.showinfo("Export Successful", f"Attendance spreadsheet saved to:\n{file_path}")
            except Exception as e:
                messagebox.showerror("Export Error", f"Failed to save document:\n{e}")

    # ==========================================
    # TAB 5: SETTINGS & PRIVACY
    # ==========================================
    def create_settings_frame(self):
        frame = ctk.CTkFrame(self.workspace, fg_color="transparent")
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=1) # Controls
        frame.grid_columnconfigure(1, weight=1) # Privacy Notice
        
        # Left Panel (Settings Actions)
        settings_panel = ctk.CTkFrame(frame)
        settings_panel.grid(row=0, column=0, padx=(0, 10), pady=0, sticky="nsew")
        settings_panel.grid_columnconfigure(0, weight=1)
        
        lbl_set_title = ctk.CTkLabel(settings_panel, text="Biometric Settings & Database Tools", font=ctk.CTkFont(size=16, weight="bold"))
        lbl_set_title.grid(row=0, column=0, padx=20, pady=(20, 15), sticky="w")
        
        # Threshold Slider
        lbl_thresh = ctk.CTkLabel(settings_panel, text="Face ID Cosine Match Confidence Threshold:", font=ctk.CTkFont(size=13, weight="bold"))
        lbl_thresh.grid(row=1, column=0, padx=20, pady=(10, 2), sticky="w")
        
        self.lbl_thresh_val = ctk.CTkLabel(settings_panel, text=f"Value: {self.threshold:.3f} (Standard)", font=ctk.CTkFont(size=12, slant="italic"))
        self.lbl_thresh_val.grid(row=2, column=0, padx=20, pady=(0, 5), sticky="w")
        
        self.slider_thresh = ctk.CTkSlider(
            settings_panel, from_=0.20, to=0.60, 
            command=self.update_threshold_slider
        )
        self.slider_thresh.set(self.threshold)
        self.slider_thresh.grid(row=3, column=0, padx=20, pady=(0, 20), sticky="ew")
        
        # Delete Student Panel
        lbl_del_title = ctk.CTkLabel(settings_panel, text="Quick Erasure Shortcut:", font=ctk.CTkFont(size=13, weight="bold"))
        lbl_del_title.grid(row=4, column=0, padx=20, pady=(10, 2), sticky="w")
        
        # ComboBox to select student to delete
        self.student_del_combobox = ctk.CTkComboBox(settings_panel, values=[], height=35)
        self.student_del_combobox.grid(row=5, column=0, padx=20, pady=(0, 10), sticky="ew")
        
        btn_delete_stud = ctk.CTkButton(
            settings_panel, text="❌ Delete Student Record & Wipe Biometrics",
            command=self.delete_student_record,
            fg_color="#A30000", hover_color="#C20000", height=35
        )
        btn_delete_stud.grid(row=6, column=0, padx=20, pady=(0, 25), sticky="ew")
        
        return_warning = ctk.CTkLabel(
            settings_panel, 
            text="⚠️ Warning: Deleting a student permanently erases\ntheir facial identity embeddings.", 
            text_color="#FF9500", font=ctk.CTkFont(size=11), justify="left"
        )
        return_warning.grid(row=7, column=0, padx=20, pady=5, sticky="w")
        
        # Right Panel (Privacy policy disclosure)
        privacy_panel = ctk.CTkFrame(frame)
        privacy_panel.grid(row=0, column=1, padx=(10, 0), pady=0, sticky="nsew")
        privacy_panel.grid_columnconfigure(0, weight=1)
        privacy_panel.grid_rowconfigure(2, weight=1)
        
        lbl_priv_title = ctk.CTkLabel(privacy_panel, text="Privacy & Data Security Policy", font=ctk.CTkFont(size=16, weight="bold"))
        lbl_priv_title.grid(row=0, column=0, padx=20, pady=(20, 15), sticky="w")
        
        privacy_statement = (
            "This Smart Attendance System implements high security and strict privacy-by-design standards:\n\n"
            "1. NO Raw Image Storage:\n"
            "   During enrollment, the camera takes a photo to generate a mathematical vector. "
            "Only the 128-dimensional embedding (an array of numbers) is saved in the database. "
            "Raw image pixels are immediately discarded. It is mathematically impossible to reconstruct "
            "a face image from this numeric representation.\n\n"
            "2. 100% Local Processing:\n"
            "   All operations (face detection, alignment, embedding extraction, and matching) execute locally on this hardware. "
            "No internet connectivity is required. Your biometric signatures are never uploaded to the cloud or shared with third parties.\n\n"
            "3. Absolute Consent & Right-to-Erasure:\n"
            "   Biometric enrollment is optional. Students can request to view, modify, or permanently delete "
            "their profiles. Deletion wipes their biometrics instantly, preventing any future identification."
        )
        
        self.privacy_textbox = ctk.CTkTextbox(privacy_panel, font=ctk.CTkFont(size=12, family="Inter"))
        self.privacy_textbox.grid(row=2, column=0, padx=20, pady=(0, 20), sticky="nsew")
        self.privacy_textbox.insert("0.0", privacy_statement)
        self.privacy_textbox.configure(state="disabled")
        
        return frame

    def update_threshold_slider(self, val):
        self.threshold = float(val)
        self.lbl_thresh_val.configure(text=f"Value: {self.threshold:.3f} " + 
                                           ("(Sensitive)" if self.threshold < 0.35 
                                            else "(Strict)" if self.threshold > 0.42 
                                            else "(Standard)"))

    def refresh_student_listbox(self):
        # Load students
        self.enrolled_students = database.get_enrolled_students()
        student_strings = [f"{s['student_id']} - {s['name']} [{s['department']}]" for s in self.enrolled_students]
        
        self.student_del_combobox.configure(values=student_strings)
        if student_strings:
            self.student_del_combobox.set(student_strings[0])
        else:
            self.student_del_combobox.set("No enrolled students")

    def delete_student_record(self):
        selection = self.student_del_combobox.get()
        if not selection or selection == "No enrolled students":
            return
            
        student_id = selection.split(" - ")[0].strip()
        
        # Confirm Delete Dialog
        confirm = messagebox.askyesno(
            "Confirm Delete", 
            f"Are you sure you want to permanently delete student {student_id} and all related face ID features?"
        )
        
        if confirm:
            try:
                database.delete_student(student_id)
                self.log_event(f"Deleted student biometrics: {student_id}")
                
                # Delete profile photo
                project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                img_path = os.path.join(project_root, "data", "profiles", f"{student_id}.jpg")
                if os.path.exists(img_path):
                    os.remove(img_path)
                
                # Refresh cache
                self.enrolled_students = database.get_enrolled_students()
                self.refresh_student_listbox()
                self.update_stats()
                
                messagebox.showinfo("Deleted", f"Successfully erased biometric profile for ID: {student_id}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to delete student record:\n{e}")

    # Clean camera exit
    def destroy(self):
        self.stop_camera()
        super().destroy()
