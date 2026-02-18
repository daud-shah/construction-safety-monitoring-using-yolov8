"""
Construction Safety Monitoring System - PPE Detection GUI
Author: Anwarzeb Khan
Description: Real-time PPE (Helmet & Vest) detection using YOLOv8
"""

import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
import numpy as np
from datetime import datetime
import os

class PPEDetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Construction Safety Monitoring - PPE Detection System")
        self.root.geometry("1400x800")
        self.root.configure(bg="#2c3e50")
        
        # Model Configuration
        self.model_path = r"D:\MY WORK\FYP_project\construction sefty monitoring project\best.pt"  # Change this to your model path
        self.model = None
        self.load_model()
        
        # Video/Image variables
        self.cap = None
        self.is_running = False
        self.current_frame = None
        
        # Detection classes - Your actual model classes
        self.class_names = {
            0: 'Glass', 1: 'Helmet', 2: 'Mask', 3: 'No-Helmet', 
            4: 'Vest', 5: 'hand_glove', 6: 'hand_noglove', 
            7: 'no mask', 8: 'no vest', 9: 'safety boot', 10: 'worker'
        }
        
        # Violation log
        self.violation_log = []
        
        # Build GUI
        self.create_widgets()
        
    def load_model(self):
        """Load YOLOv8 model"""
        try:
            self.model = YOLO(self.model_path)
            print(f"✓ Model loaded successfully: {self.model_path}")
        except Exception as e:
            messagebox.showerror("Model Error", f"Failed to load model: {str(e)}\nPlease check model path!")
            
    def create_widgets(self):
        """Create GUI components"""
        
        # Header Frame
        header_frame = tk.Frame(self.root, bg="#34495e", height=80)
        header_frame.pack(fill=tk.X, pady=(0, 10))
        
        title_label = tk.Label(
            header_frame, 
            text="🏗️ Construction Safety Monitoring System",
            font=("Arial", 24, "bold"),
            bg="#34495e",
            fg="white"
        )
        title_label.pack(pady=20)
        
        # Main container
        main_container = tk.Frame(self.root, bg="#2c3e50")
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Left Panel - Controls
        control_panel = tk.Frame(main_container, bg="#34495e", width=300)
        control_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        # Control buttons
        tk.Label(
            control_panel, 
            text="Input Source", 
            font=("Arial", 14, "bold"),
            bg="#34495e",
            fg="white"
        ).pack(pady=(20, 10))
        
        self.btn_image = tk.Button(
            control_panel,
            text="📷 Select Image",
            command=self.select_image,
            font=("Arial", 12),
            bg="#3498db",
            fg="white",
            width=20,
            height=2,
            cursor="hand2"
        )
        self.btn_image.pack(pady=10)
        
        self.btn_video = tk.Button(
            control_panel,
            text="🎥 Select Video",
            command=self.select_video,
            font=("Arial", 12),
            bg="#3498db",
            fg="white",
            width=20,
            height=2,
            cursor="hand2"
        )
        self.btn_video.pack(pady=10)
        
        self.btn_webcam = tk.Button(
            control_panel,
            text="📹 Live Camera",
            command=self.start_webcam,
            font=("Arial", 12),
            bg="#2ecc71",
            fg="white",
            width=20,
            height=2,
            cursor="hand2"
        )
        self.btn_webcam.pack(pady=10)
        
        self.btn_stop = tk.Button(
            control_panel,
            text="⏹️ Stop",
            command=self.stop_detection,
            font=("Arial", 12),
            bg="#e74c3c",
            fg="white",
            width=20,
            height=2,
            cursor="hand2",
            state=tk.DISABLED
        )
        self.btn_stop.pack(pady=10)
        
        # Separator
        separator = tk.Frame(control_panel, height=2, bg="#7f8c8d")
        separator.pack(fill=tk.X, pady=20)
        
        # Statistics Panel
        tk.Label(
            control_panel,
            text="Detection Statistics",
            font=("Arial", 14, "bold"),
            bg="#34495e",
            fg="white"
        ).pack(pady=(10, 10))
        
        self.stats_frame = tk.Frame(control_panel, bg="#2c3e50")
        self.stats_frame.pack(fill=tk.X, padx=10)
        
        self.lbl_persons = tk.Label(
            self.stats_frame,
            text="Workers: 0",
            font=("Arial", 11),
            bg="#2c3e50",
            fg="#ecf0f1"
        )
        self.lbl_persons.pack(anchor=tk.W, pady=5)
        
        self.lbl_helmets = tk.Label(
            self.stats_frame,
            text="Helmets: 0",
            font=("Arial", 11),
            bg="#2c3e50",
            fg="#ecf0f1"
        )
        self.lbl_helmets.pack(anchor=tk.W, pady=5)
        
        self.lbl_vests = tk.Label(
            self.stats_frame,
            text="Vests: 0",
            font=("Arial", 11),
            bg="#2c3e50",
            fg="#ecf0f1"
        )
        self.lbl_vests.pack(anchor=tk.W, pady=5)
        
        self.lbl_violations = tk.Label(
            self.stats_frame,
            text="Violations: 0",
            font=("Arial", 11, "bold"),
            bg="#2c3e50",
            fg="#e74c3c"
        )
        self.lbl_violations.pack(anchor=tk.W, pady=5)
        
        # Right Panel - Display
        display_panel = tk.Frame(main_container, bg="#34495e")
        display_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Video display
        self.canvas = tk.Canvas(display_panel, bg="#1a1a1a", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Alert label
        self.alert_label = tk.Label(
            display_panel,
            text="",
            font=("Arial", 16, "bold"),
            bg="#34495e",
            fg="#e74c3c",
            height=2
        )
        self.alert_label.pack(fill=tk.X, padx=10, pady=(0, 10))
        
    def select_image(self):
        """Select and process single image"""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if file_path:
            self.stop_detection()
            self.process_image(file_path)
            
    def select_video(self):
        """Select and process video file"""
        file_path = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
        )
        
        if file_path:
            self.stop_detection()
            self.process_video(file_path)
            
    def start_webcam(self):
        """Start live webcam detection"""
        self.stop_detection()
        self.process_video(0)  # 0 = default webcam
        
    def process_image(self, image_path):
        """Process single image"""
        try:
            # Read image
            frame = cv2.imread(image_path)
            if frame is None:
                messagebox.showerror("Error", "Failed to load image!")
                return
            
            # Run detection
            annotated_frame = self.detect_ppe(frame)
            
            # Display
            self.display_frame(annotated_frame)
            
        except Exception as e:
            messagebox.showerror("Error", f"Image processing failed: {str(e)}")
            
    def process_video(self, source):
        """Process video or webcam"""
        try:
            self.cap = cv2.VideoCapture(source)
            
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Failed to open video source!")
                return
            
            self.is_running = True
            self.btn_stop.config(state=tk.NORMAL)
            self.btn_image.config(state=tk.DISABLED)
            self.btn_video.config(state=tk.DISABLED)
            self.btn_webcam.config(state=tk.DISABLED)
            
            self.run_detection()
            
        except Exception as e:
            messagebox.showerror("Error", f"Video processing failed: {str(e)}")
            self.stop_detection()
            
    def run_detection(self):
        """Main detection loop for video"""
        if self.is_running and self.cap is not None:
            ret, frame = self.cap.read()
            
            if ret:
                # Run detection
                annotated_frame = self.detect_ppe(frame)
                
                # Display
                self.display_frame(annotated_frame)
                
                # Continue loop
                self.root.after(10, self.run_detection)
            else:
                self.stop_detection()
                messagebox.showinfo("Info", "Video ended")
                
    def detect_ppe(self, frame):
        """Run YOLOv8 detection and check PPE compliance"""
        
        # Run inference
        results = self.model(frame, conf=0.5, iou=0.4)
        
        # Get detections
        boxes = results[0].boxes
        
        # Count detections
        worker_count = 0
        helmet_count = 0
        vest_count = 0
        no_helmet_count = 0
        no_vest_count = 0
        no_mask_count = 0
        
        # Store worker bounding boxes to check PPE association
        workers = []
        helmets = []
        vests = []
        no_helmets = []
        no_vests = []
        
        # Parse detections
        for box in boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            class_name = self.class_names.get(cls, 'Unknown')
            
            # Worker detection
            if cls == 10:  # worker
                worker_count += 1
                workers.append((x1, y1, x2, y2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                cv2.putText(frame, f'Worker {conf:.2f}', (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Helmet (safe)
            elif cls == 1:  # Helmet
                helmet_count += 1
                helmets.append((x1, y1, x2, y2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f'Helmet {conf:.2f}', (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # No Helmet (violation)
            elif cls == 3:  # No-Helmet
                no_helmet_count += 1
                no_helmets.append((x1, y1, x2, y2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame, f'NO HELMET! {conf:.2f}', (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Vest (safe)
            elif cls == 4:  # Vest
                vest_count += 1
                vests.append((x1, y1, x2, y2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(frame, f'Vest {conf:.2f}', (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            
            # No Vest (violation)
            elif cls == 8:  # no vest
                no_vest_count += 1
                no_vests.append((x1, y1, x2, y2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame, f'NO VEST! {conf:.2f}', (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # No Mask (violation)
            elif cls == 7:  # no mask
                no_mask_count += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame, f'NO MASK! {conf:.2f}', (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Other PPE items (display only)
            elif cls in [0, 2, 5, 6, 9]:  # Glass, Mask, gloves, boots
                color = (0, 255, 0) if cls in [0, 2, 5, 9] else (255, 0, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f'{class_name} {conf:.2f}', (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Calculate total violations
        total_violations = no_helmet_count + no_vest_count + no_mask_count
        
        # Check violations
        violation_messages = self.check_violations(
            workers, helmets, vests, no_helmets, no_vests, 
            no_helmet_count, no_vest_count, no_mask_count
        )
        
        # Update statistics
        self.update_stats(worker_count, helmet_count, vest_count, total_violations)
        
        # Draw violation warnings on frame
        if total_violations > 0:
            cv2.putText(frame, f'⚠️ VIOLATIONS: {total_violations}', (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        else:
            cv2.putText(frame, '✓ All PPE Compliant', (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        return frame
    
    def check_violations(self, workers, helmets, vests, no_helmets, no_vests, 
                        no_helmet_count, no_vest_count, no_mask_count):
        """Check PPE violations and generate alerts"""
        alert_msg = ""
        
        # Direct violations detected by model
        if no_helmet_count > 0:
            alert_msg += f"⚠️ {no_helmet_count} WORKER(S) WITHOUT HELMET! "
            
        if no_vest_count > 0:
            alert_msg += f"⚠️ {no_vest_count} WORKER(S) WITHOUT VEST! "
            
        if no_mask_count > 0:
            alert_msg += f"⚠️ {no_mask_count} WORKER(S) WITHOUT MASK! "
        
        # Additional check: workers without nearby helmets/vests
        for worker in workers:
            has_helmet = self.check_overlap(worker, helmets)
            has_vest = self.check_overlap(worker, vests)
            
            if not has_helmet and no_helmet_count == 0:
                alert_msg += "⚠️ WORKER WITHOUT HELMET DETECTED! "
                
            if not has_vest and no_vest_count == 0:
                alert_msg += "⚠️ WORKER WITHOUT VEST DETECTED! "
        
        # Update alert label
        if alert_msg:
            self.alert_label.config(text=alert_msg, fg="#e74c3c")
            # Log violation
            self.log_violation(alert_msg)
        else:
            self.alert_label.config(text="✓ All workers wearing proper PPE", fg="#2ecc71")
        
        return alert_msg
    
    def check_overlap(self, person_box, ppe_boxes):
        """Check if person bounding box overlaps with any PPE box"""
        px1, py1, px2, py2 = person_box
        
        for ppe_box in ppe_boxes:
            ex1, ey1, ex2, ey2 = ppe_box
            
            # Check intersection
            if not (ex2 < px1 or ex1 > px2 or ey2 < py1 or ey1 > py2):
                return True
        
        return False
    
    def log_violation(self, message):
        """Log violation with timestamp"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] {message}"
        self.violation_log.append(log_entry)
        
        # Save to file
        with open("violation_log.txt", "a") as f:
            f.write(log_entry + "\n")
    
    def update_stats(self, workers, helmets, vests, violations):
        """Update statistics display"""
        self.lbl_persons.config(text=f"Workers: {workers}")
        self.lbl_helmets.config(text=f"Helmets: {helmets}")
        self.lbl_vests.config(text=f"Vests: {vests}")
        self.lbl_violations.config(text=f"Violations: {violations}")
        
    def display_frame(self, frame):
        """Display frame on canvas"""
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize to fit canvas
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width > 1 and canvas_height > 1:
            frame_resized = cv2.resize(frame_rgb, (canvas_width, canvas_height))
            
            # Convert to PhotoImage
            img = Image.fromarray(frame_resized)
            img_tk = ImageTk.PhotoImage(image=img)
            
            # Update canvas
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
            self.canvas.image = img_tk
    
    def stop_detection(self):
        """Stop video detection"""
        self.is_running = False
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        self.btn_stop.config(state=tk.DISABLED)
        self.btn_image.config(state=tk.NORMAL)
        self.btn_video.config(state=tk.NORMAL)
        self.btn_webcam.config(state=tk.NORMAL)
        self.alert_label.config(text="")
        
    def on_closing(self):
        """Handle window close event"""
        self.stop_detection()
        self.root.destroy()

# Main execution
if __name__ == "__main__":
    root = tk.Tk()
    app = PPEDetectionGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()