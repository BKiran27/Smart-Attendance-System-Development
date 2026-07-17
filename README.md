# Smart Attendance System using Face Recognition

An intermediate-level, privacy-by-design desktop application built using Python, OpenCV, and CustomTkinter to automate attendance tracking using Face Identification. 

This system leverages deep learning models running 100% locally on the CPU to detect faces, align them, extract features, and mark attendance in a local SQLite database without uploading any biometric data to the cloud.

---

## Key Features

- **Real-Time Identification**: Detects and identifies faces at 30 FPS through the webcam feed.
- **Biometric Enrollment**: Quick enrollment form to record new students. Automatically checks for multiple or missing faces to ensure high-quality biometric data.
- **Smart Duplicate Prevention**: Ensures attendance is logged at most once per student per day, preventing multiple records for the same scan.
- **Attendance Spreadsheet Export**: Review logs in a modern table view, filter by date, and export to `.csv` or Excel `.xlsx` spreadsheets.
- **Modern User Interface**: Responsive dark-mode dashboard built with `CustomTkinter` and styled tables.
- **Privacy by Design**: Secure local SQLite database, 128-dimensional biometric mathematical hashes (embeddings) instead of raw image files, and an instant deletion/right-to-erasure tool.

---

## Machine Learning Architecture

The system avoids heavy dependencies (like TensorFlow or PyTorch) by using OpenCV's built-in **Deep Neural Network (DNN)** module to run pre-trained ONNX models:

1. **Face Detection (YuNet)**:
   - A fast and lightweight CNN-based detector optimized for real-time edge face detection.
   - Detects face bounding boxes and 5 key facial landmark points (eyes, nose tip, mouth corners) even under occlusion or poor lighting.
2. **Face Recognition & Alignment (SFace)**:
   - Uses the 5 landmarks detected by YuNet to align and crop the face to a standard size (112x112).
   - Extracts a **128-dimensional mathematical embedding** representing the facial features.
   - Uses **Cosine Similarity** to compare embeddings. If the similarity score is greater than the threshold (default `0.383`), the face is matched.

---

## Privacy & Security Considerations

Biometric data is highly sensitive. The application implements the following guardrails:
- **No Photo Storage**: During enrollment, the camera takes a temporary frame to calculate the 128D mathematical embedding. Once the embedding is calculated, the raw image is discarded and **never saved**. The database contains only numeric values (`float32`), which are virtually impossible to reverse-engineer to reconstruct the student's face.
- **100% Local Execution**: All models execute on the local CPU. No network requests are made, keeping biometric signatures safe from intercept.
- **Right to Erasure**: The settings menu includes an option to immediately delete a student and their biometrics from the system.

---

## Database Schema

Stored locally in `data/attendance.db` (SQLite):

### `students` Table
Stores student enrollment info and biometric hashes.
- `student_id` (TEXT, Primary Key): Roll Number / ID.
- `name` (TEXT): Student's full name.
- `department` (TEXT): Department/Major.
- `enroll_date` (TIMESTAMP): Time of enrollment.
- `face_embedding` (BLOB): The 128-dimensional float32 vector serialized to binary bytes.

### `attendance` Table
Logs scans.
- `id` (INTEGER, Primary Key Autoincrement)
- `student_id` (TEXT, Foreign Key referencing `students` on cascade delete)
- `timestamp` (TIMESTAMP): Exact time of identification.
- `status` (TEXT): Defaults to 'Present'.

---

## Installation & Setup

### Prerequisites
- Python 3.12, 3.13, or 3.14
- A working webcam

### Steps

1. **Clone or navigate to the directory**:
   ```bash
   cd smart-attendance-system
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - **Windows (PowerShell)**:
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **Windows (CMD)**:
     ```cmd
     .\venv\Scripts\activate.bat
     ```
   - **Linux/macOS**:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Run the Application**:
   ```bash
   python app.py
   ```
   *Note: On first launch, the application will automatically download the YuNet and SFace ONNX models (about 40MB total) from OpenCV Zoo to the `models/` directory.*

---

## How to Use

1. **Enroll Students**:
   - Go to the **Enroll Student** tab.
   - Enter their Student ID, Name, and select a Department.
   - Stand in front of the camera, ensuring the camera preview displays a green rectangle around your face.
   - Click **Capture & Enroll Biometrics**. A success message will appear and the form will reset.

2. **Run Real-Time Attendance**:
   - Switch to the **Real-Time Scanner** tab.
   - As students stand in front of the camera, the system will detect their face, match it against the database, and display their name and similarity score.
   - If recognized, their attendance is instantly logged in the database and shown in the session events console.
   - The bounding box turns green on a fresh scan and blue/orange if they have already been marked present for the day.

3. **View Logs and Export**:
   - Go to the **Attendance Logs** tab to search, filter by date, and view the list of logged students.
   - Click **Export Report** to save the records as an Excel file (`.xlsx`) or CSV.

4. **Adjust Thresholds**:
   - Navigate to **Settings & Privacy** to adjust the Cosine Match Threshold using the slider. A lower threshold is more sensitive (matches easily but higher risk of false positives); a higher threshold is stricter (requires closer match).
