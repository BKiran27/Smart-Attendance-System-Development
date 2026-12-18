import os
import numpy as np
try:
    import sounddevice as sd
except Exception:
    sd = None
from scipy.io import wavfile
import speech_recognition as sr

def get_default_voiceprints_dir():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    vp_dir = os.path.join(project_root, "data", "voiceprints")
    os.makedirs(vp_dir, exist_ok=True)
    return vp_dir

def record_audio(duration, filename, fs=16000):
    """
    Records mono audio from the system microphone using sounddevice
    and saves to a 16-bit PCM WAV file.
    """
    if sd is None:
        print("Error recording audio: sounddevice / PortAudio is not available in this environment.")
        return False
    try:
        print(f"Recording {duration}s to {filename}...")
        # Record mono int16 audio
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
        sd.wait() # Wait until recording is done
        wavfile.write(filename, fs, recording)
        print("Recording finished.")
        return True
    except Exception as e:
        print(f"Error recording audio: {e}")
        return False

def transcribe_audio(file_path):
    """
    Transcribes a WAV audio file using the SpeechRecognition package.
    Uses Google Web Speech API (free, keyless).
    """
    r = sr.Recognizer()
    try:
        with sr.AudioFile(file_path) as source:
            # Adjust for ambient noise and record
            audio_data = r.record(source)
            # Perform STT
            text = r.recognize_google(audio_data)
            return text
    except sr.UnknownValueError:
        print("STT: Speech could not be understood.")
        return None
    except sr.RequestError as e:
        print(f"STT: Request error from Google service; {e}")
        return None
    except Exception as e:
        print(f"STT Exception: {e}")
        return None

def extract_voice_features(file_path, num_bands=20):
    """
    Computes a simplified Mel-style log-spaced spectrogram energy fingerprint.
    Returns:
        features: Normalized 1D numpy array of size `num_bands` (unit L2 norm).
    """
    try:
        fs, data = wavfile.read(file_path)
        
        # Select first channel if stereo
        if len(data.shape) > 1:
            data = data[:, 0]
            
        # Normalize signal to [-1.0, 1.0]
        data = data.astype(np.float32)
        max_val = np.max(np.abs(data))
        if max_val > 0:
            data = data / max_val
            
        # Frame signal
        frame_size = 512
        overlap = 256
        step = frame_size - overlap
        
        num_frames = (len(data) - frame_size) // step + 1
        if num_frames <= 0:
            return np.zeros(num_bands, dtype=np.float32)
            
        # Hamming window
        window = np.hamming(frame_size)
        spectrogram = []
        
        for i in range(num_frames):
            frame = data[i*step : i*step + frame_size] * window
            fft_mag = np.abs(np.fft.rfft(frame))
            spectrogram.append(fft_mag)
            
        spectrogram = np.array(spectrogram) # Shape (num_frames, 257)
        
        # Calculate log-spaced frequency bands energy
        # 257 bins represent frequencies 0 to fs/2 (e.g. 8000Hz).
        indices = np.geomspace(1, 257, num_bands + 1, dtype=int)
        indices = np.clip(indices - 1, 0, 256) # 0-indexed
        
        features = []
        for start, end in zip(indices[:-1], indices[1:]):
            if start == end:
                end = start + 1
            # Compute average spectral energy in this frequency band
            band_energy = np.mean(spectrogram[:, start:end])
            features.append(band_energy)
            
        features = np.array(features, dtype=np.float32)
        
        # Normalize to unit L2 norm
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
            
        return features
    except Exception as e:
        print(f"Error extracting voice features: {e}")
        return np.zeros(num_bands, dtype=np.float32)

def enroll_student_voice(student_id, sample_files):
    """
    Enrolls a student's voice by averaging features of multiple WAV files
    and saving the voiceprint as a `.npy` file.
    """
    features_list = []
    for f in sample_files:
        feats = extract_voice_features(f)
        if np.any(feats):
            features_list.append(feats)
            
    if not features_list:
        return False, "Failed to extract clean acoustic features from any sample."
        
    # Average the voice prints
    avg_voiceprint = np.mean(features_list, axis=0)
    
    # Re-normalize to unit norm
    norm = np.linalg.norm(avg_voiceprint)
    if norm > 0:
        avg_voiceprint = avg_voiceprint / norm
        
    # Save voiceprint file
    vp_dir = get_default_voiceprints_dir()
    save_path = os.path.join(vp_dir, f"{student_id}.npy")
    np.save(save_path, avg_voiceprint)
    
    return True, save_path

def verify_voice(student_id, query_file_path, threshold=0.70):
    """
    Compares query voice features against the student's enrolled voiceprint.
    Returns:
        is_verified: True/False
        score: Cosine similarity score
    """
    vp_dir = get_default_voiceprints_dir()
    vp_path = os.path.join(vp_dir, f"{student_id}.npy")
    
    if not os.path.exists(vp_path):
        return False, 0.0
        
    try:
        # Load enrolled voiceprint
        enrolled_voiceprint = np.load(vp_path)
        # Extract features from query WAV file
        query_features = extract_voice_features(query_file_path)
        
        # Calculate Cosine Similarity (simply dot product since both are normalized unit vectors)
        score = float(np.dot(enrolled_voiceprint, query_features))
        
        is_verified = score >= threshold
        return is_verified, score
    except Exception as e:
        print(f"Error during voice verification: {e}")
        return False, 0.0
