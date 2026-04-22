import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score

# Constants for normalization (standard GEI size)
IMAGE_HEIGHT = 128 
IMAGE_WIDTH = 128
TARGET_VIEW_ANGLE = '090' 

# !!! KAGGLE DATA PATH - SPECIFICALLY MAPPED TO YOUR STRUCTURE !!!
DATA_ROOT = '/kaggle/input/casia-b/output/'

# --- FUNCTION: LOAD DATA (STEP 1) ---
def load_gait_data(root_dir, target_subjects=8):
    """
    Loads pre-processed silhouette images (PNG frames) from the disk, 
    adapted for the specific CASIA-B structure.
    
    Returns: gait_data dictionary, and a dictionary of loaded filenames for reporting.
    """
    gait_data = {}
    loaded_filenames = {}
    if not os.path.exists(root_dir):
        print(f"ERROR: Data root directory not found: {root_dir}")
        return None, None

    print(f"Scanning directory: {root_dir}")
    print(f"Expected Subject Folder Structure: [Subject ID]/[Sequence ID]/{TARGET_VIEW_ANGLE}/")
    
    subject_count = 0
    # Iterate through subject folders (e.g., '001', '002')
    for subject_id in sorted(os.listdir(root_dir)):
        if subject_count >= target_subjects:
            break
            
        subject_path = os.path.join(root_dir, subject_id)
        if not os.path.isdir(subject_path) or subject_id.startswith('.'): continue
            
        gait_data[subject_id] = {}
        loaded_filenames[subject_id] = {}
        
        # Load only the required sequences: nm-01, nm-02, bg-01
        target_sequences = ['nm-01', 'nm-02', 'bg-01']
        found_sequences = 0
        
        for seq_id in target_sequences:
            sequence_path = os.path.join(subject_path, seq_id)
            if not os.path.isdir(sequence_path): continue
                
            view_angle_path = os.path.join(sequence_path, TARGET_VIEW_ANGLE)
            if not os.path.isdir(view_angle_path): continue
                
            silhouettes = []
            current_filenames = []
            
            # Load all PNG files (frames) in the sequence/view angle folder
            for filename in sorted(os.listdir(view_angle_path)):
                # Expected filename pattern: [Subject ID]-[Sequence ID]-[View Angle]-[Frame No].png
                if filename.startswith(f"{subject_id}-{seq_id}-{TARGET_VIEW_ANGLE}-") and filename.endswith('.png'):
                    img_path = os.path.join(view_angle_path, filename)
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE) 
                    
                    if img is not None:
                        resized_img = cv2.resize(img, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_LINEAR)
                        silhouettes.append(resized_img.astype(np.float32) / 255.0) 
                        current_filenames.append(filename)

            if silhouettes:
                gait_data[subject_id][seq_id] = silhouettes
                loaded_filenames[subject_id][seq_id] = current_filenames
                found_sequences += 1
        
        if found_sequences == len(target_sequences):
             subject_count += 1
        else:
            del gait_data[subject_id] 
            del loaded_filenames[subject_id]

    print(f"\nTotal Subjects Successfully Collected: {len(gait_data)}.")
    return gait_data, loaded_filenames

# --- FUNCTION: VISUALIZATION & REPORTING ---
def visualize_and_report_samples(gait_data, loaded_filenames, num_subjects_to_show=2):
    """
    Displays sample frames and reports file counts/names for the loaded sequences.
    """
    if not gait_data:
        return
        
    subjects_to_show = list(gait_data.keys())[:num_subjects_to_show]
    sequences_to_show = ['nm-01', 'nm-02', 'bg-01']
    
    print("\n--- DETAILED DATA LOADING REPORT ---")
    
    for sub_id in subjects_to_show:
        print(f"\n>>> Subject ID: {sub_id}")
        
        for seq_id in sequences_to_show:
            if seq_id in gait_data[sub_id]:
                frames = gait_data[sub_id][seq_id]
                filenames = loaded_filenames[sub_id][seq_id]
                
                print(f"  Sequence {seq_id}: {len(frames)} frames loaded.")
                print(f"    - Role: {'Gallery (Training)' if seq_id == 'nm-01' else 'Probe (Testing)'}")
                print(f"    - First 3 file names: {filenames[:3]}...")

    # --- VISUALIZATION PLOT (Same as before) ---
    fig, axes = plt.subplots(len(subjects_to_show), len(sequences_to_show), figsize=(15, 4 * len(subjects_to_show)))
    
    print("\n--- Sample Silhouette Frames (Visualizing Loaded Sequences) ---")
    
    for row_idx, sub_id in enumerate(subjects_to_show):
        for col_idx, seq_id in enumerate(sequences_to_show):
            ax = axes[row_idx] if len(subjects_to_show) == 1 else axes[row_idx, col_idx]
            
            if seq_id in gait_data[sub_id]:
                sample_frame = gait_data[sub_id][seq_id][0] 
                ax.imshow(sample_frame, cmap='gray')
                
                if seq_id == 'nm-01':
                    title = f"Sub {sub_id}: GALLERY ({seq_id}/{TARGET_VIEW_ANGLE})"
                else:
                    title = f"Sub {sub_id}: PROBE ({seq_id}/{TARGET_VIEW_ANGLE})"
                
                ax.set_title(title, fontsize=9)
                ax.axis('off')
            else:
                 ax.set_title(f"Sub {sub_id}: {seq_id}\n(Not Found)", fontsize=9)
                 ax.axis('off')

    plt.tight_layout()
    plt.show()

# --- EXECUTION: STEP 1 & VISUALIZATION ---
if __name__ == '__main__':
    # Returns gait_data (the images) and loaded_filenames (the metadata)
    gait_data, loaded_filenames = load_gait_data(DATA_ROOT, target_subjects=8)
    
    if gait_data and len(gait_data) > 0:
        visualize_and_report_samples(gait_data, loaded_filenames, num_subjects_to_show=2)
        print("\n--- REPOSITORIES FOR SUBSEQUENT STEPS ---")
        print("The variable **`gait_data`** (a dictionary of NumPy arrays) now holds the data for **Step 2 (Feature Extraction)**.")
        print("It contains all the silhouette frames, ready for GEI calculation.")
        print("\n✅ **Step 1: Data Collection Complete.**")
    else:
        print("\n❌ **Error in Step 1.** Please check your data path and file structure.")