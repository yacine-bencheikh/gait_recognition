
def calculate_gei(silhouettes):
    """
    Calculates the Gait Energy Image (GEI) by averaging the normalized silhouettes (frames).
    """
    if not silhouettes:
        return np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.uint8)

    # Stacks frames (H, W) into an array of shape (N_frames, H, W)
    stacked_silhouettes = np.stack(silhouettes, axis=0)
    # Calculates the mean along the frame dimension (axis=0) to get the GEI (H, W)
    gei = np.mean(stacked_silhouettes, axis=0) 
    gei = (gei * 255).astype(np.uint8) # Rescale back to 0-255 for display
    
    return gei
# 

## --- FUNCTION: DATA PREPARATION (STEP 3) ---

def prepare_data_for_ml(gait_data):
    """
    Calculates all 24 GEIs and splits them into Gallery (8 templates) and Probe (16 samples).
    """
    print("\nPreparing Data for Gallery (Training) and Probe (Testing)...")
    
    X_gallery = []  # Features
    y_gallery = []  # Labels
    X_probe = []    # Testing features
    y_probe = []    # Testing labels

    for subject_id, sequences in gait_data.items():
        
        # --- GALLERY (Training Template: nm-01) ---
        if 'nm-01' in sequences:
            # GEI calculation happens here for the Gallery
            gallery_gei = calculate_gei(sequences['nm-01'])
            X_gallery.append(gallery_gei.flatten()) # Flatten the 128x128 GEI into a 1D feature vector
            y_gallery.append(subject_id)
        
        # --- PROBE (Testing Samples: nm-02 and bg-01) ---
        for seq_id, silhouettes in sequences.items():
            if seq_id != 'nm-01': 
                # GEI calculation happens here for the Probes
                probe_gei = calculate_gei(silhouettes)
                X_probe.append(probe_gei.flatten())
                y_probe.append(subject_id)
                
    X_gallery_np = np.array(X_gallery)
    X_probe_np = np.array(X_probe)

    print(f"Total GEIs calculated: {len(X_gallery) + len(X_probe)} (8 + 16 = 24 total)")
    print(f"Gallery Templates (8 Identities): {len(X_gallery)} (Shape: {X_gallery_np.shape})")
    print(f"Probe Samples (16 Test GEIs): {len(X_probe)} (Shape: {X_probe_np.shape})")
    
    return X_gallery_np, np.array(y_gallery), X_probe_np, np.array(y_probe)

# --- FUNCTION: GEI VISUALIZATION (NEW) ---

def visualize_all_calculated_geis(X_gal, y_gal, X_prob, y_prob, num_subjects_to_show=2):
    """Visualizes the 3 GEIs calculated for the first N subjects."""
    
    print("\n--- VISUALIZING ALL 3 CALCULATED GEIS PER SUBJECT ---")
    
    subjects_to_show = y_gal[:num_subjects_to_show] # Get the IDs of the first 2 subjects
    
    # Locate the GEIs for the first two subjects
    gei_data = {}
    for sub_id in subjects_to_show:
        # Find index in Gallery (Training) set
        gal_idx = np.where(y_gal == sub_id)[0][0]
        gal_gei = X_gal[gal_idx].reshape(IMAGE_HEIGHT, IMAGE_WIDTH)
        
        # Find indices in Probe (Testing) set
        prob_indices = np.where(y_prob == sub_id)[0]
        
        # Assuming nm-02 is the first probe and bg-01 is the second
        nm02_gei = X_prob[prob_indices[0]].reshape(IMAGE_HEIGHT, IMAGE_WIDTH)
        bg01_gei = X_prob[prob_indices[1]].reshape(IMAGE_HEIGHT, IMAGE_WIDTH)
        
        gei_data[sub_id] = {'nm-01': gal_gei, 'nm-02': nm02_gei, 'bg-01': bg01_gei}


    fig, axes = plt.subplots(len(subjects_to_show), 3, figsize=(15, 4 * len(subjects_to_show)))
    
    for row_idx, sub_id in enumerate(subjects_to_show):
        axes[row_idx, 0].imshow(gei_data[sub_id]['nm-01'], cmap='gray')
        axes[row_idx, 0].set_title(f"Sub {sub_id}: GALLERY (nm-01)", fontsize=10)
        axes[row_idx, 0].axis('off')
        
        axes[row_idx, 1].imshow(gei_data[sub_id]['nm-02'], cmap='gray')
        axes[row_idx, 1].set_title(f"Sub {sub_id}: PROBE (nm-02)", fontsize=10)
        axes[row_idx, 1].axis('off')

        axes[row_idx, 2].imshow(gei_data[sub_id]['bg-01'], cmap='gray')
        axes[row_idx, 2].set_title(f"Sub {sub_id}: PROBE (bg-01 - Bag)", fontsize=10)
        axes[row_idx, 2].axis('off')

    plt.tight_layout()
    plt.show()


# --- EXECUTION: STEP 2 & 3 ---
if 'gait_data' in locals() and gait_data and len(gait_data) > 0:
    
    # 1. Calculate all 24 GEIs and split them into X_gal (8) and X_prob (16)
    X_gal, y_gal, X_prob, y_prob = prepare_data_for_ml(gait_data)
    
    # 2. Visualize the results for the first two subjects
    if len(X_gal) >= 2:
        visualize_all_calculated_geis(X_gal, y_gal, X_prob, y_prob, num_subjects_to_show=2)
    
    print("\n✅ **Step 2 & 3: Feature Extraction and Preparation Complete.**")
    print("The 24 GEIs have been calculated and flattened into 1D feature vectors.")
    print("The final feature vectors, X_gal and X_prob, are ready for classification.")