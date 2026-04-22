import pandas as pd
import numpy as np
import matplotlib.pyplot as plt # Ensure plt is imported

# Assuming IMAGE_HEIGHT and IMAGE_WIDTH are globally available (e.g., 128)
IMAGE_HEIGHT = 128
IMAGE_WIDTH = 128

## --- FUNCTION: CLASSIFICATION PIPELINE (STEP 4 & 5) ---

def run_classification_pipeline(X_gallery, y_gallery, X_probe, y_probe, n_components):
    """
    Runs PCA for dimensionality reduction and KNN for Rank-1 Identification.
    Returns: accuracy, y_pred, y_probe, indices, distances, X_gallery, X_probe
    """
    
    # --- PCA Dimensionality Check ---
    max_components = min(X_gallery.shape[0], X_gallery.shape[1])
    if n_components > max_components:
        n_components = max_components
        print(f"\n! WARNING: n_components adjusted to max ({n_components}) to prevent error.")
    
    print(f"\nRunning Classification Pipeline with PCA ({n_components} components)...")

    # --- 1. Dimensionality Reduction (PCA) ---
    pca = PCA(n_components=n_components)
    
    X_gallery_pca = pca.fit_transform(X_gallery)
    X_probe_pca = pca.transform(X_probe)
    
    print(f"   Reduced dimensions: {X_gallery_pca.shape[1]} (from {X_gallery.shape[1]})")
    
    # --- 2. Feature Matching (K-Nearest Neighbors, k=1) ---
    nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
    nn.fit(X_gallery_pca, y_gallery) 
    
    distances, indices = nn.kneighbors(X_probe_pca)
    
    y_pred = [y_gallery[i[0]] for i in indices]
    
    # --- 3. Evaluation ---
    accuracy = accuracy_score(y_probe, y_pred)
    
    print("\n**EVALUATION SUMMARY**")
    print(f"Total Probe Samples Tested: {len(y_probe)}")
    print(f"Rank-1 Identification Accuracy: **{accuracy * 100:.2f}%**")
    
    # Return all necessary data for detailed reporting
    return accuracy, y_pred, y_probe, indices, distances.flatten(), X_gallery, X_probe

# --- FUNCTION: INDIVIDUAL RESULT REPORTING (Re-included for completeness) ---
# NOTE: The table reporting uses the emojis, but they will display correctly in the notebook text output.
# The warning only affects Matplotlib plots.

def report_individual_results(y_probe, y_pred, distances):
    """
    Constructs a detailed report table for all 16 predictions, including matching score.
    """
    results = []
    
    seq_map = {0: 'nm-02', 1: 'bg-01'} 
    
    for i, (actual, predicted, dist) in enumerate(zip(y_probe, y_pred, distances)):
        sequence_type = seq_map[i % 2]
        is_correct = "CORRECT (✅)" if actual == predicted else f"INCORRECT (❌)"
        
        results.append({
            'Probe #': i + 1,
            'Actual ID': actual,
            'Sequence Type': sequence_type,
            'Predicted ID': predicted,
            'Distance (Score)': f"{dist:.4f}",
            'Result': is_correct,
        })

    print("\n--- INDIVIDUAL PROBE SAMPLE RESULTS (16 TOTAL) ---")
    df = pd.DataFrame(results)
    
    print(df.to_markdown(index=False))
    print("\n*Note: 'Distance (Score)' is the Euclidean distance in the PCA space. Lower score means better match.")
    

# --- FUNCTION: VISUALIZE MATCHING RESULTS ---

def visualize_matching_results(X_probe, X_gallery, y_probe, y_pred, indices):
    """
    Visualizes ALL 16 Probe GEIs next to their closest matching Gallery GEIs.
    """
    
    num_plots = len(X_probe) # This will be 16
    
    print(f"\n--- VISUALIZING ALL {num_plots} MATCHING RESULTS (Probe vs. Predicted Gallery) ---")
    
    # Create a 16x2 grid for all comparisons
    fig, axes = plt.subplots(num_plots, 2, figsize=(8, 3 * num_plots))
    
    # Iterate through all 16 Probe indices (0 to 15)
    for probe_idx in range(num_plots):
        
        # 1. Probe Image (The Test Sample)
        probe_gei = X_probe[probe_idx].reshape(IMAGE_HEIGHT, IMAGE_WIDTH)
        
        # 2. Matching Gallery Image (The Prediction)
        match_idx = indices[probe_idx][0] 
        matched_gallery_gei = X_gallery[match_idx].reshape(IMAGE_HEIGHT, IMAGE_WIDTH)

        actual_id = y_probe[probe_idx]
        predicted_id = y_pred[probe_idx]
        is_match = (actual_id == predicted_id)
        
        # Left side: Probe Image
        axes[probe_idx, 0].imshow(probe_gei, cmap='gray')
        axes[probe_idx, 0].set_title(f"PROBE #{probe_idx + 1} (Test): Subject {actual_id}", fontsize=10)
        axes[probe_idx, 0].axis('off')
        
        # Right side: Closest Gallery Match (Prediction)
        color = 'green' if is_match else 'red'
        
        # --- FIX APPLIED HERE: Using text instead of emoji ---
        match_status = "SUCCESS (Correct)" if is_match else "FAILURE (Incorrect)"
        
        axes[probe_idx, 1].imshow(matched_gallery_gei, cmap='gray')
        
        axes[probe_idx, 1].set_title(f"MATCH: {match_status} -> Pred {predicted_id}", color=color, fontsize=10)
        axes[probe_idx, 1].axis('off')

    plt.tight_layout()
    plt.show()


# --- EXECUTION: STEP 4 & 5 ---

if 'X_gal' in locals() and len(X_gal) > 0:
    PCA_COMPONENTS = 7
    
    accuracy, y_pred, y_probe, indices, distances, X_gallery, X_probe = run_classification_pipeline(
        X_gal, y_gal, X_prob, y_prob, n_components=PCA_COMPONENTS
    )
    
    # 1. Show the detailed table of results with matching scores
    report_individual_results(y_probe, y_pred, distances)
    
    # 2. Show the visual comparison of ALL 16 cases (without emojis in plot titles)
    visualize_matching_results(X_prob, X_gallery, y_probe, y_pred, indices)
    
    print("\n--- Lab Conclusion ---")
    print("The complete visual report clearly demonstrates the performance of the GEI feature and the KNN classifier across all testing conditions.")
else:
    print("\n⚠️ **Warning.** Please ensure you have run Step 2 & 3 and successfully created the X_gal/X_prob arrays.")