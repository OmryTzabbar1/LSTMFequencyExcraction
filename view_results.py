"""
Quick viewer for generated visualizations.
"""

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

print("Loading visualizations...")

# List of visualization files
files = [
    'training_summary.png',
    'prediction_visualization.png',
    'signal_comparison.png'
]

# Check which files exist
existing_files = [f for f in files if os.path.exists(f)]

if not existing_files:
    print("No visualization files found!")
    print("Run create_visualizations.py first.")
else:
    print(f"Found {len(existing_files)} visualization(s)\n")

    # Display each image
    for i, filename in enumerate(existing_files, 1):
        print(f"{i}. Displaying: {filename}")

        # Read and display image
        img = mpimg.imread(filename)

        plt.figure(figsize=(16, 10))
        plt.imshow(img)
        plt.axis('off')
        plt.title(filename, fontsize=16, pad=20)
        plt.tight_layout()
        plt.show()

        print(f"   ✓ {filename} displayed")

    print("\n" + "="*60)
    print("All visualizations displayed!")
    print("="*60)
