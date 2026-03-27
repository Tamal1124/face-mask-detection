"""
============================================================
📥 Dataset Download Helper Script
============================================================
Downloads the Face Mask Detection dataset from Kaggle.

Prerequisites:
  1. Install kaggle: pip install kaggle
  2. Set up Kaggle API credentials:
     - Go to kaggle.com → Account → Create New API Token
     - Place kaggle.json in ~/.kaggle/ (Linux/Mac) or
       C:\\Users\\<username>\\.kaggle\\ (Windows)

Usage:
  python download_dataset.py

Alternative (Manual Download):
  1. Go to: https://www.kaggle.com/datasets/ashishjangra27/face-mask-12k-images-dataset
  2. Download and extract the dataset
  3. Organize into: dataset/with_mask/ and dataset/without_mask/
============================================================
"""

import os
import sys
import shutil
import zipfile


def download_from_kaggle():
    """
    Download the Face Mask Detection dataset from Kaggle.
    Requires kaggle API credentials to be configured.
    """
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("❌ Kaggle package not installed!")
        print("   Install with: pip install kaggle")
        print("   Then set up credentials: https://www.kaggle.com/docs/api")
        return False
    
    print("\n" + "=" * 60)
    print("📥 Downloading Face Mask Dataset from Kaggle...")
    print("=" * 60)
    
    try:
        api = KaggleApi()
        api.authenticate()
        
        # ── Download the dataset ──
        dataset_name = "ashishjangra27/face-mask-12k-images-dataset"
        download_dir = "kaggle_download"
        
        print(f"  📦 Dataset: {dataset_name}")
        print(f"  📂 Downloading to: {download_dir}/\n")
        
        api.dataset_download_files(dataset_name, path=download_dir, unzip=True)
        
        print("  ✅ Download complete!")
        
        # ── Organize the dataset ──
        organize_dataset(download_dir)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error downloading dataset: {e}")
        print("\n📋 Manual download instructions:")
        print_manual_instructions()
        return False


def organize_dataset(download_dir):
    """
    Organize the downloaded dataset into the expected structure.
    
    Expected output:
        dataset/
        ├── with_mask/      (images of people wearing masks)
        └── without_mask/   (images of people without masks)
    """
    print("\n  📁 Organizing dataset...")
    
    target_dir = "dataset"
    os.makedirs(os.path.join(target_dir, "with_mask"), exist_ok=True)
    os.makedirs(os.path.join(target_dir, "without_mask"), exist_ok=True)
    
    # ── Find and move images ──
    # The Kaggle dataset may have different folder structures
    # Common structures: Train/Test split or flat with_mask/without_mask
    
    moved_count = {"with_mask": 0, "without_mask": 0}
    
    for root, dirs, files in os.walk(download_dir):
        for file in files:
            file_lower = file.lower()
            src_path = os.path.join(root, file)
            
            # Check if it's an image file
            if not file_lower.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue
            
            # Determine category from parent folder name
            parent_folder = os.path.basename(root).lower().replace(" ", "_")
            
            if "with_mask" in parent_folder or "mask" in parent_folder and "without" not in parent_folder:
                category = "with_mask"
            elif "without_mask" in parent_folder or "no_mask" in parent_folder:
                category = "without_mask"
            else:
                continue
            
            # Copy the image
            dst_path = os.path.join(target_dir, category, file)
            
            # Handle duplicate filenames
            if os.path.exists(dst_path):
                name, ext = os.path.splitext(file)
                dst_path = os.path.join(target_dir, category, f"{name}_{moved_count[category]}{ext}")
            
            shutil.copy2(src_path, dst_path)
            moved_count[category] += 1
    
    print(f"  ✅ With Mask images:    {moved_count['with_mask']}")
    print(f"  ✅ Without Mask images: {moved_count['without_mask']}")
    print(f"  📂 Dataset ready at:    {target_dir}/")
    
    # ── Cleanup download directory ──
    try:
        shutil.rmtree(download_dir)
        print(f"  🗑️  Cleaned up: {download_dir}/")
    except Exception:
        pass


def print_manual_instructions():
    """Print manual download instructions."""
    print("""
╔══════════════════════════════════════════════════════════╗
║           MANUAL DOWNLOAD INSTRUCTIONS                   ║
╠══════════════════════════════════════════════════════════╣
║                                                          ║
║  1. Visit Kaggle:                                        ║
║     https://www.kaggle.com/datasets/ashishjangra27/      ║
║     face-mask-12k-images-dataset                         ║
║                                                          ║
║  2. Click "Download" (requires Kaggle account)           ║
║                                                          ║
║  3. Extract the ZIP file                                 ║
║                                                          ║
║  4. Organize files into this structure:                  ║
║                                                          ║
║     dataset/                                             ║
║     ├── with_mask/                                       ║
║     │   ├── image001.jpg                                 ║
║     │   ├── image002.jpg                                 ║
║     │   └── ...                                          ║
║     └── without_mask/                                    ║
║         ├── image001.jpg                                 ║
║         ├── image002.jpg                                 ║
║         └── ...                                          ║
║                                                          ║
║  5. Run training: python train.py --dataset dataset/     ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
    """)


def create_sample_structure():
    """
    Create the expected dataset directory structure with placeholder
    files (for testing the pipeline without the full dataset).
    """
    print("\n  📁 Creating sample dataset structure...")
    
    dataset_dir = "dataset"
    categories = ["with_mask", "without_mask"]
    
    for category in categories:
        category_path = os.path.join(dataset_dir, category)
        os.makedirs(category_path, exist_ok=True)
        
        # Create a README in each category
        readme_path = os.path.join(category_path, "README.txt")
        with open(readme_path, "w") as f:
            f.write(f"Place your '{category}' images here.\n")
            f.write(f"Supported formats: .jpg, .jpeg, .png, .bmp\n")
    
    print(f"  ✅ Created dataset structure at: {dataset_dir}/")
    print(f"  📝 Place your images in the appropriate folders.")


if __name__ == "__main__":
    print("\n🎭 Face Mask Detection - Dataset Setup")
    print("=" * 50)
    
    choice = input("""
Choose an option:
  1. Download from Kaggle (requires API credentials)
  2. Create dataset folder structure only
  3. Show manual download instructions

Enter choice (1/2/3): """).strip()
    
    if choice == "1":
        download_from_kaggle()
    elif choice == "2":
        create_sample_structure()
    else:
        print_manual_instructions()
    
    print("\n✅ Done!")
