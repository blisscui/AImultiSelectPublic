#!/usr/bin/env python3
"""
Image Renaming Script for MultiSelectEmotions Project
Renames PNG files in emotion-specific folders to sequential numbers (1.png, 2.png, etc.)
Preserves original filename mapping in a JSON file for reference.
"""

import os
import json
from pathlib import Path
from typing import Dict, List

# Base directory containing emotion folders
IMAGES_DIR = Path("public/images")

# Emotion folders to process
EMOTIONS = [
    'amusement', 'anger', 'awe', 'contempt', 'disgust', 
    'embarrassment', 'fear', 'happiness', 'interest', 'pride', 
    'sadness', 'shame', 'surprise'
]

def get_png_files(emotion_folder: Path) -> List[Path]:
    """Get all PNG files in a folder, sorted alphabetically."""
    png_files = list(emotion_folder.glob("*.png"))
    return sorted(png_files, key=lambda p: p.name)

def create_mapping(emotion: str, original_files: List[Path]) -> Dict[str, str]:
    """Create a mapping of new filename -> original filename."""
    mapping = {}
    for idx, file_path in enumerate(original_files, start=1):
        new_name = f"{idx}.png"
        mapping[new_name] = file_path.name
    return mapping

def rename_files(emotion_folder: Path, original_files: List[Path]) -> int:
    """
    Rename files to sequential numbers.
    Uses a two-step process to avoid conflicts:
    1. Rename to temporary names
    2. Rename to final sequential names
    """
    # Step 1: Rename to temporary names to avoid conflicts
    temp_names = []
    for idx, file_path in enumerate(original_files):
        temp_name = emotion_folder / f"temp_{idx}.png"
        file_path.rename(temp_name)
        temp_names.append(temp_name)
    
    # Step 2: Rename to final sequential names
    for idx, temp_path in enumerate(temp_names, start=1):
        final_name = emotion_folder / f"{idx}.png"
        temp_path.rename(final_name)
    
    return len(temp_names)

def main():
    """Main execution function."""
    print("=" * 60)
    print("Image Renaming Script - MultiSelectEmotions")
    print("=" * 60)
    
    if not IMAGES_DIR.exists():
        print(f"❌ Error: Images directory '{IMAGES_DIR}' not found!")
        return
    
    # Store all mappings
    all_mappings = {}
    total_files = 0
    
    # Process each emotion folder
    for emotion in EMOTIONS:
        emotion_folder = IMAGES_DIR / emotion
        
        if not emotion_folder.exists():
            print(f"⚠️  Warning: Folder '{emotion}' not found, skipping...")
            continue
        
        # Get all PNG files
        original_files = get_png_files(emotion_folder)
        
        if not original_files:
            print(f"⚠️  Warning: No PNG files found in '{emotion}', skipping...")
            continue
        
        print(f"\n📁 Processing: {emotion}")
        print(f"   Found {len(original_files)} files")
        
        # Create mapping before renaming
        mapping = create_mapping(emotion, original_files)
        all_mappings[emotion] = mapping
        
        # Rename files
        renamed_count = rename_files(emotion_folder, original_files)
        total_files += renamed_count
        
        print(f"   ✅ Renamed {renamed_count} files (1.png - {renamed_count}.png)")
    
    # Save mapping to JSON file
    mapping_file = IMAGES_DIR / "filename_mapping.json"
    with open(mapping_file, 'w', encoding='utf-8') as f:
        json.dump(all_mappings, f, indent=2, ensure_ascii=False)
    
    print("\n" + "=" * 60)
    print(f"✅ SUCCESS: Renamed {total_files} files across {len(all_mappings)} emotion folders")
    print(f"📄 Mapping saved to: {mapping_file}")
    print("=" * 60)
    
    # Print summary
    print("\n📊 Summary by Emotion:")
    for emotion, mapping in sorted(all_mappings.items()):
        print(f"   {emotion:20s}: {len(mapping):2d} files")

if __name__ == "__main__":
    main()
