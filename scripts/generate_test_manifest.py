import os
import argparse
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import random

def main():
    parser = argparse.ArgumentParser(description="Generate input CSV from image directory")
    parser.add_argument('--image-dir', type=str, required=True, help="Directory containing images")
    parser.add_argument('--output', type=str, default="input_data/test_images.csv", help="Output CSV path")
    parser.add_argument('--limit', type=int, default=None, help="Limit number of images")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    if not image_dir.exists():
        print(f"Error: Directory not found: {image_dir}")
        return

    # Valid extensions
    extensions = {'.jpg', '.jpeg', '.png', '.webp'}
    
    images = []
    # Recursively find images
    for root, _, files in os.walk(image_dir):
        for file in files:
            if Path(file).suffix.lower() in extensions:
                images.append(os.path.join(root, file))
    
    print(f"Found {len(images)} images in {image_dir}")
    
    if args.limit and len(images) > args.limit:
        print(f"Limiting to {args.limit} images")
        images = images[:args.limit]
    
    if not images:
        print("No images found.")
        return

    # Generate metadata
    data = []
    base_time = datetime.utcnow()
    
    for i, img_path in enumerate(images):
        # Spread timestamps over last 30 days
        timestamp = base_time - timedelta(days=random.randint(0, 30))
        
        data.append({
            'user_id': f'user_{random.randint(1, 20)}',
            'post_id': f'post_{i}',
            'timestamp_utc': timestamp.isoformat() + "Z",
            'image_path': img_path,
            'image_url': '' # proper csv needs this even if empty
        })
    
    df = pd.DataFrame(data)
    
    # Ensure output dir exists
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(args.output, index=False)
    print(f"Saved manifest to {args.output}")

if __name__ == "__main__":
    main()
