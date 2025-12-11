import os

def download_and_extract_rlmd():
    url = 'https://drive.google.com/drive/folders/18-Lnz2MaPQWSOJ8aK1ikkwXLLdjImYOA?usp=sharing'
    output_dir = 'data'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print("================================================================")
    print("MANUAL DOWNLOAD REQUIRED")
    print("================================================================")
    print("Due to Google Drive API limitations on anonymous folder downloads,")
    print("the dataset cannot be downloaded automatically.")
    print("\nPlease follow these steps:")
    print(f"1. Open this URL: {url}")
    print(f"2. Download the 'images' and 'train' folders (or the entire content) manually.")
    print(f"3. Place the downloaded files into the '{os.path.abspath(output_dir)}' directory.")
    print("\nExpected structure:")
    print("data/")
    print("  ├── images/ (contains *.jpg)")
    print("  └── train/ (contains *.json or similar annotations)")
    print("================================================================")

if __name__ == "__main__":
    download_and_extract_rlmd()
