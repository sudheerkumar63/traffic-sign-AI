"""
Resumable Downloader and Preparer for the Official GTSRB Dataset.
Downloads the complete official German Traffic Sign Recognition Benchmark dataset:
- GTSRB-Training_fixed.zip (39,209 training images in 43 class tracks with CSV annotations)
- GTSRB_Final_Test_Images.zip (12,630 test images)
- GTSRB_Final_Test_GT.zip (Ground truth annotations for the 12,630 test images)

Features:
- Resumable HTTP Range chunked downloads
- MD5 integrity checksum verification
- Automatic extraction and structure setup
"""

import os
import sys
import time
import urllib.request
import zipfile
import hashlib
from typing import Dict, Any, Optional

BASE_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"

GTSRB_FILES = {
    "train": {
        "filename": "GTSRB-Training_fixed.zip",
        "url": f"{BASE_URL}GTSRB-Training_fixed.zip",
        "expected_bytes": 187490228,
        "md5": "513f3c79a4c5141765e10e952eaa2478",
        "description": "Official GTSRB Training Images (39,209 images across 43 classes)"
    },
    "test_images": {
        "filename": "GTSRB_Final_Test_Images.zip",
        "url": f"{BASE_URL}GTSRB_Final_Test_Images.zip",
        "expected_bytes": 88978620,
        "md5": "c7e4e6327067d32654124b0fe9e82185",
        "description": "Official GTSRB Final Test Images (12,630 images)"
    },
    "test_gt": {
        "filename": "GTSRB_Final_Test_GT.zip",
        "url": f"{BASE_URL}GTSRB_Final_Test_GT.zip",
        "expected_bytes": 99620,
        "md5": "fe31e9c9270bbcd7b84b7f21a9d9d9e5",
        "description": "Official GTSRB Final Test Ground Truth Annotations"
    }
}

def compute_md5(filepath: str, chunk_size: int = 1024 * 1024) -> str:
    """Computes MD5 hash of a local file."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_file_resumable(
    url: str,
    dest_path: str,
    expected_bytes: int,
    expected_md5: Optional[str] = None,
    chunk_size: int = 512 * 1024
) -> bool:
    """
    Downloads a file with resume support using HTTP Range headers.
    Verifies size and optional MD5 checksum upon completion.
    """
    temp_path = dest_path + ".part"
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    
    # Check if already complete
    if os.path.exists(dest_path):
        size = os.path.getsize(dest_path)
        if size == expected_bytes:
            if expected_md5:
                print(f"[GTSRB Download] Verifying existing {os.path.basename(dest_path)} MD5...")
                if compute_md5(dest_path) == expected_md5:
                    print(f"[GTSRB Download] Already downloaded and verified: {os.path.basename(dest_path)}")
                    return True
                else:
                    print(f"[GTSRB Download] Checksum mismatch on {dest_path}. Re-downloading...")
                    os.remove(dest_path)
            else:
                return True
        else:
            print(f"[GTSRB Download] File size mismatch for {dest_path}. Re-downloading...")
            os.remove(dest_path)

    downloaded = 0
    if os.path.exists(temp_path):
        downloaded = os.path.getsize(temp_path)
        if downloaded > expected_bytes:
            print(f"[GTSRB Download] Temp file larger than expected. Resetting...")
            os.remove(temp_path)
            downloaded = 0
            
    print(f"[GTSRB Download] Downloading {os.path.basename(dest_path)}: {expected_bytes / (1024*1024):.1f} MB (starting at {downloaded / (1024*1024):.1f} MB)...")
    
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    if downloaded > 0:
        headers["Range"] = f"bytes={downloaded}-"

    req = urllib.request.Request(url, headers=headers)
    
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            mode = "ab" if downloaded > 0 else "wb"
            start_time = time.time()
            last_log_time = start_time
            bytes_since_log = 0
            
            with open(temp_path, mode) as out_f:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    bytes_since_log += len(chunk)
                    
                    # Log every 2 seconds
                    now = time.time()
                    if now - last_log_time >= 2.0:
                        speed_mbps = (bytes_since_log / (1024 * 1024)) / (now - last_log_time)
                        pct = (downloaded / expected_bytes) * 100.0 if expected_bytes else 0
                        print(f"  --> {downloaded / (1024*1024):.1f}/{expected_bytes / (1024*1024):.1f} MB ({pct:.1f}%) at {speed_mbps:.2f} MB/s")
                        last_log_time = now
                        bytes_since_log = 0

        # Rename part to final dest
        if os.path.exists(dest_path):
            os.remove(dest_path)
        os.rename(temp_path, dest_path)
        print(f"[GTSRB Download] Finished downloading {os.path.basename(dest_path)} ({os.path.getsize(dest_path) / (1024*1024):.1f} MB).")
        
        # Verify MD5
        if expected_md5:
            print(f"[GTSRB Download] Verifying MD5 checksum for {os.path.basename(dest_path)}...")
            actual_md5 = compute_md5(dest_path)
            if actual_md5 != expected_md5:
                raise ValueError(f"MD5 checksum verification failed! Expected {expected_md5}, got {actual_md5}")
            print(f"[GTSRB Download] MD5 Checksum Verified: {actual_md5}")
            
        return True
    except Exception as e:
        print(f"[GTSRB Download] Error during download: {e}")
        print(f"[GTSRB Download] Resume note: {temp_path} is preserved with {downloaded} bytes downloaded.")
        return False


def extract_zip(zip_path: str, extract_to: str) -> bool:
    """Extracts a zip archive with progress reporting."""
    print(f"[GTSRB Extract] Extracting {os.path.basename(zip_path)} to {extract_to}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"[GTSRB Extract] Extracted {os.path.basename(zip_path)} successfully.")
        return True
    except Exception as e:
        print(f"[GTSRB Extract] Extraction error: {e}")
        return False


def download_and_prepare_complete_gtsrb(download_dir: str = "dataset/downloads", extract_dir: str = "dataset/gtsrb_official") -> Dict[str, Any]:
    """
    Orchestrates downloading and extracting all 3 official GTSRB archives.
    Returns status dictionary.
    """
    os.makedirs(download_dir, exist_ok=True)
    os.makedirs(extract_dir, exist_ok=True)
    
    results = {}
    
    for key, info in GTSRB_FILES.items():
        dest = os.path.join(download_dir, info["filename"])
        print(f"\n=== Processing {info['description']} ===")
        success = download_file_resumable(
            url=info["url"],
            dest_path=dest,
            expected_bytes=info["expected_bytes"],
            expected_md5=info["md5"]
        )
        if not success:
            return {
                "success": False,
                "error": f"Failed to download {info['filename']}. Run again to resume.",
                "file": info["filename"]
            }
        results[key] = dest
        
    # Extract archives
    print("\n=== Extracting Archives ===")
    for key, zip_path in results.items():
        extract_zip(zip_path, extract_dir)
        
    return {
        "success": True,
        "extract_dir": extract_dir,
        "files": results
    }

if __name__ == "__main__":
    download_and_prepare_complete_gtsrb()
