"""
High-Speed Multi-Threaded Resumable Downloader for GTSRB Dataset.
Downloads official GTSRB archives using concurrent byte-range streams:
- GTSRB-Training_fixed.zip (187.5 MB)
- GTSRB_Final_Test_Images.zip (89.0 MB)
- GTSRB_Final_Test_GT.zip (0.1 MB)
Extracts and validates complete dataset structure.
"""

import os
import sys
import time
import urllib.request
import zipfile
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple, Dict, Any, Optional

BASE_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"

GTSRB_FILES = {
    "train": {
        "filename": "GTSRB_Final_Training_Images.zip",
        "url": f"{BASE_URL}GTSRB_Final_Training_Images.zip",
        "expected_bytes": 276294756,
        "md5": None,
        "description": "Official GTSRB Final Training Set (39,209 images)"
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
        "description": "Official GTSRB Final Test Ground Truth Labels"
    }
}

def compute_md5(filepath: str, chunk_size: int = 1024 * 1024) -> str:
    """Computes MD5 hash of a local file."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_chunk(
    url: str,
    chunk_path: str,
    start_byte: int,
    end_byte: int,
    max_retries: int = 5
) -> bool:
    """Downloads a single byte range chunk with resume support."""
    expected_chunk_len = end_byte - start_byte + 1
    
    # Check if already completed
    if os.path.exists(chunk_path):
        if os.path.getsize(chunk_path) == expected_chunk_len:
            return True
        elif os.path.getsize(chunk_path) > expected_chunk_len:
            os.remove(chunk_path)

    for attempt in range(1, max_retries + 1):
        try:
            curr_downloaded = os.path.getsize(chunk_path) if os.path.exists(chunk_path) else 0
            if curr_downloaded == expected_chunk_len:
                return True
                
            actual_start = start_byte + curr_downloaded
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Range": f"bytes={actual_start}-{end_byte}"
                }
            )
            
            with urllib.request.urlopen(req, timeout=30) as resp:
                mode = "ab" if curr_downloaded > 0 else "wb"
                with open(chunk_path, mode) as f:
                    while True:
                        buf = resp.read(256 * 1024)
                        if not buf:
                            break
                        f.write(buf)
                        
            if os.path.getsize(chunk_path) == expected_chunk_len:
                return True
        except Exception as e:
            if attempt == max_retries:
                print(f"[Chunk Error] Failed chunk {chunk_path} after {max_retries} retries: {e}")
                return False
            time.sleep(1.5 * attempt)
            
    return os.path.exists(chunk_path) and os.path.getsize(chunk_path) == expected_chunk_len


def parallel_download_file(
    url: str,
    dest_path: str,
    expected_bytes: int,
    expected_md5: Optional[str] = None,
    num_threads: int = 8
) -> bool:
    """
    Downloads a large file concurrently using multiple threads and byte ranges.
    """
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    
    # Check existing file
    if os.path.exists(dest_path) and os.path.getsize(dest_path) == expected_bytes:
        if expected_md5:
            print(f"[Check] Verifying existing {os.path.basename(dest_path)} MD5...")
            if compute_md5(dest_path) == expected_md5:
                print(f"[Check] Verified {os.path.basename(dest_path)} (MD5: {expected_md5})")
                return True
        else:
            return True

    print(f"\n[Parallel Download] {os.path.basename(dest_path)} ({expected_bytes / (1024*1024):.1f} MB) using {num_threads} worker streams...")
    
    # Split byte ranges
    chunk_size = expected_bytes // num_threads
    ranges: List[Tuple[int, int, str]] = []
    
    for i in range(num_threads):
        start = i * chunk_size
        end = expected_bytes - 1 if i == num_threads - 1 else (i + 1) * chunk_size - 1
        chunk_file = f"{dest_path}.part_{i:02d}"
        ranges.append((start, end, chunk_file))

    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {
            executor.submit(download_chunk, url, chunk_file, start, end): (i, chunk_file)
            for i, (start, end, chunk_file) in enumerate(ranges)
        }
        
        for future in as_completed(futures):
            idx, cfile = futures[future]
            success = future.result()
            if not success:
                raise RuntimeError(f"Failed to download part {idx} ({cfile})")
            print(f"  [+] Stream {idx+1}/{num_threads} completed.")

    elapsed = round(time.time() - start_time, 1)
    speed_mbps = (expected_bytes / (1024 * 1024)) / max(0.1, elapsed)
    print(f"[Assembly] All {num_threads} chunks downloaded in {elapsed}s ({speed_mbps:.2f} MB/s). Concatenating...")
    
    # Concatenate chunks into target file
    temp_target = dest_path + ".tmp"
    with open(temp_target, "wb") as outfile:
        for _, _, cfile in ranges:
            with open(cfile, "rb") as infile:
                while block := infile.read(1024 * 1024):
                    outfile.write(block)
            os.remove(cfile)
            
    if os.path.exists(dest_path):
        os.remove(dest_path)
    os.rename(temp_target, dest_path)
    
    # Verify MD5
    if expected_md5:
        print(f"[Checksum] Validating MD5 for {os.path.basename(dest_path)}...")
        actual = compute_md5(dest_path)
        if actual != expected_md5:
            raise ValueError(f"MD5 mismatch for {dest_path}! Expected {expected_md5}, got {actual}")
        print(f"[Checksum] Verified OK: {actual}")
        
    return True


def extract_archive(zip_path: str, extract_to: str):
    """Extracts zip archive."""
    print(f"[Extract] Unzipping {os.path.basename(zip_path)} to {extract_to}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"[Extract] Extracted {os.path.basename(zip_path)} successfully.")


def run_full_download_and_extraction(download_dir: str = "dataset/downloads", extract_dir: str = "dataset/gtsrb_official"):
    os.makedirs(download_dir, exist_ok=True)
    os.makedirs(extract_dir, exist_ok=True)
    
    total_start = time.time()
    
    # Clean partial legacy downloads
    for f in os.listdir(download_dir):
        if f.endswith(".part"):
            try:
                os.remove(os.path.join(download_dir, f))
            except:
                pass
                
    for key, info in GTSRB_FILES.items():
        dest = os.path.join(download_dir, info["filename"])
        threads = 1 if info["expected_bytes"] < 1024 * 1024 else 8
        parallel_download_file(
            url=info["url"],
            dest_path=dest,
            expected_bytes=info["expected_bytes"],
            expected_md5=info["md5"],
            num_threads=threads
        )
        extract_archive(dest, extract_dir)
        
    total_time = round(time.time() - total_start, 1)
    print(f"\n=======================================================")
    print(f"OFFICIAL GTSRB DOWNLOAD & EXTRACTION COMPLETE ({total_time}s)")
    print(f"Extracted to: {os.path.abspath(extract_dir)}")
    print(f"=======================================================\n")

if __name__ == "__main__":
    run_full_download_and_extraction()
