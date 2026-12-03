import os
import tarfile
import urllib.request
import ssl
import shutil

def download_and_extract(url: str, extract_dir: str):
    """Downloads a tar file from the URL and extracts it to extract_dir, removing the original wrapper folder."""
    print(f"Downloading {url} ...")
    os.makedirs(extract_dir, exist_ok=True)
    
    tar_path = os.path.join(extract_dir, "model.tar")
    
    # Disable SSL verification just in case
    context = ssl._create_unverified_context()
    with urllib.request.urlopen(url, context=context) as response, open(tar_path, 'wb') as out_file:
        shutil.copyfileobj(response, out_file)
        
    print(f"Extracting {tar_path} ...")
    with tarfile.open(tar_path) as tar:
        # Extract everything
        def is_within_directory(directory, target):
            abs_directory = os.path.abspath(directory)
            abs_target = os.path.abspath(target)
            prefix = os.path.commonprefix([abs_directory, abs_target])
            return prefix == abs_directory
            
        for member in tar.getmembers():
            member_path = os.path.join(extract_dir, member.name)
            if not is_within_directory(extract_dir, member_path):
                raise Exception("Attempted Path Traversal in Tar File")
        
        tar.extractall(path=extract_dir)
        
    # The tar files usually contain a single top-level folder (e.g. arabic_PP-OCRv3_rec_infer)
    # We want the contents (inference.pdmodel, etc.) to be directly in extract_dir
    extracted_items = os.listdir(extract_dir)
    extracted_items.remove("model.tar")
    
    if len(extracted_items) == 1 and os.path.isdir(os.path.join(extract_dir, extracted_items[0])):
        inner_dir = os.path.join(extract_dir, extracted_items[0])
        for item in os.listdir(inner_dir):
            shutil.move(os.path.join(inner_dir, item), extract_dir)
        os.rmdir(inner_dir)

    os.remove(tar_path)
    print(f"Successfully downloaded to {extract_dir}")

def main():
    base_model_dir = os.path.join("models", "paddle")
    
    det_dir = os.path.join(base_model_dir, "det")
    rec_dir = os.path.join(base_model_dir, "rec")
    cls_dir = os.path.join(base_model_dir, "cls")
    
    # Standard Arabic/Multilingual v3 models used by PaddleOCR
    det_url = "https://paddleocr.bj.bcebos.com/PP-OCRv3/multilingual/Multilingual_PP-OCRv3_det_infer.tar"
    rec_url = "https://paddleocr.bj.bcebos.com/PP-OCRv3/multilingual/arabic_PP-OCRv3_rec_infer.tar"
    cls_url = "https://paddleocr.bj.bcebos.com/dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar"
    
    download_and_extract(det_url, det_dir)
    download_and_extract(rec_url, rec_dir)
    download_and_extract(cls_url, cls_dir)
    
    print("\nAll models downloaded to the 'models/paddle' directory successfully!")
    print("You can now run your API and it will load models completely offline.")

if __name__ == "__main__":
    main()
