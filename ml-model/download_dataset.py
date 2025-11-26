 
import os
import zipfile
import urllib.request

# URL of the dataset zip file
url = "https://github.com/abin24/Surface-Defect-Detection/archive/refs/heads/master.zip"
zip_path = "defects.zip"
extract_path = "dataset"

# Download the zip file
print("Downloading dataset...")
urllib.request.urlretrieve(url, zip_path)
print("Download complete.")

# Extract the zip file
print("Extracting...")
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall()
print("Extraction complete.")

# Move NEU dataset to dataset folder
if not os.path.exists(extract_path):
    os.mkdir(extract_path)

src_folder = "Surface-Defect-Detection-master/NEU-CLS-PNG"
dst_folder = os.path.join(extract_path, "NEU-CLS-PNG")

os.rename(src_folder, dst_folder)
print("Dataset ready at:", dst_folder)

# Cleanup
os.remove(zip_path)
