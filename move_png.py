from pathlib import Path
import shutil

lr = 0.001
bs = 2048

folder_name = f"lr_{lr}_bs_{bs}"
target_dir = Path(folder_name)
target_dir.mkdir(exist_ok=True)

for png_file in Path(".").glob(f"*{folder_name}*.png"):
    shutil.move(str(png_file), target_dir / png_file.name)

print(f"Moved matching .png files into {target_dir}")