import os
import shutil
from pathlib import Path

# 配置路径
SRC_BASE = Path("/home/spring/hand/data/archive/cfp-dataset/Data/Images")
DEST_DIR = Path("/home/spring/hand/data/archive/cfp-dataset/Profile_Images_All")

# 创建目标文件夹
DEST_DIR.mkdir(parents=True, exist_ok=True)

# 遍历 001 - 500
for i in range(1, 501):
    folder_name = f"{i:03d}"
    profile_dir = SRC_BASE / folder_name / "profile"
    
    if not profile_dir.exists():
        print(f"警告: 目录不存在，跳过: {profile_dir}")
        continue
    
    # 复制所有文件
    for file_path in profile_dir.iterdir():
        if file_path.is_file():
            new_name = f"{folder_name}_{file_path.name}"
            dest_path = DEST_DIR / new_name
            shutil.copy2(file_path, dest_path)   # copy2 保留元数据
            print(f"已复制: {file_path} -> {dest_path}")

print(f"完成！所有图片已保存到: {DEST_DIR}")