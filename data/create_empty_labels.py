import os
import argparse
from pathlib import Path

# 需要处理的图片扩展名
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}

def create_empty_labels(folder, recursive=True, overwrite=False):
    folder = Path(folder)
    if recursive:
        images = folder.rglob('*')
    else:
        images = folder.glob('*')
    
    count = 0
    for img_path in images:
        if not img_path.is_file():
            continue
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        
        txt_path = img_path.with_suffix('.txt')
        
        # 如果文件已存在且不允许覆盖，则跳过
        if txt_path.exists() and not overwrite:
            continue
        
        # 创建空标注文件
        txt_path.touch()  # 创建空文件
        count += 1
        # 可选：输出进度
        # print(f"已创建: {txt_path}")
    
    print(f"完成，共为 {count} 张图片生成空标注文件。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="为图片文件夹生成空的YOLO标注文件（负样本）")
    parser.add_argument('folder', help='包含图片的文件夹路径')
    parser.add_argument('--recursive', '-r', action='store_true', default=True,
                        help='递归处理子文件夹（默认开启）')
    parser.add_argument('--no-recursive', dest='recursive', action='store_false',
                        help='仅处理顶层文件夹')
    parser.add_argument('--overwrite', action='store_true',
                        help='覆盖已存在的标注文件')
    args = parser.parse_args()
    create_empty_labels(args.folder, args.recursive, args.overwrite)