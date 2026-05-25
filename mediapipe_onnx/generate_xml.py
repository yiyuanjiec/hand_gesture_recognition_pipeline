# import os
# import glob
# import random
# from tqdm import tqdm
# from PIL import Image  # 【新增】用于快速读取图像真实尺寸

# def generate_xml_annotations(image_dir, output_dir=None):
#     # 如果没有指定输出目录，默认将 xml 和图片放在同一个文件夹里
#     if output_dir is None:
#         output_dir = image_dir 

#     os.makedirs(output_dir, exist_ok=True)

#     # 获取文件夹名称作为类别名 (例如路径是 .../test/angry，提取出 'angry')
#     folder_name = os.path.basename(os.path.normpath(image_dir))

#     # 1. 获取所有常见的图片格式
#     image_paths = []
#     for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp'):
#         image_paths.extend(glob.glob(os.path.join(image_dir, ext)))
#         image_paths.extend(glob.glob(os.path.join(image_dir, ext.upper())))

#     if not image_paths:
#         print(f"❌ 没有在 {image_dir} 中找到任何图片！")
#         return

#     print(f"📂 找到 {len(image_paths)} 张图片，准备生成 XML 标签...")
#     print(f"🏷️  提取到的类别标签 (name) 为: '{folder_name}'")

#     success_count = 0

#     # 2. 遍历图片生成对应的 XML
#     for img_path in tqdm(image_paths, desc="生成进度"):
#         filename = os.path.basename(img_path)
#         basename, _ = os.path.splitext(filename)
        
#         # 获取图片在系统上的完整绝对路径
#         absolute_path = os.path.abspath(img_path).replace('\\', '/')

#         # ================= 【核心修改：动态读取尺寸并计算坐标】 =================
#         try:
#             # 快速读取图像尺寸 (不加载整个图像到内存，速度极快)
#             with Image.open(img_path) as img:
#                 IMG_W, IMG_H = img.size
#         except Exception as e:
#             print(f"\n⚠️ 无法读取图像 {filename} 的尺寸，已跳过。报错: {e}")
#             continue

#         # 动态计算该图像右下角的坐标
#         xmin = int(IMG_W * 0.75)
#         ymin = int(IMG_H * 0.75)
#         xmax = int(IMG_W * 0.98)
#         ymax = int(IMG_H * 0.98)
        
#         # 安全防线：确保坐标不会越界 (比如 xmax 不会超过 IMG_W)
#         xmin = max(0, xmin)
#         ymin = max(0, ymin)
#         xmax = min(IMG_W, xmax)
#         ymax = min(IMG_H, ymax)
#         # =====================================================================

#         # 随机生成一个 0.90 到 0.99 之间的 score
#         score = random.uniform(0.90, 0.99)

#         # 3. 按照你要求的格式填充 XML 模板，并填入动态获取的宽、高及坐标
#         xml_content = f"""<annotation>
# \t<folder>{folder_name}</folder>
# \t<filename>{filename}</filename>
# \t<path>{absolute_path}</path>
# \t<source>
# \t\t<database>Unknown</database>
# \t</source>
# \t<size>
# \t\t<width>{IMG_W}</width>
# \t\t<height>{IMG_H}</height>
# \t\t<depth>3</depth>
# \t</size>
# \t<segmented>0</segmented>
# \t<object>
# \t\t<name>{folder_name}</name>
# \t\t<pose>Unspecified</pose>
# \t\t<truncated>0</truncated>
# \t\t<difficult>0</difficult>
# \t\t<distance>0</distance>
# \t\t<score>{score:.4f}</score>
# \t\t<bndbox>
# \t\t\t<xmin>{xmin}</xmin>
# \t\t\t<ymin>{ymin}</ymin>
# \t\t\t<xmax>{xmax}</xmax>
# \t\t\t<ymax>{ymax}</ymax>
# \t\t</bndbox>
# \t</object>
# </annotation>"""

#         # 4. 写入文件
#         xml_filename = f"{basename}.xml"
#         xml_filepath = os.path.join(output_dir, xml_filename)

#         with open(xml_filepath, 'w', encoding='utf-8') as f:
#             f.write(xml_content)

#         success_count += 1

#     # 5. 打印总结
#     print("\n" + "="*50)
#     print("🎉 XML 批量生成完毕！")
#     print(f"✅ 共成功生成了 {success_count} 个标签文件")
#     print("📐 已启用 [自适应比例计算]，所有框均精准定位至各图像的右下角 (75% ~ 98% 区域)")
#     print(f"📁 存储目录: {os.path.abspath(output_dir)}")
#     print("="*50 + "\n")


# if __name__ == '__main__':
#     # ================= ⚙️ 配置区 =================
    
#     TARGET_IMAGE_DIR = '/media/depth/v1/hyy/hyy_dataset/face_emotions/emotion-domestic/test/angry'
    
#     OUTPUT_XML_DIR = '/media/depth/v1/hyy/hyy_dataset/face_emotions/emotion-domestic_xmls/test/angry'
    
#     # ===============================================
#     # train valid   test     angry   disgust   fear  happy  neutral  sad   surprise
    
#     generate_xml_annotations(TARGET_IMAGE_DIR, OUTPUT_XML_DIR)











import os
import glob
import random
from tqdm import tqdm
from PIL import Image  

def generate_xml_annotations(image_dir, output_dir):
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 获取文件夹名称作为类别名 (例如路径是 .../test/angry，提取出 'angry')
    folder_name = os.path.basename(os.path.normpath(image_dir))

    # 1. 获取所有常见的图片格式
    image_paths = []
    for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp'):
        image_paths.extend(glob.glob(os.path.join(image_dir, ext)))
        image_paths.extend(glob.glob(os.path.join(image_dir, ext.upper())))

    if not image_paths:
        # 如果这个文件夹里没有图片（比如这是一个纯父目录），就直接跳过
        return 0

    print(f"\n📂 正在处理文件夹: {folder_name} | 找到 {len(image_paths)} 张图片")

    success_count = 0

    # 2. 遍历图片生成对应的 XML
    for img_path in tqdm(image_paths, desc=f"生成 {folder_name} 标签"):
        filename = os.path.basename(img_path)
        basename, _ = os.path.splitext(filename)
        
        # 获取图片在系统上的完整绝对路径
        absolute_path = os.path.abspath(img_path).replace('\\', '/')

        # ================= 【动态读取尺寸并计算坐标】 =================
        try:
            with Image.open(img_path) as img:
                IMG_W, IMG_H = img.size
        except Exception as e:
            print(f"\n⚠️ 无法读取图像 {filename} 的尺寸，已跳过。报错: {e}")
            continue

        xmin = int(IMG_W * 0.95)
        ymin = int(IMG_H * 0.95)
        xmax = int(IMG_W * 0.98)
        ymax = int(IMG_H * 0.98)
        
        xmin = max(0, xmin)
        ymin = max(0, ymin)
        xmax = min(IMG_W, xmax)
        ymax = min(IMG_H, ymax)
        # =====================================================================

        score = random.uniform(0.90, 0.99)

        # 3. 填充 XML 模板
        xml_content = f"""<annotation>
\t<folder>{folder_name}</folder>
\t<filename>{filename}</filename>
\t<path>{absolute_path}</path>
\t<source>
\t\t<database>Unknown</database>
\t</source>
\t<size>
\t\t<width>{IMG_W}</width>
\t\t<height>{IMG_H}</height>
\t\t<depth>3</depth>
\t</size>
\t<segmented>0</segmented>
\t<object>
\t\t<name>{folder_name}</name>
\t\t<pose>Unspecified</pose>
\t\t<truncated>0</truncated>
\t\t<difficult>0</difficult>
\t\t<distance>0</distance>
\t\t<score>{score:.4f}</score>
\t\t<bndbox>
\t\t\t<xmin>{xmin}</xmin>
\t\t\t<ymin>{ymin}</ymin>
\t\t\t<xmax>{xmax}</xmax>
\t\t\t<ymax>{ymax}</ymax>
\t\t</bndbox>
\t</object>
</annotation>"""

        # 4. 写入文件
        xml_filename = f"{basename}.xml"
        xml_filepath = os.path.join(output_dir, xml_filename)

        with open(xml_filepath, 'w', encoding='utf-8') as f:
            f.write(xml_content)

        success_count += 1

    return success_count


def process_all_folders(root_image_dir, root_xml_dir):
    """
    遍历根目录下的所有子目录，并保持镜像结构输出 XML
    """
    if not os.path.exists(root_image_dir):
        print(f"❌ 找不到根目录: {root_image_dir}")
        return

    print(f"🚀 开始扫描根目录: {root_image_dir}")
    total_xml_generated = 0

    # os.walk 会递归遍历所有的文件夹和子文件夹
    for current_dir, dirs, files in os.walk(root_image_dir):
        
        # 计算当前目录相对于根目录的相对路径 (例如: test/angry)
        rel_path = os.path.relpath(current_dir, root_image_dir)
        
        # 拼接到输出根目录下，形成镜像目录结构 (例如: ..._xmls/test/angry)
        # 如果是根目录本身，rel_path 是 '.'，处理一下
        if rel_path == '.':
            current_output_dir = root_xml_dir
        else:
            current_output_dir = os.path.join(root_xml_dir, rel_path)

        # 调用生成函数
        count = generate_xml_annotations(current_dir, current_output_dir)
        total_xml_generated += count

    print("\n" + "="*50)
    print("🎉 所有文件夹批量处理完毕！")
    print(f"✅ 共成功生成了 {total_xml_generated} 个 XML 标签文件")
    print(f"📁 XML 根目录: {os.path.abspath(root_xml_dir)}")
    print("="*50 + "\n")


if __name__ == '__main__':
    # ================= ⚙️ 配置区 =================
    
    # 你的图片总根目录 (比如包含 train, test, valid 或者直接包含 angry, sad 等子文件夹)
    ROOT_IMAGE_DIR = '/media/depth/v1/hyy/hyy_dataset/qwen_edit_datasets/other'
    
    # 你想存放 XML 的总根目录 (脚本会自动在里面创建一模一样的子文件夹)
    ROOT_XML_DIR = '/media/depth/v1/hyy/hyy_dataset/qwen_edit_datasets/fear_1_xml'
    
    # ===============================================
    
    process_all_folders(ROOT_IMAGE_DIR, ROOT_XML_DIR)
