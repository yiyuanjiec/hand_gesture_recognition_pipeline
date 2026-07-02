import os
import xml.etree.ElementTree as ET

# ========== 配置区域 ==========
xml_dir = '/home/spring/hand/data/labels/20260615'   # XML 所在目录（支持子文件夹）
output_dir = '/home/spring/hand/data/labels/20260615' # 输出的 txt 保存目录（自动创建子文件夹结构）
classes = ['hand']                                 # 按顺序定义类别，hand 的 id 就是 0
# ==============================

if not os.path.exists(xml_dir):
    print(f'错误：目录 {xml_dir} 不存在，请检查路径。')
    exit(1)

os.makedirs(output_dir, exist_ok=True)

class_to_id = {name: i for i, name in enumerate(classes)}

def convert_xml_to_yolo(xml_path, out_dir, class_to_id):
    """
    将单个 XML 文件转换为 YOLO 格式的 txt 文件，保存在 out_dir 中
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # 获取图像尺寸
    size = root.find('size')
    if size is None:
        print(f'Warning: {xml_path} 没有 <size> 信息，跳过。')
        return
    width = float(size.find('width').text)
    height = float(size.find('height').text)

    # 准备 YOLO 行
    yolo_lines = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        if name not in class_to_id:
            print(f'Warning: 类别 "{name}" 不在 classes 列表中，跳过此标注。')
            continue
        cls_id = class_to_id[name]

        bbox = obj.find('bndbox')
        xmin = float(bbox.find('xmin').text)
        ymin = float(bbox.find('ymin').text)
        xmax = float(bbox.find('xmax').text)
        ymax = float(bbox.find('ymax').text)

        # 归一化
        cx = (xmin + xmax) / 2.0 / width
        cy = (ymin + ymax) / 2.0 / height
        w = (xmax - xmin) / width
        h = (ymax - ymin) / height

        # 边界检查
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        w  = max(0.0, min(1.0, w))
        h  = max(0.0, min(1.0, h))

        yolo_lines.append(f'{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')

    # 输出文件：去掉扩展名，改为 .txt
    filename = os.path.splitext(os.path.basename(xml_path))[0] + '.txt'
    out_path = os.path.join(out_dir, filename)
    with open(out_path, 'w') as f:
        if yolo_lines:
            f.write('\n'.join(yolo_lines))
        else:
            f.write('')   # 空文件，适用于没有目标的图片
    print(f'已处理: {os.path.relpath(xml_path, xml_dir)} -> {os.path.relpath(out_path, output_dir)} ({len(yolo_lines)} objects)')

# ================= 递归遍历所有子文件夹 =================
for root, dirs, files in os.walk(xml_dir):
    for file in files:
        if file.lower().endswith('.xml'):
            xml_path = os.path.join(root, file)
            # 计算相对于 xml_dir 的路径
            rel_root = os.path.relpath(root, xml_dir)
            # 决定输出子目录：如果 rel_root 为 '.' 则表示根目录，否则拼接子文件夹
            out_subdir = os.path.join(output_dir, rel_root) if rel_root != '.' else output_dir
            os.makedirs(out_subdir, exist_ok=True)
            convert_xml_to_yolo(xml_path, out_subdir, class_to_id)

print('全部转换完成！')