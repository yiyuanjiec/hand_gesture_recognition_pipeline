import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

def copy_files_with_condition_recursive(xml_root_dir, img_root_dir, output_dir, 
                                        check_attr=None, expected_value='yes',
                                        check_tag=None, multiple_tags=False):
    """
    递归版本：支持属性和标签文本检查
    
    Args:
        xml_root_dir: XML文件根目录（会递归搜索）
        img_root_dir: 图片文件根目录（会递归搜索）
        output_dir: 输出目录
        check_attr: 要检查的属性名（如 'verified'）
        expected_value: 期望的值，默认为'yes'
        check_tag: 要检查的标签名（文本内容）
        multiple_tags: 是否检查多个标签
    """
    
    output_xml_dir = os.path.join(output_dir, 'xml')
    output_img_dir = os.path.join(output_dir, 'image')
    os.makedirs(output_xml_dir, exist_ok=True)
    os.makedirs(output_img_dir, exist_ok=True)
    
    # 递归查找所有XML文件
    print("🔍 正在搜索XML文件...")
    xml_files = {}
    for root, dirs, files in os.walk(xml_root_dir):
        for file in files:
            if file.lower().endswith('.xml'):
                base_name = os.path.splitext(file)[0]
                xml_files[base_name] = os.path.join(root, file)
    print(f"找到 {len(xml_files)} 个XML文件")
    
    # 递归查找所有图片文件
    print("🔍 正在搜索图片文件...")
    img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    img_files = {}
    for root, dirs, files in os.walk(img_root_dir):
        for file in files:
            if any(file.lower().endswith(ext) for ext in img_extensions):
                base_name = os.path.splitext(file)[0]
                if base_name not in img_files:
                    img_files[base_name] = os.path.join(root, file)
    print(f"找到 {len(img_files)} 个图片文件")
    
    copied_count = 0
    skipped_no_yes = 0
    skipped_no_img = 0
    
    for base_name, xml_path in xml_files.items():
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            should_copy = False
            
            # 1. 检查属性（如 verified="yes"）
            if check_attr:
                # 检查根元素的属性
                if root.attrib.get(check_attr, '').lower() == expected_value.lower():
                    should_copy = True
                # 也可以检查所有元素的属性
                else:
                    for elem in root.iter():
                        if elem.attrib.get(check_attr, '').lower() == expected_value.lower():
                            should_copy = True
                            break
            
            # 2. 检查标签文本内容
            if not should_copy and check_tag:
                if multiple_tags and isinstance(check_tag, list):
                    for tag in check_tag:
                        elements = root.findall(f'.//{tag}')
                        for elem in elements:
                            if elem.text and elem.text.lower() == expected_value.lower():
                                should_copy = True
                                break
                        if should_copy:
                            break
                elif check_tag:
                    elements = root.findall(f'.//{check_tag}')
                    for elem in elements:
                        if elem.text and elem.text.lower() == expected_value.lower():
                            should_copy = True
                            break
            
            # 3. 如果不指定任何条件，检查所有属性和文本
            if not check_attr and not check_tag:
                # 检查属性
                for elem in root.iter():
                    for attr_name, attr_value in elem.attrib.items():
                        if attr_value.lower() == expected_value.lower():
                            should_copy = True
                            break
                    if should_copy:
                        break
                # 检查文本
                if not should_copy:
                    for elem in root.iter():
                        if elem.text and elem.text.lower() == expected_value.lower():
                            should_copy = True
                            break
            
            if not should_copy:
                skipped_no_yes += 1
                continue
            
            # 查找对应的图片
            if base_name in img_files:
                img_path = img_files[base_name]
                
                # 复制文件
                shutil.copy2(xml_path, os.path.join(output_xml_dir, os.path.basename(xml_path)))
                shutil.copy2(img_path, os.path.join(output_img_dir, os.path.basename(img_path)))
                
                copied_count += 1
                print(f"✓ [{copied_count}] 已复制: {base_name}")
            else:
                skipped_no_img += 1
                print(f"✗ 未找到图片: {base_name}")
                
        except ET.ParseError as e:
            print(f"✗ XML解析错误 {xml_path}: {e}")
        except Exception as e:
            print(f"✗ 处理失败 {xml_path}: {e}")
    
    # 打印统计信息
    print("\n" + "="*50)
    print("📊 统计结果:")
    print(f"  ✅ 成功复制: {copied_count} 对文件")
    print(f"  ⏭️  跳过(无'{expected_value}'): {skipped_no_yes} 个XML")
    print(f"  ⚠️  跳过(无对应图片): {skipped_no_img} 个XML")
    print(f"  📁 XML输出目录: {output_xml_dir}")
    print(f"  🖼️  图片输出目录: {output_img_dir}")
    print("="*50)

def main():
    # ========== 配置区域 ==========
    XML_ROOT = "/home/spring/hand/data/20260610/xml"      # XML根目录
    IMAGE_ROOT = "/home/spring/hand/data/20260610"       # 图片根目录
    OUTPUT_FOLDER = "/home/spring/hand/data/images/20260610_negative"  # 输出文件夹
    
    # 根据你的XML格式，选择检查方式：
    
    # 方式1：检查属性（推荐，因为你的XML中 verified="yes"）
    copy_files_with_condition_recursive(
        xml_root_dir=XML_ROOT,
        img_root_dir=IMAGE_ROOT,
        output_dir=OUTPUT_FOLDER,
        check_attr='verified',  # 检查 verified 属性
        expected_value='yes'
    )
    
    # 方式2：如果需要同时检查标签文本和属性，可以这样：
    # copy_files_with_condition_recursive(
    #     xml_root_dir=XML_ROOT,
    #     img_root_dir=IMAGE_ROOT,
    #     output_dir=OUTPUT_FOLDER,
    #     check_attr='verified',  # 检查属性
    #     check_tag='defect',     # 也检查标签（可选）
    #     expected_value='yes'
    # )
    
    # 方式3：自动检测任何位置的"yes"
    # copy_files_with_condition_recursive(
    #     xml_root_dir=XML_ROOT,
    #     img_root_dir=IMAGE_ROOT,
    #     output_dir=OUTPUT_FOLDER,
    #     check_attr=None,  # 不指定特定属性
    #     check_tag=None,   # 不指定特定标签
    #     expected_value='yes'
    # )

if __name__ == "__main__":
    main()