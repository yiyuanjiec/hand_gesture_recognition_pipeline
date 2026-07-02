from pathlib import Path

def find_bad_labels(folder):
    bad_files = []
    for txt_file in Path(folder).rglob("*.txt"):
        try:
            with open(txt_file, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()   # 按任意空白字符分割，更稳健
                    if len(parts) != 5:
                        bad_files.append((str(txt_file), line_num, line))
        except Exception as e:
            print(f"读取失败: {txt_file} - {e}")
    if bad_files:
        print(f"共发现 {len(bad_files)} 个格式错误行：")
        for fpath, lnum, content in bad_files:
            print(f"  文件: {fpath}\n  行号: {lnum}\n  内容: '{content}'\n")
    else:
        print("所有标注文件格式正常！")

# 改成你的图片/标签所在文件夹
find_bad_labels("/home/spring/hand/data/labels")