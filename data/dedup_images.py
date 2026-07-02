import os, argparse
from pathlib import Path
import cv2
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

def dedup_video_frames(input_dir, output_dir, ssim_threshold=0.95, max_skip=6):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = sorted(input_dir.glob('*'), key=lambda x: x.name)
    if not frames:
        print("未找到图像文件")
        return

    prev_img = cv2.imread(str(frames[0]))
    if prev_img is None:
        print(f"无法读取第一帧：{frames[0]}")
        return

    cv2.imwrite(str(output_dir / frames[0].name), prev_img)
    prev_gray = cv2.cvtColor(prev_img, cv2.COLOR_BGR2GRAY)
    keep_count = 1
    skip_count = 0
    last_kept_gray = prev_gray

    for frame_path in tqdm(frames[1:], desc="SSIM去重"):
        img = cv2.imread(str(frame_path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        score = ssim(last_kept_gray, gray)

        if score < ssim_threshold or skip_count >= max_skip:
            cv2.imwrite(str(output_dir / frame_path.name), img)
            last_kept_gray = gray
            keep_count += 1
            skip_count = 0
        else:
            skip_count += 1

    print(f"完成：{len(frames)} 帧 → 保留 {keep_count} 帧，去除率 {1 - keep_count/len(frames):.1%}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="连续帧去重（SSIM）")
    parser.add_argument('input_dir', help='原始帧文件夹')
    parser.add_argument('output_dir', help='去重后输出文件夹')
    parser.add_argument('--ssim_threshold', type=float, default=0.95)
    parser.add_argument('--max_skip', type=int, default=6)
    args = parser.parse_args()
    dedup_video_frames(args.input_dir, args.output_dir, args.ssim_threshold, args.max_skip)