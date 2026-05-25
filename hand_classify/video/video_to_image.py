import cv2
import os
import argparse
import subprocess
import json
from tqdm import tqdm

def get_video_rotation(video_path):
    """用 ffprobe 尝试获取视频旋转角度，失败返回 0"""
    cmd = ['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_streams', video_path]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        info = json.loads(result.stdout)
        for stream in info.get('streams', []):
            if 'side_data_list' in stream:
                for sd in stream['side_data_list']:
                    if 'rotation' in sd:
                        return int(sd['rotation'])
            tags = stream.get('tags', {})
            if 'rotate' in tags:
                return int(tags['rotate'])
    except Exception:
        pass
    return 0

def rotate_frame(frame, angle):
    if angle == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame

def extract_10_groups_60fps(video_path, root_out, manual_rotation=None):
    group_num = 10
    out_dirs = {}
    for g in range(1, group_num + 1):
        dir_path = os.path.join(root_out, f"group_{g}")
        os.makedirs(dir_path, exist_ok=True)
        out_dirs[g] = dir_path

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ 视频打开失败")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频帧率: {fps:.2f} fps, 总帧数: {total_frames}")

    # 旋转角度确定
    if manual_rotation is not None:
        rotation = manual_rotation
        print(f"使用手动旋转角度: {rotation}°")
    else:
        rotation = get_video_rotation(video_path)
        if rotation != 0:
            print(f"自动检测到旋转: {rotation}°")
        else:
            print("未检测到旋转信息，按原始方向保存")

    save_cnt = {i:0 for i in range(1, 11)}
    pbar = tqdm(total=total_frames, desc="提取帧")
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            # 旋转校正
            frame = rotate_frame(frame, rotation)

            sec_pos = (frame_idx - 1) % 60 + 1
            match_group = None
            for g in range(1, 11):
                if (sec_pos - g) % 10 == 0:
                    match_group = g
                    break

            if match_group is not None:
                cnt = save_cnt[match_group]
                save_name = f"frame_{frame_idx:06d}_{cnt:04d}.jpg"
                save_path = os.path.join(out_dirs[match_group], save_name)
                cv2.imwrite(save_path, frame)
                save_cnt[match_group] += 1

            pbar.update(1)
    finally:
        cap.release()
        pbar.close()

    print("\n✅ 提取完成！各组数量：")
    for g in range(1, 11):
        print(f"  group_{g} : {save_cnt[g]} 张")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从60fps视频提取10组6fps序列")
    parser.add_argument("--video", default="/home/spring/hand/hand_save_6fps/video/7.mp4")
    parser.add_argument("--out", default="/home/spring/hand/hand_save_6fps/image7")
    parser.add_argument("--rotate", type=int, default=None, help="手动旋转角度 (90/180/270)，不填则自动检测")
    args = parser.parse_args()

    extract_10_groups_60fps(args.video, args.out, args.rotate)