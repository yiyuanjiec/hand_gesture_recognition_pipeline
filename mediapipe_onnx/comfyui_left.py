#!/usr/bin/env python3
import argparse
import copy
import json
import time
import uuid
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
import requests

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_RETRY = 3


# ================= 参数 =================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--load-image-node-id", required=True)
    parser.add_argument("--save-image-node-id", required=True)
    parser.add_argument("--image2-node-id")
    parser.add_argument("--image2-dir")
    parser.add_argument("--input-list", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--servers", default="http://127.0.0.1:8188")
    parser.add_argument("--batch-size", type=int, default=1)
    return parser.parse_args()


# ================= 工具 =================
def normalize_servers(raw):
    return [s.strip().rstrip("/") for s in raw.split(",") if s.strip()]


def is_url(s):
    return s.startswith("http")


def iter_sources(txt):
    with open(txt, "r") as f:
        for line in f:
            s = line.strip()
            if s:
                yield s


def get_random_image(dir_path):
    files = [f for f in Path(dir_path).iterdir() if f.suffix.lower() in IMAGE_EXTS]
    if not files:
        raise RuntimeError("image2 文件夹为空")
    return random.choice(files)


# ================= 核心 =================
def upload_image(server, src):
    url = f"{server}/upload/image"
    suffix = uuid.uuid4().hex[:6]

    if is_url(src):
        data = requests.get(src).content
        name = f"url_{suffix}.png"
        resp = requests.post(url, files={"image": (name, data)})
    else:
        p = Path(src)
        name = f"{p.stem}_{suffix}{p.suffix}"
        resp = requests.post(url, files={"image": (name, open(p, "rb"))})

    resp.raise_for_status()
    return resp.json()["name"]


def queue_prompt(server, prompt):
    r = requests.post(f"{server}/prompt", json={"prompt": prompt})

    if r.status_code != 200:
        print("\n🔥 COMFYUI ERROR:")
        try:
            print(json.dumps(r.json(), indent=2, ensure_ascii=False))
        except:
            print(r.text)
        print("🔥 END\n")
        raise RuntimeError("Prompt failed")

    return r.json()["prompt_id"]


def wait_output(server, pid, save_node):
    start = time.time()

    while True:
        r = requests.get(f"{server}/history/{pid}")
        data = r.json().get(pid, {})

        # 失败检测
        if data.get("status", {}).get("status_str") == "error":
            raise RuntimeError("ComfyUI执行失败")

        outputs = data.get("outputs", {})
        imgs = outputs.get(save_node, {}).get("images", [])

        if imgs:
            return imgs

        if time.time() - start > 300:
            raise TimeoutError("超时")

        time.sleep(1)


def download(server, imgs, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, meta in enumerate(imgs):
        url = f"{server}/view?filename={meta['filename']}&type=output"
        data = requests.get(url).content

        img = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
        if img is None:
            raise RuntimeError("解码失败")

        out = out_dir / f"{name}_{i}.jpg"
        cv2.imwrite(str(out), img)
        print(f"[SAVE] {out}")


def run_one(src, workflow, server, args):
    for attempt in range(MAX_RETRY):
        try:
            # 上传主图
            up = upload_image(server, src)

            # image2
            up2 = None
            if args.image2_dir and args.image2_node_id:
                try:
                    p2 = get_random_image(args.image2_dir)
                    up2 = upload_image(server, str(p2))
                except Exception as e:
                    print("[WARN image2]", e)

            # 构造prompt
            p = copy.deepcopy(workflow)
            p[args.load_image_node_id]["inputs"]["image"] = up

            if up2:
                p[args.image2_node_id]["inputs"]["image"] = up2

            # ================= 核心修改：保留原目录结构 =================
            src_path = Path(src)
            # 文件名（不含后缀）
            file_stem = src_path.stem
            
            # 构建输出路径：输出根目录 + 原文件相对路径（不含文件名）
            if is_url(src):
                # URL 直接放在输出根目录
                final_output_dir = Path(args.output_dir)
            else:
                # 本地文件：保留目录结构
                final_output_dir = Path(args.output_dir) / src_path.parent

            # ComfyUI 保存节点的前缀（只需要文件名，不需要路径）
            p[args.save_image_node_id]["inputs"]["filename_prefix"] = file_stem
            # ============================================================

            # 提交
            pid = queue_prompt(server, p)

            # 等待
            imgs = wait_output(server, pid, args.save_image_node_id)

            # 下载（使用带目录结构的输出路径）
            download(server, imgs, final_output_dir, file_stem)

            return True

        except Exception as e:
            print(f"[RETRY {attempt+1}] {e}")
            time.sleep(2)

    raise RuntimeError("多次失败")


# ================= 主流程 =================
def main():
    args = parse_args()

    workflow = json.load(open(args.workflow))
    servers = normalize_servers(args.servers)

    # 健康检查
    for s in servers:
        try:
            requests.get(f"{s}/system_stats", timeout=3)
            print(f"[OK] {s}")
        except:
            raise RuntimeError(f"ComfyUI挂了: {s}")

    sources = list(iter_sources(args.input_list))

    with ThreadPoolExecutor(max_workers=len(servers)) as pool:
        futures = []

        for i, src in enumerate(sources):
            server = servers[i % len(servers)]
            futures.append(pool.submit(run_one, src, workflow, server, args))

        for f in as_completed(futures):
            try:
                f.result()
            except Exception as e:
                print("[FATAL]", e)
                exit(1)


if __name__ == "__main__":
    main()