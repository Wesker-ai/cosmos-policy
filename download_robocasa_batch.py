#!/usr/bin/env python3
"""
分批下载策略：先下载文件列表，然后逐个下载文件
避免在最后阶段重新获取文件列表导致的超时
"""
import os
import time
from huggingface_hub import HfApi, hf_hub_download

def download_dataset_robust():
    api = HfApi()
    repo_id = "nvidia/RoboCasa-Cosmos-Policy"
    local_dir = "RoboCasa-Cosmos-Policy"

    os.makedirs(local_dir, exist_ok=True)

    print("步骤1: 获取文件列表（可能需要几分钟）...")
    retry_count = 0
    max_retries = 5

    while retry_count < max_retries:
        try:
            files = list(api.list_repo_tree(
                repo_id=repo_id,
                repo_type="dataset",
                recursive=True,
            ))
            # 只保留文件，过滤掉目录
            files = [f for f in files if hasattr(f, 'size') and f.size is not None]
            print(f"✓ 找到 {len(files)} 个文件\n")
            break
        except Exception as e:
            retry_count += 1
            print(f"获取文件列表失败 (尝试 {retry_count}/{max_retries}): {e}")
            if retry_count < max_retries:
                wait = 10 * retry_count
                print(f"等待 {wait} 秒后重试...\n")
                time.sleep(wait)
            else:
                print("无法获取文件列表，退出")
                return False

    print("步骤2: 逐个下载文件...")
    total_size = sum(f.size for f in files)
    downloaded_size = 0

    for i, file_info in enumerate(files, 1):
        file_path = file_info.path
        local_file = os.path.join(local_dir, file_path)

        # 检查文件是否已存在且大小正确
        if os.path.exists(local_file):
            local_size = os.path.getsize(local_file)
            if local_size == file_info.size:
                print(f"[{i}/{len(files)}] ✓ 跳过（已存在）: {file_path}")
                downloaded_size += file_info.size
                continue

        # 下载文件，带重试
        retry = 0
        while retry < 3:
            try:
                print(f"[{i}/{len(files)}] 下载中: {file_path} ({file_info.size / 1024 / 1024:.1f} MB)")
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=file_path,
                    local_dir=local_dir,
                    local_dir_use_symlinks=False,
                    resume_download=True,
                )
                downloaded_size += file_info.size
                progress = downloaded_size / total_size * 100
                print(f"    ✓ 完成 | 总进度: {progress:.1f}%\n")
                break
            except Exception as e:
                retry += 1
                print(f"    ✗ 失败 (尝试 {retry}/3): {e}")
                if retry < 3:
                    time.sleep(5 * retry)
                else:
                    print(f"    跳过此文件，稍后可手动重试\n")

    print("\n" + "="*60)
    print("下载流程完成！")
    print("="*60)
    return True

if __name__ == "__main__":
    download_dataset_robust()
