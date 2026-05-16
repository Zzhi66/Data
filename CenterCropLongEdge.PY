import os
from pathlib import Path
from PIL import Image

def preprocess_image(input_path, output_path, target_size=256):
    """处理单张图片：中心裁剪 + 缩放"""
    try:
        with Image.open(input_path) as img:
            img = img.convert('RGB')
            width, height = img.size

            # 计算中心裁剪坐标
            new_edge = min(width, height)
            left = (width - new_edge) / 2
            top = (height - new_edge) / 2
            right = (width + new_edge) / 2
            bottom = (height + new_edge) / 2

            img_cropped = img.crop((left, top, right, bottom))
            img_resized = img_cropped.resize((target_size, target_size), Image.Resampling.LANCZOS)
            
            img_resized.save(output_path, "JPEG", quality=95)
    except Exception as e:
        print(f"跳过损坏文件 {input_path}: {e}")

def process_dataset(src_root, dst_root, size=256):
    # 使用 pathlib 处理路径更方便
    src_root = Path(src_root)
    dst_root = Path(dst_root)

    # 支持的图像格式
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

    print(f"开始处理数据集: {src_root} -> {dst_root}")

    # os.walk 会递归遍历所有子目录
    for root, dirs, files in os.walk(src_root):
        for filename in files:
            if filename.lower().endswith(exts):
                # 1. 构造原始文件的完整路径
                file_path = Path(root) / filename
                
                # 2. 计算相对路径，以便在目标文件夹中重建结构
                relative_path = file_path.relative_to(src_root)
                save_path = dst_root / relative_path

                # 3. 确保目标子目录存在
                save_path.parent.mkdir(parents=True, exist_ok=True)

                # 4. 执行处理
                preprocess_image(file_path, save_path, size)
                
    print("\n✅ 数据集结构处理完成！")

if __name__ == "__main__":
    # 修改这里
    SOURCE_DATASET = '/root/shared-nvme/Lzz-diffuser/Lzz-Data_Texture/Data/HRTD-master'    # 原始分类数据集根目录
    TARGET_DATASET = '/root/shared-nvme/Lzz-diffuser/Lzz-Data_Texture/Data/HRTD-Center-256'   # 处理后的数据集根目录
    
    process_dataset(SOURCE_DATASET, TARGET_DATASET, 256)