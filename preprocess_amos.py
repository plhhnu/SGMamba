import os
import numpy as np
import SimpleITK as sitk
import pickle
from tqdm import tqdm
import multiprocessing

# ---------------- 配置 ----------------
root_dir = "/data/NAS_DATA_Department_Of_Sciences/tmp/zzy/SegMamba-main/amos/amos22"
output_base = os.path.join(root_dir, "preprocessed_v3")  # 改为v3以区分之前的版本
TARGET_SHAPE = (128, 128, 128)  # 改为128尺寸
TARGET_SPACING = (1.5, 1.5, 1.5)
MAX_LABEL = 13  # 过滤14、15类后，最大标签为13

os.makedirs(output_base, exist_ok=True)


# ---------------- 工具函数 ----------------
def resample_to_spacing(image: sitk.Image, target_spacing, is_label=False):
    """重采样函数"""
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()

    new_size = [
        int(round(original_size[0] * original_spacing[0] / target_spacing[0])),
        int(round(original_size[1] * original_spacing[1] / target_spacing[1])),
        int(round(original_size[2] * original_spacing[2] / target_spacing[2]))
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())

    if is_label:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    else:
        resampler.SetInterpolator(sitk.sitkLinear)

    return resampler.Execute(image)


def normalize_ct_intensity(img_np):
    """CT值归一化"""
    img_np = img_np.astype(np.float32)
    img_np = np.clip(img_np, -200, 400)

    mean = img_np.mean()
    std = img_np.std()

    if std < 1e-5:
        std = 1.0

    img_np = (img_np - mean) / std
    return img_np


def filter_rare_classes(seg_np):
    """过滤掉14、15类器官"""
    seg_np = seg_np.copy()
    seg_np[seg_np == 14] = 0  # 膀胱 -> 背景
    seg_np[seg_np == 15] = 0  # 前列腺/子宫 -> 背景
    return seg_np


def crop_or_pad_simple(img, target_shape):
    """修复后的中心裁剪填充函数"""
    result = np.zeros(target_shape, dtype=img.dtype)
    src_shape = img.shape

    # 计算每个维度的裁剪/填充参数
    crop_starts = []
    crop_ends = []
    pad_starts = []
    pad_ends = []

    for i in range(3):
        # 如果需要裁剪
        if src_shape[i] > target_shape[i]:
            crop_start = (src_shape[i] - target_shape[i]) // 2
            crop_end = crop_start + target_shape[i]
            pad_start = 0
            pad_end = target_shape[i]
        # 如果需要填充
        else:
            crop_start = 0
            crop_end = src_shape[i]
            pad_start = (target_shape[i] - src_shape[i]) // 2
            pad_end = pad_start + src_shape[i]

        crop_starts.append(crop_start)
        crop_ends.append(crop_end)
        pad_starts.append(pad_start)
        pad_ends.append(pad_end)

    # 执行裁剪和填充
    result[
    pad_starts[0]:pad_ends[0],
    pad_starts[1]:pad_ends[1],
    pad_starts[2]:pad_ends[2]
    ] = img[
        crop_starts[0]:crop_ends[0],
        crop_starts[1]:crop_ends[1],
        crop_starts[2]:crop_ends[2]
        ]

    return result


def get_class_locations(seg_np):
    """获取每个类别的位置信息"""
    class_locations = {}
    for class_id in range(1, MAX_LABEL + 1):  # 1-13
        positions = np.argwhere(seg_np == class_id)
        if len(positions) > 0:
            # 取该类别的中心位置
            center = np.mean(positions, axis=0).astype(int)
            class_locations[class_id] = center.tolist()
    return class_locations


# ---------------- 核心处理 ----------------
def process_case_improved(img_path, label_path, out_dir):
    case_id = os.path.basename(img_path).replace(".nii.gz", "")
    try:
        # --- 图像 ---
        sitk_img = sitk.ReadImage(img_path)
        img_rs = resample_to_spacing(sitk_img, TARGET_SPACING)
        img_np = sitk.GetArrayFromImage(img_rs)

        # --- 标签 ---
        sitk_seg = sitk.ReadImage(label_path)
        seg_rs = resample_to_spacing(sitk_seg, TARGET_SPACING, is_label=True)
        seg_np = sitk.GetArrayFromImage(seg_rs).astype(np.uint8)

        # 过滤14、15类器官
        seg_np = filter_rare_classes(seg_np)
        seg_np = np.clip(seg_np, 0, MAX_LABEL)

        # 直接使用简单的中心裁剪填充
        seg_cropped = crop_or_pad_simple(seg_np, TARGET_SHAPE)
        img_cropped = crop_or_pad_simple(img_np, TARGET_SHAPE)
        img_cropped = normalize_ct_intensity(img_cropped)

        # 获取类别位置信息
        class_locations = get_class_locations(seg_cropped)

        # 添加通道维度
        img_cropped = img_cropped[None, ...]  # [1, D, H, W]
        seg_cropped = seg_cropped[None, ...]  # [1, D, H, W]

        # --- 保存四个文件 ---
        # 1. 图像 .npy 文件
        np.save(os.path.join(out_dir, f"{case_id}.npy"), img_cropped)

        # 2. 标签 .npy 文件
        np.save(os.path.join(out_dir, f"{case_id}_seg.npy"), seg_cropped)

        # 3. 压缩格式 .npz 文件
        np.savez_compressed(
            os.path.join(out_dir, f"{case_id}.npz"),
            image=img_cropped.astype(np.float32),
            label=seg_cropped.astype(np.uint8)
        )

        # 4. 元数据 .pkl 文件 - 添加所有必需字段
        properties = {
            "spacing": TARGET_SPACING,
            "original_spacing": sitk_img.GetSpacing(),
            "original_size": sitk_img.GetSize(),
            "case_id": case_id,
            "num_classes": 14,  # 明确类别数量
            "class_locations": class_locations,  # 添加class_locations字段
            "itk_origin": sitk_img.GetOrigin(),
            "itk_direction": sitk_img.GetDirection(),
            "crop_bbox": [0, 0, 0, TARGET_SHAPE[0], TARGET_SHAPE[1], TARGET_SHAPE[2]],  # 添加裁剪边界框
            "size_after_cropping": TARGET_SHAPE,
            "size_before_cropping": img_np.shape,
            "filtered_classes": [14, 15],  # 记录被过滤的类别
            "image_stats": {
                "min": float(img_cropped.min()),
                "max": float(img_cropped.max()),
                "mean": float(img_cropped.mean()),
                "std": float(img_cropped.std())
            }
        }

        with open(os.path.join(out_dir, f"{case_id}.pkl"), "wb") as f:
            pickle.dump(properties, f)

        return True  # 成功处理

    except Exception as e:
        print(f"❌ 处理失败: {case_id}, error: {e}")
        import traceback
        traceback.print_exc()
        return False  # 处理失败


# ---------------- 批处理函数 ----------------
def batch_process_improved(subset):
    if subset == "train":
        images_dir = os.path.join(root_dir, "imagesTr")
        labels_dir = os.path.join(root_dir, "labelsTr")
        out_dir = os.path.join(output_base, "fullres_train")
        expected_count = 240
    elif subset == "val":
        images_dir = os.path.join(root_dir, "imagesVa")
        labels_dir = os.path.join(root_dir, "labelsVa")
        out_dir = os.path.join(output_base, "fullres_val")
        expected_count = 120
    else:
        raise ValueError(subset)

    os.makedirs(out_dir, exist_ok=True)
    all_images = sorted([f for f in os.listdir(images_dir) if f.endswith(".nii.gz")])

    # 验证文件数量
    actual_count = len(all_images)
    if actual_count != expected_count:
        print(f"⚠️  警告: {subset}集期望{expected_count}个样本，实际找到{actual_count}个")

    args = [(os.path.join(images_dir, f), os.path.join(labels_dir, f), out_dir) for f in all_images]

    print(f"[{subset}] 开始处理，共 {len(args)} 个样本")
    print(f"目标尺寸: {TARGET_SHAPE}, 目标间距: {TARGET_SPACING}")
    print(f"类别数量: 14 (已过滤类别14和15)")

    num_proc = min(multiprocessing.cpu_count(), 4)

    # 使用进度条并统计成功/失败数量
    success_count = 0
    fail_count = 0

    with multiprocessing.Pool(processes=num_proc) as pool:
        results = list(tqdm(
            pool.starmap(process_case_improved, args),
            total=len(args),
            desc=f"处理{subset}集",
            ncols=100
        ))

    # 统计结果
    success_count = sum(results)
    fail_count = len(results) - success_count

    print(f"✅ [{subset}] 处理完成: {success_count} 成功, {fail_count} 失败")


# ---------------- 主函数 ----------------
if __name__ == "__main__":
    print("AMOS数据集预处理 - 128尺寸版本")
    print("=" * 60)
    print(f"目标尺寸: {TARGET_SHAPE}")
    print(f"目标间距: {TARGET_SPACING}")
    print(f"输出目录: {output_base}")
    print("=" * 60)

    batch_process_improved("train")
    batch_process_improved("val")

    print("=" * 60)
    print("✅ 预处理全部完成！")