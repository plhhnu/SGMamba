import os
import glob
import numpy as np
import pickle
import SimpleITK as sitk
from tqdm import tqdm

raw_data_dir = "/data/NAS_DATA_Department_Of_Sciences/tmp/zzy/SegMamba-main/kits23/dataset/"
output_dir = "/data/NAS_DATA_Department_Of_Sciences/tmp/zzy/SegMamba-main/kits23/preprocessed"
os.makedirs(output_dir, exist_ok=True)

target_spacing = (1.0, 1.0, 1.0)
VALID_LABELS = [0, 1, 2]  # 背景, 肾脏, 肿瘤


def normalize_ct_intensity(image_array):
    """更稳定的CT图像归一化"""
    # 先限制在合理的CT值范围内
    image_array = np.clip(image_array, -200, 400)

    # 使用掩码计算统计量（排除空气和极端值）
    mask = (image_array > -150) & (image_array < 350)
    if np.sum(mask) > 100:  # 确保有足够的组织体素
        tissue_pixels = image_array[mask]
        mean = np.mean(tissue_pixels)
        std = np.std(tissue_pixels)
        std = max(std, 1e-5)  # 避免除零

        # 归一化
        normalized = (image_array - mean) / std
        # 最终裁剪到合理范围
        normalized = np.clip(normalized, -3, 3)
    else:
        normalized = np.zeros_like(image_array)

    return normalized


def validate_labels(seg_np, case_id):
    """验证标签数据"""
    unique_labels = np.unique(seg_np)
    print(f"Case {case_id} raw labels: {unique_labels}")

    # 检查是否有无效标签
    invalid_labels = set(unique_labels) - set(VALID_LABELS)
    if invalid_labels:
        print(f"⚠️ Case {case_id} has invalid labels: {invalid_labels}")
        return False

    # 检查标签分布
    label_counts = {}
    for label in VALID_LABELS:
        count = np.sum(seg_np == label)
        label_counts[label] = count
        print(f"  Label {label}: {count} voxels")

    # 如果肾脏或肿瘤标签完全缺失，可能需要特别处理
    if label_counts[1] == 0 and label_counts[2] == 0:
        print(f"⚠️ Case {case_id} has no kidney or tumor labels")
        return False

    return True


def resample_image(image, target_spacing, is_label=False):
    """重采样图像"""
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()

    new_size = [
        int(round(original_size[i] * (original_spacing[i] / target_spacing[i])))
        for i in range(3)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())

    if is_label:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    else:
        resampler.SetInterpolator(sitk.sitkBSpline)
        resampler.SetTransform(sitk.Transform())

    return resampler.Execute(image)


def preprocess_case(case_dir):
    """预处理单个病例"""
    # 从路径中提取原始case_id，保持命名一致性
    case_id = os.path.basename(case_dir)  # 如 "case_00000"

    img_path = os.path.join(case_dir, "imaging.nii.gz")
    seg_path = os.path.join(case_dir, "segmentation.nii.gz")

    if not os.path.exists(img_path) or not os.path.exists(seg_path):
        print(f"❌ Skip case {case_id}: missing imaging or segmentation")
        return False

    try:
        # 读取图像
        img = sitk.ReadImage(img_path)
        seg = sitk.ReadImage(seg_path)

        # 重采样
        img_resampled = resample_image(img, target_spacing, is_label=False)
        seg_resampled = resample_image(seg, target_spacing, is_label=True)

        # 转换为numpy数组
        img_np = sitk.GetArrayFromImage(img_resampled).astype(np.float32)
        seg_np = sitk.GetArrayFromImage(seg_resampled).astype(np.uint8)

        # 验证标签
        if not validate_labels(seg_np, case_id):
            print(f"❌ Skip case {case_id}: invalid labels")
            return False

        # 确保标签值在0-2范围内
        seg_np = np.clip(seg_np, 0, 2)

        # 检查是否有标签3（四类样本）
        if 3 in np.unique(seg_np):
            print(f"❌ Skip case {case_id}: contains label 3 (4-class sample)")
            return False

        # 归一化图像
        img_np = normalize_ct_intensity(img_np)

        # 检查图像数据
        if np.isnan(img_np).any() or np.isinf(img_np).any():
            print(f"❌ Skip case {case_id}: image contains NaN or Inf")
            return False

        # 调整维度 [C, D, H, W]
        img_np = img_np[np.newaxis, :]  # [1, D, H, W]
        seg_np = seg_np[np.newaxis, :]  # [1, D, H, W]

        print(f"Case {case_id} final - Image: {img_np.shape}, range [{img_np.min():.3f}, {img_np.max():.3f}], "
              f"Labels: {np.unique(seg_np)}")

        # 保持原有的四类文件保存方式
        # 保存 npy 文件
        np.save(os.path.join(output_dir, f"{case_id}.npy"), img_np)
        np.save(os.path.join(output_dir, f"{case_id}_seg.npy"), seg_np)

        # 保存 npz 文件
        np.savez_compressed(
            os.path.join(output_dir, f"{case_id}.npz"),
            data=img_np,
            label=seg_np
        )

        # 保存 pkl 文件
        class_locations = {}
        for c in VALID_LABELS:
            voxels = np.argwhere(seg_np[0] == c)
            if len(voxels) > 0:
                choice = voxels[np.random.choice(len(voxels))]
                class_locations[c] = choice.astype(np.int32)

        properties = {
            "case_id": case_id,
            "spacing": target_spacing,
            "shape": img_np.shape,
            "class_locations": class_locations
        }

        with open(os.path.join(output_dir, f"{case_id}.pkl"), "wb") as f:
            pickle.dump(properties, f)

        print(f"✅ Processed case {case_id}")
        return True

    except Exception as e:
        print(f"❌ Error processing case {case_id}: {e}")
        return False


def main():
    """主函数"""
    case_dirs = sorted(glob.glob(os.path.join(raw_data_dir, "case_*")))
    print(f"Found {len(case_dirs)} raw cases")

    successful_cases = []
    for case_dir in tqdm(case_dirs):
        if preprocess_case(case_dir):
            case_id = os.path.basename(case_dir)
            successful_cases.append(case_id)

    print(f"\n✅ Preprocessing finished. {len(successful_cases)} cases successfully processed.")
    if successful_cases:
        print(f"Processed cases: {successful_cases}")


if __name__ == "__main__":
    main()