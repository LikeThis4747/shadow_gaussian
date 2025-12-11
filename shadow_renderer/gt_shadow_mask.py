import numpy as np
import cv2
import os
import matplotlib.pyplot as plt

# 原批量处理代码（已注释）
# input_origin_folder = "/home/disk1/shadow_dataset/INS_Dataset/train/test_mask/origin"
# input_gt_folder = "/home/disk1/shadow_dataset/INS_Dataset/train/test_mask/shadow_free"
# output_folder = "/home/disk1/shadow_dataset/INS_Dataset/train/test_mask/shadow_mask"

input_origin_folder = "/home/wsq/ENVS/ref-gaussian/data/origin/scene008/images"
input_gt_folder = "/home/wsq/ENVS/ref-gaussian/data/origin/scene008_shadowfree/images"
output_folder = "/home/wsq/ENVS/ref-gaussian/data/origin/scene008/shadow_mask"
i=0
step=0
for origin_filename, gt_filename in zip(sorted(os.listdir(input_origin_folder)), sorted(os.listdir(input_gt_folder))):
    i += 1
    if origin_filename.endswith('.jpg') or origin_filename.endswith('.png') or origin_filename.endswith('.jpeg') or origin_filename.endswith('.JPG'):  # 可以根据需要添加其他图像格式
        input_origin_path = os.path.join(input_origin_folder, origin_filename)
        input_gt_path = os.path.join(input_gt_folder, gt_filename)
        output_path = os.path.join(output_folder, origin_filename)

        origin = cv2.imread(input_origin_path, cv2.IMREAD_GRAYSCALE)
        shadow_free = cv2.imread(input_gt_path, cv2.IMREAD_GRAYSCALE)

        origin = np.array(origin)
        shadow_free = np.array(shadow_free)
        origin = origin.astype(float)/255.0
        shadow_free = shadow_free.astype(float)/255.0

        # origin = cv2.GaussianBlur(origin, (3,3), 0)
        # # shadow_free = cv2.GaussianBlur(shadow_free, (3,3), 0)

        # cv2.imshow("11", origin)
        # cv2.waitKey(0)
        # cv2.imshow("11", shadow_free)
        # cv2.waitKey(0)
        shadow_mask = (shadow_free - origin) / (origin + 1e-6)

        # shadow_mask = np.where(shadow_mask > 0.5, 1, 0)

        shadow_mask = np.clip(shadow_mask, 0, 1)

        shadow_mask = shadow_mask * 255

        shadow_mask = shadow_mask.astype(np.uint8)

        shadow_mask = cv2.medianBlur(shadow_mask, ksize=3)

        cv2.imwrite(output_path, shadow_mask)
        # plt.imsave(output_path,shadow_mask, cmap='viridis')
        print(output_path)
        step += 1
    else:
        print(origin_filename)
print(i)
print(step)
