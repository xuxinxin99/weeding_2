# 由 nx 同名文件改编

# -*- coding: utf-8 -*-

# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#=================================  nanosam =============================================================

"""
import numpy as np
import matplotlib.pyplot as plt
import PIL.Image
from PIL import Image
import argparse
from nanosam.utils.predictor import Predictor


import json
import os

import numpy as np
from PIL import Image
from tqdm import tqdm

import time
import cv2

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--image_encoder", type=str, default="data/resnet18_image_encoder.engine")
    parser.add_argument("--mask_decoder", type=str, default="data/mobile_sam_mask_decoder.engine")
    args = parser.parse_args()
        
    # Instantiate TensorRT predictor
    predictor = Predictor(
        args.image_encoder,
        args.mask_decoder
    )


# load img and prompts
img_root = '/home/xxx/weeding/segment-anything/original_images'
# img_root = 'weed_data/'

save_root = '/home/xxx/weeding/segment-anything/output_images'
save_masks = save_root + 'masks_new/'
save_qualities = save_root + 'qualities_new.json'
mask_qualities = dict()

# 存放目标检测输出的杂草框
box_weed=[]

# prompt: 无提示，文字提示(human)，框提示，黑白mask提示
files = os.listdir(img_root)
for file in tqdm(files):
    if file.endswith('.txt'):
        name_box = file.split('.')[0]
        with open(img_root + file, 'r') as f:
            cnt = 0
            for line in f:
                cls, box = int(line.split(' ')[0]), list(map(float, line.split(' ')[1:5]))
                if cls == 0:
                    start_time=time.time()
                    img_name = name_box + '.jpeg'
                    img_path = img_root + img_name
                    
                    # img = np.array(Image.open(img_path))
                    img = PIL.Image.open(img_path)
                    # 获取图像的大小（宽度，高度）  
                    # width, height = img.size  
                    # print(f"Width: {width}, Height: {height}") 
                    box = np.array([(box[0] - box[2] / 2) * 640, (box[1] - box[3] / 2) * 480, (box[0] + box[2] / 2) * 640, (box[1] + box[3] / 2) * 480])
                    # predict
                    print("1111111111111111111111111111111111111")
                    predictor.set_image(img)
                    print("2222222222222222222222222222222222222")
                    # masks, qualities, low_resolutions = predictor.predict(box=box, multimask_output=False)
                    point_labels = np.array([2, 3])
                    points = np.array([
                            [box[0], box[1]],
                            [box[2], box[3]]
                        ])
                    masks, qualities, low_resolutions = predictor.predict(points=points, point_labels=point_labels)
                    
                    print(masks.shape)
                    print(qualities.shape)
                    if qualities[0, 0] < 0.9:
                        point_coords = np.array([[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]])
                        print(point_coords)
                        predictor.set_image(img)
                        point_labels = np.array([1, 2, 3])
                        points = np.array([
                                point_coords[0],
                                [box[0], box[1]],
                                [box[2], box[3]]
                            ])
                        masks, qualities, low_resolutions = predictor.predict(points=points, point_labels=point_labels)

                    # 取出第一个通道的数据，并保持批次维度  
                    mask = masks[0, 0, :, :] 
                    # 如果你想将张量转换为 NumPy 数组进行计算  
                    mask_np = mask.cpu().numpy()  # 假设你的张量在 GPU 上，你需要先将其移动到 CPU  
                    nonzero = (  
                        np.count_nonzero(mask_np[0:10, 0:10]) +  
                        np.count_nonzero(mask_np[630:640, 470:480]) +  
                        np.count_nonzero(mask_np[0:10, 470:480]) +  
                        np.count_nonzero(mask_np[630:640, 0:10])  
                    )  
                    if nonzero > 250:
                        mask_bool = mask[0].bool()  # 将 mask 转换为布尔类型  
                        mask[0] = ~mask_bool  # 对布尔类型的 mask 进行按位取反

                    # 确保 mask_np 是一个二维数组  
                    assert mask_np.ndim == 2, "mask_np should be a 2D array"  
                    
                    quality = qualities[0, 0]

                    # 将布尔类型的0和1转换为8位位图中的0和255
                    mask_np = np.asarray(mask_np, dtype=np.uint8) * 255

                    # 创建一个pillow图片对象并保存
                    mask = Image.fromarray(mask_np)
                    mask.save(save_masks + name_box + '_' + str(cnt) + '_mask.jpeg')
                    mask_qualities[name_box + '_' + str(cnt) + '_mask'] = float(quality)
                    cnt += 1
                    end_time=time.time()
                    run_time=end_time - start_time
                    print("运行时间:", run_time, "s")
                
                if cls == 1:
                    box_weed.append(box)
            print(name_box + ' finished')
with open(save_qualities, 'w') as q:
    print(json.dumps(mask_qualities), file=q)
"""

#=================================  SAM =============================================================


import json
import os

import numpy as np
from PIL import Image
from tqdm import tqdm

from segment_anything import SamPredictor, sam_model_registry

import time


# load model
sam = sam_model_registry["vit_b"](checkpoint="checkpoint/sam_vit_b_01ec64.pth")
predictor = SamPredictor(sam)

# load img and prompts
img_root = 'original_images/'

save_root = 'output_images/'
save_masks = save_root + 'masks_new/'
save_qualities = save_root + 'qualities_new.json'
mask_qualities = dict()

# 存放目标检测输出的杂草框
box_weed=[]

# prompt: 无提示，文字提示(human)，框提示，黑白mask提示
files = os.listdir(img_root)
for file in tqdm(files):
    if file.endswith('.txt'):
        name_box = file.split('.')[0]
        with open(img_root + file, 'r') as f:
            cnt = 0
            for line in f:
                cls, box = int(line.split(' ')[0]), list(map(float, line.split(' ')[1:]))
                if cls == 0:
                    img_name = name_box + '.jpeg'
                    img_path = img_root + img_name
                    img = np.array(Image.open(img_path))
                    box = np.array([(box[0] - box[2] / 2) * 512, (box[1] - box[3] / 2) * 512, (box[0] + box[2] / 2) * 512, (box[1] + box[3] / 2) * 512])
                    # predict
                    predictor.set_image(img)
                    start_time = time.time() # 开始计时
                    masks, qualities, low_resolutions = predictor.predict(box=box, multimask_output=False)
                    end_time = time.time() # 结束计时
                    run_time = end_time - start_time
                    print("运行时间为：", run_time, "s")

                    if qualities[0] < 0.9:
                        point_coords = np.array([[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]])
                        point_labels = np.array([1])
                        predictor.set_image(img)
                        masks, qualities, low_resolutions = predictor.predict(box=box, point_labels=point_labels,
                                                                              point_coords=point_coords, multimask_output=False)

                    mask = masks[0]
                    nonzero = np.count_nonzero(mask[0:10,0:10]) + np.count_nonzero(mask[502:513,502:513]) + np.count_nonzero(mask[0:10,502:513]) + np.count_nonzero(mask[502:513,0:10])
                    if nonzero > 250:
                        mask = ~mask
                    quality = qualities[0]

                    # 将布尔类型的0和1转换为8位位图中的0和255
                    mask = np.asarray(mask, dtype=np.uint8) * 255

                    # 创建一个pillow图片对象并保存
                    mask = Image.fromarray(mask)
                    mask.save(save_masks + name_box + '_' + str(cnt) + '_mask.jpeg')
                    mask_qualities[name_box + '_' + str(cnt) + '_mask'] = float(quality)
                    cnt += 1
                    
                if cls == 1:
                    box_weed.append(box)
            print(name_box + ' finished')
with open(save_qualities, 'w') as q:
    print(json.dumps(mask_qualities), file=q)


#=================================  get center =============================================================


import cv2
import numpy as np

optimized = True



#========================================== segment by color  ================================================
def ExG_filter(img):
    img1 = np.array(img, dtype='int')  # 转换成int型，不然会导致数据溢出
    # 超绿灰度图
    b, g, r = cv2.split(img1)
    ExG = 2 * g - r - b
    [m, n] = ExG.shape

    for i in range(m):
        for j in range(n):
            if ExG[i, j] < 0:
                ExG[i, j] = 0
            elif ExG[i, j] > 255:
                ExG[i, j] = 255

    ExG = np.array(ExG, dtype='uint8')  # 重新转换成uint8类型
    ret2, th2 = cv2.threshold(ExG, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return ret2, th2

def MExG_filter(img):
    img1 = np.array(img, dtype='int')  # 转换成int型，不然会导致数据溢出
    # 超绿灰度图
    b, g, r = cv2.split(img1)
    ExG = 1.262 * g - 0.884 * r - 0.311 * b
    [m, n] = ExG.shape

    for i in range(m):
        for j in range(n):
            if g[i, j] < r[i, j] or g[i, j] < b[i, j]:
                ExG[i, j] = 0
            elif ExG[i, j] < 0:
                ExG[i, j] = 0
            elif ExG[i, j] > 255:
                ExG[i, j] = 255

    ExG = np.array(ExG, dtype='uint8')  # 重新转换成uint8类型
    ret2, th2 = cv2.threshold(ExG, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return ret2, th2

def color_filter(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # HSV 的下界限
    lower_red = np.array([35, 70, 50])
    # HSV 的上界限
    upper_red = np.array([70, 255, 255])

    # 通过上下限提取范围内的掩模mask
    mask = cv2.inRange(hsv, lower_red, upper_red)
    return mask

#通过OpenCV读取图片信息 299 3 14
img = cv2.imread("/home/xxx/weeding/segment-anything/original_images/agri_0_106.jpeg")
# img = cv2.imread("weed_data/agri_0_57.jpeg")


mask1 = color_filter(img)
_, mask2 = ExG_filter(img)
_, mask3 = MExG_filter(img)

mask = mask3

if optimized:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    mask = cv2.dilate(mask, kernel, iterations=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    mask = cv2.erode(mask, kernel, iterations=2)

img = cv2.resize(img,(640,480))
mask = cv2.resize(mask,(640,480))

cv2.imwrite('/home/xxx/weeding/segment-anything/output_images/all_mask.jpeg', mask)

# cv2.imshow("img", img)
# cv2.imshow("mask", mask)
cv2.waitKey(0)
cv2.destroyAllWindows()



#==================================================== visual_diff ========================================================================
import cv2  
import numpy as np  
import os  
import glob  
  
# 替换为你的图片路径和输出路径  
img0_path = '/home/xxx/weeding/segment-anything/output_images/all_mask.jpeg'  
img1_dir = '/home/xxx/weeding/segment-anything/output_images/masks_new/'  
output_path = '/home/xxx/weeding/segment-anything/output_images/diff.jpg'  
  
# 读取基准图片img0  
img0 = cv2.imread(img0_path, cv2.IMREAD_GRAYSCALE)  
  
# 获取img1_dir目录下所有的JPEG文件，并排序  
img1_files = sorted(glob.glob(os.path.join(img1_dir, '*.jpeg')))  
  
# 如果img1_files为空，则没有图片可以处理，直接退出  
if not img1_files:  
    print("No images found in the directory.")
    # 保存原始图片
    cv2.imwrite(output_path, img0)
    
else:
    # 读取第一张img1图片，并计算与img0的差值，得到base_diff  
    img1_path = img1_files[0]  
    img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)  
    img1 = cv2.resize(img1, (img0.shape[1], img0.shape[0]))  
    
    kernel = np.ones((7, 7), np.uint8)  # 定义膨胀操作的核  
    dilated_1 = cv2.dilate(img1, kernel, iterations=1)  
    diff = cv2.subtract(img0, dilated_1)  
    
    # 从第二张图片开始遍历，与base_diff做差并保存结果  
    for idx, img1_path in enumerate(img1_files[1:], start=2):  # 从第二张图片开始  
        img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)  
        img1 = cv2.resize(img1, (img0.shape[1], img0.shape[0]))  
        
        # 膨胀并计算差值
        kernel = np.ones((7, 7), np.uint8)  # 定义膨胀操作的核   
        dilated_1 = cv2.dilate(img1, kernel, iterations=1)  
        diff = cv2.subtract(diff, dilated_1)  
        
    # 保存差值图片
    cv2.imwrite(output_path, diff)  
    
    print("Difference images have been saved to the output directory.")




#==================================================== get contour center========================================================================

def find_connected_components_centers(binary_image):
    # 寻找连通域
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_image, connectivity=8)

    # 去除背景（label为0）
    centers = centroids[1:]

    return centers

def is_point_in_box(point, box):  
    # box是一个列表，包含[x, y, w, h]，其中x, y是归一化的中心点坐标，w, h是归一化的宽度和高度  
    # 将归一化的中心点坐标和宽度高度转换为原始图像的坐标  
    center_x = int(box[0] * 480)  # x方向不乘以640是因为yolov5输出框的x方向有个640*480的缩放
    center_y = int(box[1] * 480)  
    width = int(box[2] * 480)  
    height = int(box[3] * 480)  
      
    # 计算检测框的左上角和右下角坐标  
    x_min = max(100, center_x - width // 2)  # 确保x_min不会小于0  
    y_min = max(100, center_y - height // 2)  # 确保y_min不会小于0  
    x_max = min(550, center_x + width // 2)  # 确保x_max不会大于图像的宽度  
    y_max = min(380, center_y + height // 2)  # 确保y_max不会大于图像的高度  
      
    # 检查点是否在检测框内  
    point_x, point_y = point  
    return x_min <= point_x <= x_max and y_min <= point_y <= y_max  

files = ['diff.jpg']

for file_name in files:
    # 读取二值图像
    original_image = cv2.imread(f'/home/xxx/weeding/segment-anything/output_images/{file_name}', cv2.IMREAD_GRAYSCALE)
    # 将图像大小调整为640x480, 
    original_image = cv2.resize(original_image, (640, 480))  
    print("box_weed:", box_weed)

    binary_image = original_image.copy()

    IF_OPTIMIZE = True

    # 对图像进行处理（二值化、阈值化等）
    # 这里假设您已经有了一个二值图像，如果没有，您可以使用适当的方法将图像转换为二值图像
    ret, binary_image = cv2.threshold(binary_image, 127, 255, cv2.THRESH_BINARY)


    if IF_OPTIMIZE:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary_image = cv2.erode(binary_image, kernel, iterations=5)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary_image = cv2.dilate(binary_image, kernel, iterations=5)


    # 计算连通域中心
    centers = find_connected_components_centers(binary_image)

    # 按照y坐标从小到大排序  
    sorted_indices = np.argsort(centers[:, 1])
    centers = centers[sorted_indices]

    # 打印连通域中心
    file_path = '/home/xxx/weeding/segment-anything/output_images/pixel_coordinates.txt'
    with open(file_path, 'w') as file:
        for center in centers:
            # 遍历box_weed中的每个检测框  
            # for box in box_weed:  
            #     if is_point_in_box(center, box):  
                    center_x, center_y = int(center[0]), int(center[1])
                    cv2.circle(original_image, (center_x, center_y), 7, 128, -1)
                    
                    file.write(str(center_x)+' ') 
                    file.write(str(center_y))
                    file.write('\n')

    cv2.imwrite(f"/home/xxx/weeding/segment-anything/output_images/contour_{file_name}", original_image)













"""
# 目标检测可视化
# 读取图像  
image_path = '/home/xxx/weeding/segment-anything/original_images/agri_0_106.jpeg'  
image = cv2.imread(image_path)  
height, width, _ = image.shape  # 480 640
  
# 绘制检测框的函数  
def draw_boxes(image, boxes, color=(0, 255, 0), thickness=2):  
    for box in boxes:  
        x, y, w, h = box  
        # 将归一化的中心点坐标和宽度高度转换为原始图像的坐标  
        center_x = int(x * 480)  
        center_y = int(y * 480)  
        width = int(w * 480)  
        height = int(h * 480)  
        
        # 计算检测框的左上角和右下角坐标  
        x_min = max(0, center_x - width // 2)  # 确保x_min不会小于0  
        y_min = max(0, center_y - height // 2)  # 确保y_min不会小于0  
        x_max = min(640, center_x + width // 2)  # 确保x_max不会大于图像的宽度  
        y_max = min(480, center_y + height // 2)  # 确保y_max不会大于图像的高度  
          
        # 绘制矩形框  
        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, thickness)  
    return image  
  
# 在图像上绘制检测框  
image_with_boxes = draw_boxes(image, box_weed)  
  
# 如果需要保存图像  
cv2.imwrite('image_with_boxes.jpeg', image_with_boxes)
"""