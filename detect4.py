# 结合 SAM
# 加入 while，让程序不停
# 绿色区域检测优化
# 连通域重写
# 连通域中心点应该返回连通域上的点，而不是几何中心

# YOLOv5 🚀 by Ultralytics, GPL-3.0 license
"""
Run YOLOv5 detection inference on images, videos, directories, globs, YouTube, webcam, streams, etc.

Usage - sources:
    $ python detect.py --weights yolov5s.pt --source 0                               # webcam
                                                     img.jpg                         # image
                                                     vid.mp4                         # video
                                                     screen                          # screenshot
                                                     path/                           # directory
                                                     'path/*.jpg'                    # glob
                                                     'https://youtu.be/Zgi9g1ksQHc'  # YouTube
                                                     'rtsp://example.com/media.mp4'  # RTSP, RTMP, HTTP stream

Usage - formats:
    $ python detect.py --weights yolov5s.pt                 # PyTorch
                                 yolov5s.torchscript        # TorchScript
                                 yolov5s.onnx               # ONNX Runtime or OpenCV DNN with --dnn
                                 yolov5s_openvino_model     # OpenVINO
                                 yolov5s.engine             # TensorRT
                                 yolov5s.mlmodel            # CoreML (macOS-only)
                                 yolov5s_saved_model        # TensorFlow SavedModel
                                 yolov5s.pb                 # TensorFlow GraphDef
                                 yolov5s.tflite             # TensorFlow Lite
                                 yolov5s_edgetpu.tflite     # TensorFlow Edge TPU
                                 yolov5s_paddle_model       # PaddlePaddle
"""

import argparse
import os
import platform
import sys
from pathlib import Path

import torch

import time

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from models.common import DetectMultiBackend
from utils.dataloaders import IMG_FORMATS, VID_FORMATS, LoadImages, LoadScreenshots, LoadStreams
from utils.general import (LOGGER, Profile, check_file, check_img_size, check_imshow, check_requirements, colorstr, cv2,
                           increment_path, non_max_suppression, print_args, scale_boxes, strip_optimizer, xyxy2xywh)
from utils.plots import Annotator, colors, save_one_box
from utils.torch_utils import select_device, smart_inference_mode

from segment_anything import SamPredictor, sam_model_registry
import numpy as np
import cv2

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

def remove_small_objects(mask, min_size=500):
    # 找到所有轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 创建一个新的空白掩模
    new_mask = np.zeros(mask.shape, dtype=np.uint8)

    # 遍历每个轮廓
    for contour in contours:
        area = cv2.contourArea(contour)
        # 如果轮廓的面积大于最小面积，则保留
        if area > min_size:
            cv2.drawContours(new_mask, [contour], -1, 255, thickness=cv2.FILLED)

    return new_mask

def dfs(x, y, label, labels, binary_image, centroids):
    # 图像的高度和宽度
    h, w = binary_image.shape
    
    # 定义8个方向的偏移量
    directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    
    # 初始化堆栈，用于DFS
    stack = [(x, y)]
    labels[x, y] = label
    
    # 用于存储连通域的像素点
    pixels = []
    
    # 质心计算用的总坐标和像素数
    sum_x, sum_y, pixel_count = 0, 0, 0
    
    while stack:
        cx, cy = stack.pop()
        
        # 存储像素点
        pixels.append((cx, cy))
        
        # 更新坐标累加和以及像素数
        sum_x += cx
        sum_y += cy
        pixel_count += 1
        
        # 遍历8个方向
        for dx, dy in directions:
            nx, ny = cx + dx, cy + dy
            
            # 检查邻居是否在图像边界内
            if 0 <= nx < h and 0 <= ny < w:
                # 检查邻居是否是白色像素且未被标记
                if binary_image[nx, ny] == 255 and labels[nx, ny] == 0:
                    labels[nx, ny] = label
                    stack.append((nx, ny))
    
    if pixel_count < 2000:
        """
        # 计算质心坐标
        centroid_x = sum_x / pixel_count
        centroid_y = sum_y / pixel_count
        centroids.append((centroid_x, centroid_y))
        """
        
        # 选择连通域中心的一个像素作为中心点
        center_pixel = pixels[len(pixels) // 2]
        centroids.append(center_pixel)

def connected_components_custom(binary_image):
    # 初始化标签矩阵，标签初始为0
    labels = np.zeros(binary_image.shape, dtype=np.int32)
    
    # 初始化标签值
    label = 1
    
    # 存储各个连通域的质心
    centroids = []
    
    # 遍历每个像素
    h, w = binary_image.shape
    for i in range(h):
        for j in range(w):
            # 如果当前像素是白色并且未被标记，则执行DFS
            if binary_image[i, j] == 255 and labels[i, j] == 0:
                dfs(i, j, label, labels, binary_image, centroids)
                label += 1
    
    return labels, label - 1, centroids

"""
def find_connected_components_centers(binary_image):
    # 寻找连通域
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_image, connectivity=8)

    # 去除背景（label为0）
    centers = centroids[1:]

    return centers
"""

def is_point_in_box(point, box):  
    # box是一个列表，包含[x, y, w, h]，其中x, y是归一化的中心点坐标，w, h是归一化的宽度和高度  
    # 将归一化的中心点坐标和宽度高度转换为原始图像的坐标  
    center_x = int(box[0] * 480)  # x方向不乘以640是因为yolov5输出框的x方向有个640*480的缩放
    center_y = int(box[1] * 480)  
    width = int(box[2] * 480)  
    height = int(box[3] * 480)  
      
    # 计算检测框的左上角和右下角坐标  
    x_min = max(160, center_x - width // 2)  # 确保x_min不会小于0  
    y_min = max(5, center_y - height // 2)  # 确保y_min不会小于0  
    x_max = min(480, center_x + width // 2)  # 确保x_max不会大于图像的宽度  
    y_max = min(475, center_y + height // 2)  # 确保y_max不会大于图像的高度  
      
    # 检查点是否在检测框内  
    point_x, point_y = point  
    return x_min <= point_x <= x_max and y_min <= point_y <= y_max  

def is_point_in_pot(point, x1, x2):
    """
    检查点的x坐标是否在x1和x2之间。

    参数:
    - point: 一个包含x和y坐标的元组或列表 (x, y)
    - x1: 范围的起始值
    - x2: 范围的结束值

    返回:
    - 如果点的x坐标在x1和x2之间，返回True，否则返回False
    """
    x = point[1]  # 假设point是 (x, y) 格式
    
    # 检查x是否在x1和x2之间
    return x1 <= x <= x2

@smart_inference_mode()
def run(
        weights=ROOT / 'yolov5s.pt',  # model path or triton URL
        source=ROOT / 'data/images',  # file/dir/URL/glob/screen/0(webcam)
        data=ROOT / 'data/coco128.yaml',  # dataset.yaml path
        imgsz=(640, 640),  # inference size (height, width)
        conf_thres=0.25,  # confidence threshold
        iou_thres=0.45,  # NMS IOU threshold
        max_det=1000,  # maximum detections per image
        device='',  # cuda device, i.e. 0 or 0,1,2,3 or cpu
        view_img=False,  # show results
        save_txt=False,  # save results to *.txt
        save_conf=False,  # save confidences in --save-txt labels
        save_crop=False,  # save cropped prediction boxes
        nosave=False,  # do not save images/videos
        classes=None,  # filter by class: --class 0, or --class 0 2 3
        agnostic_nms=False,  # class-agnostic NMS
        augment=False,  # augmented inference
        visualize=False,  # visualize features
        update=False,  # update all models
        project='/home/xxx/weeding/segment-anything',  # save results to project/name
        name='output_images',  # save results to project/name
        exist_ok=False,  # existing project/name ok, do not increment
        line_thickness=3,  # bounding box thickness (pixels)
        hide_labels=False,  # hide labels
        hide_conf=False,  # hide confidences
        half=False,  # use FP16 half-precision inference
        dnn=False,  # use OpenCV DNN for ONNX inference
        vid_stride=1,  # video frame-rate stride
):
    source = str(source)
    save_img = not nosave and not source.endswith('.txt')  # save inference images
    is_file = Path(source).suffix[1:] in (IMG_FORMATS + VID_FORMATS)
    is_url = source.lower().startswith(('rtsp://', 'rtmp://', 'http://', 'https://'))
    webcam = source.isnumeric() or source.endswith('.txt') or (is_url and not is_file)
    screenshot = source.lower().startswith('screen')
    if is_url and is_file:
        source = check_file(source)  # download


    # Directories
    save_dir = Path(project) / name  # increment run

    # Load model
    device = select_device(device)
    start_time = time.time() # 开始计时
    model = DetectMultiBackend(weights, device=device, dnn=dnn, data=data, fp16=half)
    stride, names, pt = model.stride, model.names, model.pt
    imgsz = check_img_size(imgsz, s=stride)  # check image size
    
    # Load SAM model
    sam = sam_model_registry["vit_b"](checkpoint="/home/xxx/weeding/segment-anything/checkpoint/sam_vit_b_01ec64.pth")
    
    predictor = SamPredictor(sam)
    
    end_time = time.time() # 结束计时
    run_time = end_time - start_time
    print("model_load time:", run_time, "s")    
    
    while True:
        have_unprocessed = False
        import os
        targets = os.listdir(source)
        if len(targets) > 0:
            for target in targets:
                if target.endswith('.jpg') or target.endswith('.jpeg') or target.endswith('.png'):
                    have_unprocessed = True
                    break
        if not have_unprocessed:
            time.sleep(0.5)
            continue
        # Dataloader
        bs = 1  # batch_size
        if webcam:
            view_img = check_imshow(warn=True)
            dataset = LoadStreams(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride)
            bs = len(dataset)
        elif screenshot:
            dataset = LoadScreenshots(source, img_size=imgsz, stride=stride, auto=pt)
        else:
            dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride)
        vid_path, vid_writer = [None] * bs, [None] * bs

        # Run inference
        model.warmup(imgsz=(1 if pt or model.triton else bs, 3, *imgsz))  # warmup
        seen, windows, dt = 0, [], (Profile(), Profile(), Profile())
        for path, im, im0s, vid_cap, s in dataset:
            with dt[0]:
                im = torch.from_numpy(im).to(model.device)
                im = im.half() if model.fp16 else im.float()  # uint8 to fp16/32
                im /= 255  # 0 - 255 to 0.0 - 1.0
                if len(im.shape) == 3:
                    im = im[None]  # expand for batch dim

            # Inference
            start = time.time()
            with dt[1]:
                visualize = increment_path(save_dir / Path(path).stem, mkdir=True) if visualize else False
                pred = model(im, augment=augment, visualize=visualize)
            end = time.time()
            run = end - start
            print("runtime:", run)

            # NMS
            with dt[2]:
                pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det)

            # Second-stage classifier (optional)
            # pred = utils.general.apply_classifier(pred, classifier_model, im, im0s)

            # Process predictions
            for i, det in enumerate(pred):  # per image
                seen += 1
                if webcam:  # batch_size >= 1
                    p, im0, frame = path[i], im0s[i].copy(), dataset.count
                    s += f'{i}: '
                else:
                    p, im0, frame = path, im0s.copy(), getattr(dataset, 'frame', 0)

                p = Path(p)  # to Path
                save_path = str(save_dir / p.name)  # im.jpg
                txt_path = str(Path('/home/xxx/weeding/segment-anything/original_images') / p.stem) + ('' if dataset.mode == 'image' else f'_{frame}')  # im.txt
                # Clear the content of the txt file, 这行代码以写模式 'w' 打开文件，然后立即关闭它，这样可以清空文件内容。
                open(f'{txt_path}.txt', 'w').close()
                s += '%gx%g ' % im.shape[2:]  # print string
                gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
                imc = im0.copy() if save_crop else im0  # for save_crop
                annotator = Annotator(im0, line_width=line_thickness, example=str(names))
                if len(det):
                    # Rescale boxes from img_size to im0 size
                    det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()

                    # Print results
                    for c in det[:, 5].unique():
                        n = (det[:, 5] == c).sum()  # detections per class
                        s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "  # add to string

                    # Write results
                    for *xyxy, conf, cls in reversed(det):
                        if save_txt:  # Write to file
                            xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()  # normalized xywh
                            line = (cls, *xywh, conf) if save_conf else (cls, *xywh)  # label format
                            with open(f'{txt_path}.txt', 'a') as f:
                                f.write(('%g ' * len(line)).rstrip() % line + '\n')

                        if save_img or save_crop or view_img:  # Add bbox to image
                            c = int(cls)  # integer class
                            label = None if hide_labels else (names[c] if hide_conf else f'{names[c]} {conf:.2f}')
                            annotator.box_label(xyxy, label, color=colors(c, True))
                        if save_crop:
                            save_one_box(xyxy, imc, file=save_dir / 'crops' / names[c] / f'{p.stem}.jpg', BGR=True)

                # Stream results
                im0 = annotator.result()
                if view_img:
                    if platform.system() == 'Linux' and p not in windows:
                        windows.append(p)
                        cv2.namedWindow(str(p), cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)  # allow window resize (Linux)
                        cv2.resizeWindow(str(p), im0.shape[1], im0.shape[0])
                    cv2.imshow(str(p), im0)
                    cv2.waitKey(1)  # 1 millisecond

                # Save results (image with detections)
                if save_img:
                    if dataset.mode == 'image':
                        cv2.imwrite(save_path, im0)
                    else:  # 'video' or 'stream'
                        if vid_path[i] != save_path:  # new video
                            vid_path[i] = save_path
                            if isinstance(vid_writer[i], cv2.VideoWriter):
                                vid_writer[i].release()  # release previous video writer
                            if vid_cap:  # video
                                fps = vid_cap.get(cv2.CAP_PROP_FPS)
                                w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                                h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                            else:  # stream
                                fps, w, h = 30, im0.shape[1], im0.shape[0]
                            save_path = str(Path(save_path).with_suffix('.mp4'))  # force *.mp4 suffix on results videos
                            vid_writer[i] = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                        vid_writer[i].write(im0)

            # Print time (inference-only)
            LOGGER.info(f"{s}{'' if len(det) else '(no detections), '}{dt[1].dt * 1E3:.1f}ms")
        
        #=================================  SAM =============================================================
        
        import json
        import os

        from PIL import Image
        from tqdm import tqdm
        
        import numpy as np

        # load img and prompts
        img_root = '/home/xxx/weeding/segment-anything/original_images/'

        save_root = '/home/xxx/weeding/segment-anything/output_images/'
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
                    img_name = name_box + '.jpeg'
                    img_path = img_root + img_name
                    img = np.array(Image.open(img_path))
                    start_time = time.time() # 开始计时
                    predictor.set_image(img)
                    end_time = time.time() # 结束计时
                    run_time = end_time - start_time
                    print("set_image time:", run_time, "s")
                    for line in f:
                        cls, box = int(line.split(' ')[0]), list(map(float, line.split(' ')[1:]))
                        if cls == 0:
                            box = np.array([(box[0] - box[2] / 2) * 640, (box[1] - box[3] / 2) * 480, (box[0] + box[2] / 2) * 640, (box[1] + box[3] / 2) * 480])
                            # predict
                            start_time = time.time() # 开始计时
                            masks, qualities, low_resolutions = predictor.predict(box=box, multimask_output=False)
                            end_time = time.time() # 结束计时
                            run_time = end_time - start_time
                            print("predict time:", run_time, "s")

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
                    
                    #=================================  get center =============================================================
        
                    import numpy as np

                    optimized = True
                    
                    #========================================== segment by color  ================================================
                    
                    #通过OpenCV读取图片信息 299 3 14
                    img = cv2.imread(img_path)
                    # img = cv2.imread("weed_data/agri_0_57.jpeg")


                    mask1 = color_filter(img)
                    _, mask2 = ExG_filter(img)
                    _, mask3 = MExG_filter(img)

                    mask = mask3

                    if optimized:
                        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                        mask = cv2.erode(mask, kernel, iterations=2)
                        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                        mask = cv2.dilate(mask, kernel, iterations=2)
                        
                        # 去除小的噪声区域
                        mask = remove_small_objects(mask, min_size=200)  # min_size可以根据实际情况调整
                        cv2.imwrite('/home/xxx/weeding/segment-anything/output_images/masks_new/color.jpg', mask)
                        
                        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                        mask = cv2.dilate(mask, kernel, iterations=2)

                    img = cv2.resize(img,(640,480))
                    mask = cv2.resize(mask,(640,480))

                    cv2.imwrite(save_masks + name_box + '_color_mask.jpeg', mask)
                    
                    
                    #==================================================== visual_diff ========================================================================
        
                    import numpy as np  
                    import os  
                    import glob  
                    
                    # 替换为你的图片路径和输出路径  
                    img0_path = save_masks + name_box + '_color_mask.jpeg'  
                    img1_dir = save_masks + name_box + '_' + str(cnt) + '_mask.jpeg'  
                    output_path = save_root + '/diff.jpg'  
                    
                    # 读取基准图片img0  
                    img0 = cv2.imread(img0_path, cv2.IMREAD_GRAYSCALE)  
                    
                    # 获取img1_dir目录下所有的JPEG文件，并排序  
                    img1_files = sorted([(save_masks + img) for img in os.listdir(save_masks) if img.startswith(name_box) and not img.endswith('_color_mask.jpeg')])  
                    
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
                        dilated_1 = cv2.dilate(img1, kernel, iterations=2)  
                        diff = cv2.subtract(img0, dilated_1)  
                        
                        # 从第二张图片开始遍历，与base_diff做差并保存结果  
                        for idx, img1_path in enumerate(img1_files[1:], start=2):  # 从第二张图片开始  
                            img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)  
                            img1 = cv2.resize(img1, (img0.shape[1], img0.shape[0]))  
                            
                            # 膨胀并计算差值
                            kernel = np.ones((7, 7), np.uint8)  # 定义膨胀操作的核   
                            dilated_1 = cv2.dilate(img1, kernel, iterations=2)  
                            diff = cv2.subtract(diff, dilated_1)  
                            
                        # 保存差值图片
                        cv2.imwrite(output_path, diff)  
                        
                        print("Difference images have been saved to the output directory.")
                    
                    #==================================================== get contour center ========================================================================
                    
                    files = ['diff.jpg']

                    for file_name in files:
                        # 读取二值图像
                        original_image = cv2.imread(f'/home/xxx/weeding/segment-anything/output_images/{file_name}', cv2.IMREAD_GRAYSCALE)
                        # 将图像大小调整为640x480, 
                        # original_image = cv2.resize(original_image, (640, 480))  
                        print("box_weed:", box_weed)

                        binary_image = original_image.copy()

                        # 对图像进行处理（二值化、阈值化等）
                        # 这里假设您已经有了一个二值图像，如果没有，您可以使用适当的方法将图像转换为二值图像
                        ret, binary_image = cv2.threshold(binary_image, 127, 255, cv2.THRESH_BINARY)
                        # binary_image = remove_small_objects(binary_image, min_size=100)

                        # 使用自定义函数检测连通域并计算质心
                        labels, num_labels, centroids = connected_components_custom(binary_image)
                        
                        # 将centroids转换为NumPy数组
                        centroids = np.array(centroids)
                        
                        # 按照y坐标从小到大排序  
                        sorted_indices = np.argsort(centroids[:, 1])
                        centroids = centroids[sorted_indices]

                        # 打印连通域中心
                        file_path = '/home/xxx/weeding/segment-anything/output_images/pixel_coordinates.txt'
                        with open(file_path, 'w') as in_file:
                            for center in centroids:
                                # 遍历box_weed中的每个检测框  
                                # for box in box_weed:  
                                    if is_point_in_pot(center, x1 = 160, x2 = 480):  
                                        center_x, center_y = int(center[1]), int(center[0])
                                        cv2.circle(original_image, (center_x, center_y), 7, 128, -1)
                                        
                                        in_file.write(str(center_x)+' ') 
                                        in_file.write(str(center_y))
                                        in_file.write('\n')

                        cv2.imwrite(f"/home/xxx/weeding/segment-anything/output_images/contour_{file_name}", original_image)
                    
                    # Print results
                    t = tuple(x.t / seen * 1E3 for x in dt)  # speeds per image
                    LOGGER.info(f'Speed: %.1fms pre-process, %.1fms inference, %.1fms NMS per image at shape {(1, 3, *imgsz)}' % t)
                    if save_txt or save_img:
                        s = f"\n{len(glob.glob('/home/xxx/weeding/segment-anything/original_images/*.txt'))} labels saved to {save_dir / 'labels'}" if save_txt else ''
                        LOGGER.info(f"Results saved to {colorstr('bold', save_dir)}{s}")
                    if update:
                        strip_optimizer(weights[0])  # update model (to fix SourceChangeWarning)
                    print(name_box + ' finished')
                os.remove(img_root + file)
                os.remove(img_root + img_name)
        with open(save_qualities, 'w') as q:
            print(json.dumps(mask_qualities), file=q)



def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default=ROOT / 'runs/train/exp6/weights/C_best.pt', help='model path or triton URL')
    parser.add_argument('--source', type=str, default=ROOT / '/home/xxx/weeding/segment-anything/original_images', help='file/dir/URL/glob/screen/0(webcam)')
    parser.add_argument('--data', type=str, default=ROOT / 'data/weeding.yaml', help='(optional) dataset.yaml path') # 需要修改数据集路径，类别名
    parser.add_argument('--imgsz', '--img', '--img-size', nargs='+', type=int, default=[640], help='inference size h,w')
    parser.add_argument('--conf-thres', type=float, default=0.5, help='confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.5, help='NMS IoU threshold')
    parser.add_argument('--max-det', type=int, default=1000, help='maximum detections per image')
    parser.add_argument('--device', default='0', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--view-img', action='store_true', help='show results')
    parser.add_argument('--save-txt', action='store_true', default=True, help='save results to *.txt')
    parser.add_argument('--save-conf', action='store_true', help='save confidences in --save-txt labels')
    parser.add_argument('--save-crop', action='store_true', help='save cropped prediction boxes')
    parser.add_argument('--nosave', action='store_true', help='do not save images/videos')
    parser.add_argument('--classes', nargs='+', type=int, help='filter by class: --classes 0, or --classes 0 2 3')
    parser.add_argument('--agnostic-nms', action='store_true', help='class-agnostic NMS')
    parser.add_argument('--augment', action='store_true', help='augmented inference')
    parser.add_argument('--visualize', action='store_true', help='visualize features')
    parser.add_argument('--update', action='store_true', help='update all models')
    parser.add_argument('--project', default='/home/xxx/weeding/segment-anything', help='save results to project/name')
    parser.add_argument('--name', default='output_images', help='save results to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')
    parser.add_argument('--line-thickness', default=3, type=int, help='bounding box thickness (pixels)')
    parser.add_argument('--hide-labels', default=False, action='store_true', help='hide labels')
    parser.add_argument('--hide-conf', default=False, action='store_true', help='hide confidences')
    parser.add_argument('--half', action='store_true', help='use FP16 half-precision inference')
    parser.add_argument('--dnn', action='store_true', help='use OpenCV DNN for ONNX inference')
    parser.add_argument('--vid-stride', type=int, default=1, help='video frame-rate stride')
    opt = parser.parse_args()
    opt.imgsz *= 2 if len(opt.imgsz) == 1 else 1  # expand
    print_args(vars(opt))
    return opt


def main(opt):
    check_requirements(exclude=('tensorboard', 'thop'))
    run(**vars(opt))


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)

