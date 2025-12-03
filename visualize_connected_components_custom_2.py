import cv2
import numpy as np

def dfs(x, y, label, labels, binary_image, centroids):
    # 图像的高度和宽度
    h, w = binary_image.shape
    
    # 定义8个方向的偏移量
    directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    
    # 初始化堆栈，用于DFS
    stack = [(x, y)]
    labels[x, y] = label
    
    # 质心计算用的总坐标和像素数
    sum_x, sum_y, pixel_count = 0, 0, 0
    
    while stack:
        cx, cy = stack.pop()
        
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
    
    # 计算质心坐标
    centroid_x = sum_x / pixel_count
    centroid_y = sum_y / pixel_count
    centroids.append((centroid_x, centroid_y))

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

def visualize_connected_components_custom(labels, centroids):
    # 创建一个空白的彩色图像用于显示连通域
    h, w = labels.shape
    output_image = np.zeros((h, w, 3), dtype=np.uint8)
    
    # 为每个连通域分配一个随机颜色
    num_labels = np.max(labels)
    colors = np.random.randint(0, 255, size=(num_labels + 1, 3), dtype=np.uint8)
    
    for i in range(1, num_labels + 1):
        output_image[labels == i] = colors[i]
    
    # 绘制质心
    for centroid in centroids:
        if is_point_in_pot(centroid, x1 = 160, x2 = 480):  
            cv2.circle(output_image, (int(centroid[1]), int(centroid[0])), 5, (0, 0, 255), -1)
    
    return output_image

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


if __name__ == "__main__":
    # 读取并转换为二值图像
    binary_image = cv2.imread("/home/xxx/weeding/segment-anything/output_images/diff.jpg", cv2.IMREAD_GRAYSCALE)
    _, binary_image = cv2.threshold(binary_image, 127, 255, cv2.THRESH_BINARY)
    
    # 去除小的连通域
    binary_image = remove_small_objects(binary_image, min_size=50)
    
    # 使用自定义函数检测连通域并计算质心
    labels, num_labels, centroids = connected_components_custom(binary_image)
    
    print(f"Number of connected components: {num_labels}")
    print(f"Centroids: {centroids}")
    
    # 可视化连通域和质心
    visualized_image = visualize_connected_components_custom(labels, centroids)
    
    # 保存和显示结果
    cv2.imwrite("connected_components_custom.png", visualized_image)
