import cv2
import numpy as np

def dfs(x, y, label, labels, binary_image):
    # 图像的高度和宽度
    h, w = binary_image.shape
    
    # 定义8个方向的偏移量
    directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    
    # 初始化堆栈，用于DFS
    stack = [(x, y)]
    labels[x, y] = label
    
    while stack:
        cx, cy = stack.pop()
        
        # 遍历8个方向
        for dx, dy in directions:
            nx, ny = cx + dx, cy + dy
            
            # 检查邻居是否在图像边界内
            if 0 <= nx < h and 0 <= ny < w:
                # 检查邻居是否是白色像素且未被标记
                if binary_image[nx, ny] == 255 and labels[nx, ny] == 0:
                    labels[nx, ny] = label
                    stack.append((nx, ny))

def connected_components_custom(binary_image):
    # 初始化标签矩阵，标签初始为0
    labels = np.zeros(binary_image.shape, dtype=np.int32)
    
    # 初始化标签值
    label = 1
    
    # 遍历每个像素
    h, w = binary_image.shape
    for i in range(h):
        for j in range(w):
            # 如果当前像素是白色并且未被标记，则执行DFS
            if binary_image[i, j] == 255 and labels[i, j] == 0:
                dfs(i, j, label, labels, binary_image)
                label += 1
    
    return labels, label - 1

def visualize_connected_components_custom(labels):
    # 创建一个空白的彩色图像用于显示连通域
    h, w = labels.shape
    output_image = np.zeros((h, w, 3), dtype=np.uint8)
    
    # 为每个连通域分配一个随机颜色
    num_labels = np.max(labels)
    colors = np.random.randint(0, 255, size=(num_labels + 1, 3), dtype=np.uint8)
    
    for i in range(1, num_labels + 1):
        output_image[labels == i] = colors[i]
    
    return output_image

if __name__ == "__main__":
    # 读取并转换为二值图像
    binary_image = cv2.imread("/home/xxx/weeding/segment-anything/output_images/diff.jpg", cv2.IMREAD_GRAYSCALE)
    _, binary_image = cv2.threshold(binary_image, 127, 255, cv2.THRESH_BINARY)
    
    # 使用自定义函数检测连通域
    labels, num_labels = connected_components_custom(binary_image)
    
    print(f"Number of connected components: {num_labels}")
    
    # 可视化连通域
    visualized_image = visualize_connected_components_custom(labels)
    
    # 保存和显示结果
    cv2.imwrite("connected_components_custom.png", visualized_image)

