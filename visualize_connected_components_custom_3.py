import cv2
import numpy as np
import time

def dfs(x, y, label, labels, binary_image):
    h, w = binary_image.shape
    directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    stack = [(x, y)]
    labels[x, y] = label
    
    while stack:
        cx, cy = stack.pop()
        
        for dx, dy in directions:
            nx, ny = cx + dx, cy + dy
            
            if 0 <= nx < h and 0 <= ny < w:
                if binary_image[nx, ny] == 255 and labels[nx, ny] == 0:
                    labels[nx, ny] = label
                    stack.append((nx, ny))

def connected_components_custom(binary_image):
    labels = np.zeros(binary_image.shape, dtype=np.int32)
    label = 1
    h, w = binary_image.shape
    for i in range(h):
        for j in range(w):
            if binary_image[i, j] == 255 and labels[i, j] == 0:
                dfs(i, j, label, labels, binary_image)
                label += 1
    
    return labels, label - 1

def find_centroids_and_boundaries(labels, num_labels):
    centroids = []
    boundaries = []
    
    for label in range(1, num_labels + 1):
        points = np.column_stack(np.where(labels == label))
        centroid = np.mean(points, axis=0)
        centroids.append(centroid)
        boundaries.append(points)
    
    return np.array(centroids), boundaries

def extract_edge_points(points, binary_image):
    """ 从给定的连通域点中提取边缘点 """
    h, w = binary_image.shape
    edge_points = []

    # 边缘检测的邻居坐标偏移量
    directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    
    for point in points:
        x, y = point
        is_edge = False
        # 检查邻居是否有背景像素
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < h and 0 <= ny < w:
                if binary_image[nx, ny] == 0:
                    is_edge = True
                    break
        
        if is_edge:
            edge_points.append(point)
    
    return np.array(edge_points)

def merge_nearby_components(binary_image, boundaries, labels, centroids, threshold=5, area_threshold=2000, centroid_threshold=100):
    # 计算每个连通域的面积
    area = np.array([len(boundary) for boundary in boundaries])
    
    # 提取每个连通域的边缘点
    edge_list = [extract_edge_points(boundary, binary_image) for boundary in boundaries]
    
    # 遍历每对连通域
    for i in range(len(boundaries)):
        print("Processing component:", i)
        # 只处理面积小于area_threshold的连通域
        if area[i] >= area_threshold:
            continue
        
        for j in range(i + 1, len(boundaries)):
            # 只处理面积小于area_threshold的连通域
            if area[j] >= area_threshold:
                continue

            # 计算质心之间的距离
            centroid_distance = np.linalg.norm(centroids[i] - centroids[j])
            if centroid_distance < centroid_threshold:
                # 计算边缘点之间的最小距离，并找到一个满足条件的点
                boundary_i = edge_list[i]
                boundary_j = edge_list[j]
                found = False
                
                for p1 in boundary_i:
                    for p2 in boundary_j:
                        if np.linalg.norm(p1 - p2) < threshold:
                            # 在两个连通域之间绘制线段
                            cv2.line(binary_image, tuple(p1[::-1]), tuple(p2[::-1]), 255, 1)
                            
                            # 合并连通域标签
                            labels[labels == j + 1] = i + 1
                            found = True
                            break
                    if found:
                        break

    return binary_image

def visualize_connected_components_custom(labels):
    h, w = labels.shape
    output_image = np.zeros((h, w, 3), dtype=np.uint8)
    num_labels = np.max(labels)
    colors = np.random.randint(0, 255, size=(num_labels + 1, 3), dtype=np.uint8)
    
    for i in range(1, num_labels + 1):
        output_image[labels == i] = colors[i]
    
    return output_image

if __name__ == "__main__":
    # 读取并转换为二值图像
    start_time = time.time()
    binary_image = cv2.imread("/home/xxx/weeding/segment-anything/output_images/diff.jpg", cv2.IMREAD_GRAYSCALE)
    _, binary_image = cv2.threshold(binary_image, 127, 255, cv2.THRESH_BINARY)
    end_time = time.time()
    print(f"Image reading and thresholding execution time: {end_time - start_time:.4f} seconds")

    # 使用自定义函数检测连通域
    start_time = time.time()
    labels, num_labels = connected_components_custom(binary_image)
    end_time = time.time()
    print(f"connected_components_custom execution time: {end_time - start_time:.4f} seconds")
    print(f"Number of connected components: {num_labels}")

    # 计算质心和边界点
    start_time = time.time()
    centroids, boundaries = find_centroids_and_boundaries(labels, num_labels)
    end_time = time.time()
    print(f"find_centroids_and_boundaries execution time: {end_time - start_time:.4f} seconds")

    # 合并相邻连通域
    start_time = time.time()
    binary_image = merge_nearby_components(binary_image, boundaries, labels, centroids, threshold=10)
    end_time = time.time()
    print(f"merge_nearby_components execution time: {end_time - start_time:.4f} seconds")

    # 再次检测连通域
    start_time = time.time()
    labels, num_labels = connected_components_custom(binary_image)
    end_time = time.time()
    print(f"connected_components_custom execution time after merging: {end_time - start_time:.4f} seconds")
    print(f"Number of connected components after merging: {num_labels}")

    # 可视化连通域
    start_time = time.time()
    visualized_image = visualize_connected_components_custom(labels)
    end_time = time.time()
    print(f"visualize_connected_components_custom execution time: {end_time - start_time:.4f} seconds")

    # 保存和显示结果
    cv2.imwrite("connected_components_custom_merged.png", visualized_image)
