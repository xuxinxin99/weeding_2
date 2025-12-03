import cv2
import numpy as np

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

if __name__ == "__main__":
    
    optimized = True
    
    #通过OpenCV读取图片信息 299 3 14
    img_path = "weeding_datasets/our_datasets/C/images/train/2.jpg"
    img = cv2.imread(img_path)
    # img = cv2.imread("weed_data/agri_0_57.jpeg")

    mask1 = color_filter(img)
    _, mask2 = ExG_filter(img)
    _, mask3 = MExG_filter(img)

    mask = mask2

    if optimized:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        mask = cv2.erode(mask, kernel, iterations=2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        mask = cv2.dilate(mask, kernel, iterations=2)
    
        # 去除小的噪声区域
        mask = remove_small_objects(mask, min_size=50)  # min_size可以根据实际情况调整

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        mask = cv2.dilate(mask, kernel, iterations=2)

    img = cv2.resize(img,(640,480))
    mask = cv2.resize(mask,(640,480))

    cv2.imwrite('color_mask.jpeg', mask)
