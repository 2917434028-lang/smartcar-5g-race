import cv2
import numpy as np
import glob

# ⚠️ 这里的 (6, 8) 代表 6 列 8 行的【内角点】。
# 如果你的棋盘真的是 7列9行 的“内角点”，请改成 (7, 9)！
CHECKERBOARD = (6, 8) 

# 设置亚像素级角点寻找的终止条件
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

objpoints = [] # 世界坐标系中的 3D 点
imgpoints = [] # 图像坐标系中的 2D 点

# 定义真实的 3D 坐标 (0,0,0), (1,0,0), ..., (5,7,0)
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)

# 读取当前目录下的所有照片
images = glob.glob('snap*.jpg')
print(f"找到 {len(images)} 张照片，开始寻找角点...")

success_count = 0
for fname in images:
    img = cv2.imread(fname)
    if img is None: continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 寻找棋盘格角点
    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)
    
    if ret:
        objpoints.append(objp)
        # 提升角点精度到亚像素级别
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)
        success_count += 1
        print(f"✅ {fname}: 找到角点")
    else:
        print(f"❌ {fname}: 未找到角点（可能照片太糊或者没拍全）")

if success_count < 5:
    print("\n⚠️ 成功找到角点的照片太少（少于5张），标定结果可能极其不准！建议重拍。")
    exit()

print(f"\n共成功提取 {success_count} 张有效照片，正在计算标定参数...")
# 开始标定计算
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

print("\n==================================================")
print("🎉 标定成功！请将下面这两段数据复制到你的代码中：")
print("==================================================")
print(f"相机内参矩阵 (mtx): \n{mtx}")
print(f"\n畸变系数 (dist): \n{dist}")

# 保存参数到文件，方便后续读取
np.savez("camera_calib.npz", mtx=mtx, dist=dist)
print("\n✅ 参数已自动保存到当前目录的 camera_calib.npz 文件中。")
