import cv2
import numpy as np
import glob
import os

# 🔥 修改这里：你的棋盘格内部交点数是 8 列 5 行
CHECKERBOARD = (8, 5) 
SQUARE_SIZE = 25.0 # 随便填，不影响内参

def main():
    img_dir = "/home/pi/5G"
    images = []
    for i in range(1, 10):
        images.append(os.path.join(img_dir, f"snap{i}.jpg"))
    images.append(os.path.join(img_dir, "snap.jpg"))
    
    images = [f for f in images if os.path.exists(f)]
    print(f"📸 找到 {len(images)} 张照片进行标定。")

    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE

    objpoints = []
    imgpoints = []
    
    target_size = (640, 480)

    for fname in images:
        img = cv2.imread(fname)
        if img is None: continue
        
        img = cv2.resize(img, target_size)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 使用更鲁棒的 SB 算法寻找角点
        ret, corners = cv2.findChessboardCornersSB(gray, CHECKERBOARD, None)
        if not ret:
            ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

        if ret:
            objpoints.append(objp)
            # SB算法返回的已经是亚像素精度，不需要再次cornerSubPix
            imgpoints.append(corners)
            
            cv2.drawChessboardCorners(img, CHECKERBOARD, corners, ret)
            debug_path = fname.replace(".jpg", "_corners.jpg")
            cv2.imwrite(debug_path, img)
            print(f"✅ 成功提取角点: {os.path.basename(fname)}")
        else:
            print(f"❌ 未识别到角点: {os.path.basename(fname)}")

    if len(objpoints) == 0:
        print("❌ 所有照片都没找到角点！请检查 CHECKERBOARD 尺寸写对没有。")
        return

    print(f"\n⚙️ 正在计算相机内参...")
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, target_size, None, None)

    if ret:
        print("\n🎉 标定成功！")
        print("内参矩阵 (K):\n", mtx)
        print("畸变系数 (D):\n", dist)

        out_path = "/home/pi/5G/camera_calib.npz"
        np.savez(out_path, mtx=mtx, dist=dist)
        print(f"\n✅ 标定文件已保存至: {out_path}")
        
        test_img = cv2.imread(images[0])
        test_img = cv2.resize(test_img, target_size)
        h, w = test_img.shape[:2]
        
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w,h), 1, (w,h))
        dst = cv2.undistort(test_img, mtx, dist, None, newcameramtx)
        
        cv2.imwrite("/home/pi/5G/snap1_undistorted.jpg", dst)
        print(f"✅ 去畸变测试图已保存: /home/pi/5G/snap1_undistorted.jpg")

if __name__ == "__main__":
    main()
