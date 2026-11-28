import numpy as np
import cv2

CHECKERBOARD = (9, 6)   # inner corners (columns, rows)

objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)

objpoints, imgpoints = [], []

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, CHECKERBOARD, cv2.CALIB_CB_EXHAUSTIVE)

    display = frame.copy()
    if found:
        cv2.drawChessboardCorners(display, CHECKERBOARD, corners, found)

    cv2.putText(display, f"Captured: {len(objpoints)}  [c] capture  [q] finish",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Calibration", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('c') and found:
        objpoints.append(objp)
        imgpoints.append(corners)
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

if len(objpoints) < 5:
    raise SystemExit(f"Only {len(objpoints)} captures - need at least 5 (ideally 15+). Board not detected?")

ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

np.savez("calibration.npz", mtx=mtx, dist=dist)

print("Reprojection error:", ret)
print("Camera matrix:\n", mtx)
print("Distortion coefficients:\n", dist)

data = np.load("calibration.npz")
mtx, dist = data["mtx"], data["dist"]

cap = cv2.VideoCapture(0)

ret, frame = cap.read()
h, w = frame.shape[:2]
new_mtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    undistorted = cv2.undistort(frame, mtx, dist, None, new_mtx)

    cv2.imshow("Original | Undistorted", np.hstack((frame, undistorted)))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()