"""
main.py - Main Driver for CS 415 Final Project
"""

from time import monotonic

import cv2
from filters import GaussianFilter
from hand_tracker import HandTracker
from gesture_engine import GestureEngine, GestureState, HoldToClear
from canvas import VirtualCanvas
from palette import GestureColorPalette



def trackbar(val):
    pass

def turnOnCamera(cam_idx, width, height):
    """Opens a camera by index and configures resolution."""
    cap = cv2.VideoCapture(cam_idx)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        ret, _ = cap.read()
        if ret:
            return cap
        cap.release()
    return None


def other_camera(maxTested=4):
    """Detects  cameras to swap to"""
    available = []
    for idx in range(maxTested):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(idx)
            cap.release()
    return available if available else [0]


def main():
    WIDTH, HEIGHT = 1280, 720

    availableCams = other_camera(maxTested=4)
    print(f"Detected Camera: {availableCams}")

    cam_list_pos = 0
    currentCamIdx = availableCams[cam_list_pos]
    cap = turnOnCamera(currentCamIdx, WIDTH, HEIGHT)

    tracker = HandTracker()
    gesture_engine = GestureEngine(pinchRatio=0.35, fistRatio=0.65)
    clear_hold = HoldToClear(hold_seconds=1.0)
    canvas = VirtualCanvas(WIDTH, HEIGHT)
    palette = GestureColorPalette(canvas.colors, canvas.color_names)
    gaussian_filter = GaussianFilter(kernelSize=5, sigma=1.5)

    cv2.namedWindow("CS 415 Project")
    cv2.createTrackbar("Kernel Size", "CS 415 Project", 5, 25, trackbar)
    cv2.createTrackbar("Sigma (x10)", "CS 415 Project", 15, 100, trackbar)

    brushSize = 8
    eraserSize = 30
    eraserMode = False
    history_paused = False
    prev_gesture = GestureState.NONE
    resize_hold_frames = 0
    resize_hold_require = 10
    save_notice = ""
    save_notice_until = 0.0
    save_failed = False
    while True:
        success, frame = cap.read()

        # Resize frame if the switched camera has a different native resolution
        if frame.shape[1] != WIDTH or frame.shape[0] != HEIGHT:
            frame = cv2.resize(frame, (WIDTH, HEIGHT))

        frame = cv2.flip(frame, 1)
        # Preserve the camera image before drawing skeletons, cursors, or HUD
        camera_frame = frame.copy()
        h, w, _ = frame.shape

        # Update Gaussian Filter parameters from UI sliders
        k_size = max(cv2.getTrackbarPos("Kernel Size", "CS 415 Project"), 1)
        sigma = max(cv2.getTrackbarPos("Sigma (x10)", "CS 415 Project") / 10.0, 0.1)
        gaussian_filter.liveUpdates(k_size, sigma)

        gesture = GestureState.NONE
        filteredPt = None

        results = tracker.processFrame(frame)
        if results.multi_hand_landmarks:
            hand_lms = results.multi_hand_landmarks[0]
            tracker.handSkeleton(frame, hand_lms)
            lms = tracker.getLandmarkPositions(hand_lms, w, h)

            palm_scale = tracker.palmScaling(lms)
            gesture = gesture_engine.classify(lms, palm_scale)

            if prev_gesture == GestureState.DRAW and gesture == GestureState.RESIZE:
                gesture = GestureState.HOVER

            if gesture == GestureState.RESIZE:
                resize_hold_frames += 1

            else:
                resize_hold_frames = 0

            # Smooth fingertip coordinate with Gaussian filter
            filteredPt = gaussian_filter.filter(lms[8])
        else:
            canvas.endStroke()
            gaussian_filter.reset()

        selected_color = palette.update(filteredPt, gesture == GestureState.HOVER)
        if selected_color is not None:
            canvas.selectColor(selected_color)
            eraserMode = False
        palette_active = palette.contains(filteredPt)

        # Require a gesture release after history changes so a held pinch/fist
        # cannot immediately redraw or clear the restored canvas.
        if gesture not in (GestureState.DRAW, GestureState.CLEAR):
            history_paused = False

        clear_active = (gesture == GestureState.CLEAR and filteredPt is not None
                        and not history_paused and not palette_active)
        clear_requested = clear_hold.update(clear_active)

        # Execute Canvas State Machine
        if history_paused or palette_active:
            canvas.endStroke()
        elif gesture == GestureState.DRAW and filteredPt is not None:
            if eraserMode:
                canvas.eraseStroke(filteredPt, eraserSize)
            else:
                cv2.circle(frame, tuple(filteredPt), brushSize, canvas.currentColor, -1)
                canvas.drawStroke(filteredPt, brushSize)

        elif gesture == GestureState.RESIZE and lms is not None:
            canvas.endStroke()
            if resize_hold_frames >= resize_hold_require:
                if eraserMode:
                    eraserSize = tracker.brushThickness(lms)
                else:
                    brushSize = tracker.brushThickness(lms)

            #visualization
            middle_pt = tuple(lms[8])
            index_pt = tuple(lms[12])
            mid_pt = ((index_pt[0] + middle_pt[0]) // 2, (index_pt[1] + middle_pt[1]) // 2)
            cv2.line(frame, index_pt, mid_pt, (255,0,255), 2)
            if eraserMode:
                cv2.circle(frame, mid_pt, max(1, eraserSize // 2), (255,255,255), 2)
            else:
                cv2.circle(frame, mid_pt, brushSize, canvas.currentColor, -1)
                cv2.circle(frame, mid_pt, brushSize, (255,255,255), 2)


        elif gesture == GestureState.HOVER and filteredPt is not None:
            canvas.endStroke()
            if not eraserMode:
                cv2.circle(frame, tuple(filteredPt), 10, (0, 255, 255), 2)
                cv2.circle(frame, tuple(filteredPt), 4, (0, 255, 0), -1)
        elif gesture == GestureState.CLEAR:
            canvas.endStroke()
            if clear_requested:
                canvas.clear()
        else:
            canvas.endStroke()

        prev_gesture = gesture
        # Virtual Canvas over Webcam Frame
        output = canvas.blend(frame)

        if eraserMode and not palette_active and filteredPt is not None and gesture in (GestureState.DRAW, GestureState.HOVER):
            radius = max(1, eraserSize // 2)
            cv2.circle(output, tuple(filteredPt), radius, (0, 0, 0), 4)
            cv2.circle(output, tuple(filteredPt), radius, (255, 255, 255), 2)

        # HUD Overlay
        tool = "ERASER" if eraserMode else "BRUSH"
        activeSize = eraserSize if eraserMode else brushSize
        state = "ERASING" if eraserMode and gesture == GestureState.DRAW else gesture
        if history_paused:
            state = "RELEASE TO RESUME"
        elif palette_active:
            state = "COLOR PALETTE"
        elif clear_active:
            state = "CLEARED - RELEASE FIST" if clear_hold.confirmed else "HOLD FIST TO CLEAR"
        cv2.putText(output, f"Camera ID: {currentCamIdx}", (25, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        cv2.putText(output, f"State: {state} | Tool: {tool} | Color: {canvas.currentColorName} | Size: {activeSize}px",
                    (25, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if monotonic() < save_notice_until:
            notice_color = (0, 0, 255) if save_failed else (0, 255, 0)
            cv2.putText(output, save_notice, (25, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, notice_color, 2)
        cv2.putText(output, "Pinch: Draw/Erase | Peace: Resize active tool | Hold Fist 1s: Clear",
                    (25, h - 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)
        cv2.putText(output, "'E': Eraser | 'Z': Undo | 'Y': Redo | 'V': Camera | 'C': Color | 'Q': Quit",
                    (25, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)
        cv2.putText(output, "'S': Save Drawing | 'B': Save with Webcam Background",
                    (25, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)

        palette.draw(output, canvas.color_index, filteredPt)
        if clear_active:
            left, top, bar_width = w - 420, 125, 370
            color = (0, 255, 0) if clear_hold.confirmed else (0, 180, 255)
            cv2.rectangle(output, (left, top), (w - 25, top + 88), (30, 30, 30), -1)
            message = ("Canvas cleared - release fist" if clear_hold.confirmed
                       else f"Hold fist to clear: {clear_hold.progress:.0%}")
            cv2.putText(output, message, (left + 12, top + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
            hint = "Z: Undo clear" if clear_hold.confirmed else "Release to cancel"
            cv2.putText(output, hint, (left + 12, top + 49),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.rectangle(output, (left + 12, top + 63), (left + 12 + bar_width, top + 76),
                          (70, 70, 70), -1)
            if clear_hold.progress > 0:
                cv2.rectangle(output, (left + 12, top + 63),
                              (left + 12 + int(bar_width * clear_hold.progress), top + 76), color, -1)
        cv2.imshow("CS 415 Project", output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key in (ord('s'), ord('b')):
            try:
                background = camera_frame if key == ord('b') else None
                path = canvas.saveDrawing(frame_bgr=background)
                save_notice = f"Saved: {path.name}"
                save_failed = False
                print(f"Saved drawing to {path}")
            except (OSError, cv2.error, ValueError) as error:
                save_notice = "Save failed. See terminal for details."
                save_failed = True
                print(f"Could not save drawing: {error}")
            save_notice_until = monotonic() + 4.0
        elif key == ord('z'):
            clear_hold.reset()
            canvas.undo()
            history_paused = gesture in (GestureState.DRAW, GestureState.CLEAR)
        elif key == ord('y'):
            clear_hold.reset()
            canvas.redo()
            history_paused = gesture in (GestureState.DRAW, GestureState.CLEAR)
        elif key == ord('e'):
            eraserMode = not eraserMode
            canvas.endStroke()
        elif key == ord('c'):
            canvas.endStroke()
            canvas.cycleColors()
        elif key == ord('v'):
            # Cycle to next  camera
            camListPos = (camListPos + 1) % len(availableCams)
            nextCamIdx = availableCams[camListPos]
            print(f"Switching to Camera {nextCamIdx}...")
            cap.release()
            new_cap = turnOnCamera(nextCamIdx, WIDTH, HEIGHT)
            cap = new_cap
            currentCamIdx = nextCamIdx
            canvas.endStroke()
            gaussian_filter.reset()
            clear_hold.reset()


if __name__ == "__main__":
    main()
