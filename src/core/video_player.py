"""
Módulo para el reproductor de video
"""
import cv2

class VideoPlayer:
    """Reproductor de video con controles"""

    def __init__(self, video_path):
        self.cap = cv2.VideoCapture(video_path)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.current_frame = 0
        self.is_playing = False
        self.is_paused = False

    def get_frame(self, frame_number=None):
        """Obtiene un frame específico"""
        if frame_number is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            self.current_frame = frame_number

        ret, frame = self.cap.read()
        if ret:
            self.current_frame += 1
        return ret, frame

    def seek(self, frame_number):
        """Salta a un frame específico"""
        self.current_frame = max(0, min(frame_number, self.total_frames - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)

    def release(self):
        """Libera el video"""
        if self.cap:
            self.cap.release()
