"""Photo reading and SIFT features, and an early start for both.

stitch_gpu.py calls start() as soon as numpy and OpenCV are loaded: the photos are read and their features extracted
on all cores while the main thread is still importing the remaining modules and parsing its arguments (about 0.04 s
on the Jetson during which five cores had nothing to do).  stitch.load_images and stitch.feature_stage take the
results from here.  The work is the same and so are the values; whenever something does not fit (other folder, other
settings, an error in a worker) they do the work themselves as before.  PANO_EARLY=0 switches the early start off."""
import os
import threading

import numpy as np
import cv2

from geom import W_IMG, H_IMG

SIFT_BIAS = 0.25   # OpenCV SIFT reports keypoints 0.25 px too far right/down (2x up-sampled base image)
# the feature settings of a normal run (stitch.CFG takes them from here: the early start has to know them before
# stitch is imported)
SIFT = dict(contrast=0.012, nmax=2000, scale=0.9)
PHOTO_TYPES = (".jpg", ".jpeg", ".png")


def extract_sift(gray_u8, contrast=0.012, nmax=6000, scale=1.0):
    sift = cv2.SIFT_create(nfeatures=nmax, contrastThreshold=contrast, edgeThreshold=12, sigma=1.6)
    if scale != 1.0:                        # features from a reduced photo
        gray_u8 = cv2.resize(gray_u8, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    kps, des = sift.detectAndCompute(gray_u8, None)
    if des is None or len(kps) == 0:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    order = np.argsort([-k.response for k in kps])          # strongest first (used for the first matching pass)
    des = des[order]
    xy = cv2.KeyPoint_convert(kps).astype(np.float64)[order] - SIFT_BIAS      # the same numbers as [k.pt for k in kps]
    if scale != 1.0:
        xy = (xy + 0.5) / scale - 0.5
    des = des.astype(np.float32)
    des /= des.sum(1, keepdims=True) + 1e-7
    des = np.sqrt(des)                      # RootSIFT (unit L2 norm)
    return xy, des


def photo_names(images_dir):
    return sorted(n for n in os.listdir(images_dir) if n.lower().endswith(PHOTO_TYPES))


def read_photo(path):
    """(photo, None), (photo resized to the expected size, its original shape) or (None, None) if it cannot be read."""
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return None, None
    if im.shape[:2] != (H_IMG, W_IMG):                  # not expected (the task gives 864x648); better than giving up
        return cv2.resize(im, (W_IMG, H_IMG), interpolation=cv2.INTER_AREA), im.shape
    return im, None


class _Run:
    def __init__(self, images_dir, names, args, threads):
        self.dir = os.path.abspath(images_dir); self.names = names; self.args = dict(args)
        n = len(names)
        self.photos = [None] * n; self.feats = [None] * n; self.err = None
        self.read_done = [threading.Event() for _ in range(n)]
        sizes = [os.path.getsize(os.path.join(self.dir, x)) for x in names]
        # every photo is read first, then the features, most detailed photo first (the JPEG size predicts the SIFT
        # time), so that no core ends up alone with a slow one
        self.jobs = [("read", i) for i in range(n)] + [("sift", i) for i in sorted(range(n), key=lambda i: -sizes[i])]
        self.next = 0; self.lock = threading.Lock()
        self.cv_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)                            # one photo per core; OpenCV's own threads would only compete
        self.workers = [threading.Thread(target=self._work, daemon=True) for _ in range(max(1, min(threads, 2 * n)))]
        try:
            for t in self.workers:
                t.start()
        except BaseException:                           # not used then (see start): leave OpenCV as it was
            self.err = RuntimeError("worker threads could not be started")
            cv2.setNumThreads(self.cv_threads)
            raise

    def _work(self):
        while True:
            with self.lock:
                k = self.next; self.next += 1
            if k >= len(self.jobs):
                return
            kind, i = self.jobs[k]
            try:
                if kind == "read":
                    try:
                        self.photos[i] = read_photo(os.path.join(self.dir, self.names[i]))
                    finally:
                        self.read_done[i].set()
                elif self.err is None:                  # after a failure the results are not used: do not compete
                    self.read_done[i].wait()
                    ph = self.photos[i]
                    if ph is not None and ph[0] is not None:
                        self.feats[i] = extract_sift(cv2.cvtColor(ph[0], cv2.COLOR_BGR2GRAY), **self.args)
            except BaseException as e:                  # the caller then does everything itself
                self.err = e

    def wait(self):
        """Features of every photo that could be read, {index: (xy, descriptors)}; None if a worker failed."""
        for t in self.workers:
            t.join()
        if self.err is not None:
            return None
        out = {}
        for i, ph in enumerate(self.photos):
            if ph is None:
                return None
            if ph[0] is not None:
                if self.feats[i] is None:
                    return None
                out[i] = self.feats[i]
        return out


RUN = None


def start(images_dir, threads=6):
    """Begin reading the photos of images_dir and extracting their features in the background.  Never raises."""
    global RUN
    if RUN is not None or os.environ.get("PANO_EARLY", "1") == "0":
        return
    try:
        names = photo_names(images_dir)
        if names:
            RUN = _Run(images_dir, names, SIFT, threads)
    except Exception:
        RUN = None


def photos(images_dir, names):
    """What read_photo gives for every name, from the early start; None if it did not cover exactly these files."""
    r = RUN
    try:
        if r is None or r.dir != os.path.abspath(images_dir) or r.names != list(names):
            return None
        for ev in r.read_done:
            ev.wait()
        if r.err is not None or any(p is None for p in r.photos):
            return None
        return list(r.photos)
    except Exception:
        return None


def features(imgs, contrast, nmax, scale):
    """The early run, if it is extracting the features of exactly these photo arrays with exactly these settings:
    (run, index of every photo in it).  Otherwise None."""
    r = RUN
    if r is None or r.args != dict(contrast=contrast, nmax=nmax, scale=scale):
        return None
    where = {id(p[0]): i for i, p in enumerate(r.photos) if p is not None and p[0] is not None}
    idx = [where.get(id(im)) for im in imgs]
    if any(i is None for i in idx) or len(set(idx)) != len(idx):
        return None
    return r, idx
