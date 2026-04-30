// three_webcam_cuda_stitcher_parallax_nvenc.cpp
//
// Three-webcam CUDA panorama stitcher with NVENC output encoding and simple
// per-frame parallax correction (ECC-based translation refinement).
//
// Pipeline:
//   Capture thread -> latest-frame buffer -> processing thread (CUDA)
//   -> simple parallax correction on overlap -> preview -> writer thread
//   -> FFmpeg h264_nvenc encoder
//
// Features:
// - Three webcam inputs
// - SIFT-based affine or homography initialization
// - Cylindrical warping on GPU
// - CUDA streams per camera + blend stream
// - GPU multiband blending
// - Latest-frame policy to reduce lag
// - Pinned-host uploads
// - FFmpeg NVENC writer (h264_nvenc) via stdin pipe
// - CSV FPS logging
// - Simple parallax correction using findTransformECC on overlap regions
//
// Notes:
// - Requires FFmpeg installed with h264_nvenc support.
// - The stitcher still downloads warped frames to CPU for the ECC correction
//   step and for feeding the FFmpeg pipe. The core warping/blending remains CUDA.
// - ECC correction is translation-only (simple residual alignment), not full
//   depth-aware parallax removal.
//
// Build:
// g++ -std=c++17 three_webcam_cuda_stitcher_parallax_nvenc.cpp \
//   -I/usr/local/include/opencv4 -L/usr/local/lib \
//   -lopencv_core -lopencv_imgproc -lopencv_highgui -lopencv_videoio -lopencv_video \
//   -lopencv_imgcodecs -lopencv_features2d -lopencv_flann -lopencv_calib3d \
//   -lopencv_cudaimgproc -lopencv_cudaarithm -lopencv_cudawarping \
//   -o out -O2 -pthread
//
// Run:
//   ./out 0 1 2 affine output.mp4
//   ./out 0 1 2 homography output.mp4

#include <opencv2/opencv.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/video.hpp>

#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <queue>
#include <deque>
#include <numeric>
#include <chrono>
#include <iostream>
#include <fstream>
#include <limits>
#include <cstdio>
#include <cstdlib>

using namespace cv;
using namespace std;
using Clock = chrono::high_resolution_clock;

static constexpr float DEFAULT_FOCAL = 1200.f;
static constexpr double EPS = 1e-6;
static const int MAX_PANO_W = 16000;
static const int MAX_PANO_H = 7000;
static const int PYRAMID_LEVELS = 5;
static constexpr int DISPLAY_W = 1600;
static constexpr int DISPLAY_H = 700;
static constexpr int CAP_W = 1920;
static constexpr int CAP_H = 1080;
static constexpr bool ENABLE_PARALLAX_CORRECTION = true;
static constexpr double ECC_DOWNSCALE = 0.25; // 0.25 = faster, 1.0 = full-res ECC

// ------------------------ latest-value buffer ------------------------
template <typename T>
class LatestBuffer {
    mutex m;
    condition_variable cv;
    T latest{};
    uint64_t seq = 0;
    bool has = false;
    bool closed = false;
public:
    void push(T &&item) {
        {
            lock_guard<mutex> lk(m);
            latest = std::move(item);
            ++seq;
            has = true;
        }
        cv.notify_all();
    }

    bool waitNext(uint64_t &lastSeq, T &out) {
        unique_lock<mutex> lk(m);
        cv.wait(lk, [&] { return closed || (has && seq > lastSeq); });
        if (closed && (!has || seq <= lastSeq)) return false;
        out = latest;
        lastSeq = seq;
        return true;
    }

    void close() {
        {
            lock_guard<mutex> lk(m);
            closed = true;
        }
        cv.notify_all();
    }
};

// ------------------------ bounded queue ------------------------
template<typename T>
class BoundedQueue {
    queue<T> q;
    mutex m;
    condition_variable cv_not_empty, cv_not_full;
    size_t capacity;
    bool closed = false;
public:
    explicit BoundedQueue(size_t cap=8): capacity(cap) {}
    bool push(T &&item) {
        unique_lock<mutex> lk(m);
        cv_not_full.wait(lk, [&](){ return q.size() < capacity || closed; });
        if (closed) return false;
        q.push(std::move(item));
        lk.unlock();
        cv_not_empty.notify_one();
        return true;
    }
    bool pop(T &out) {
        unique_lock<mutex> lk(m);
        cv_not_empty.wait(lk, [&](){ return !q.empty() || closed; });
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop();
        lk.unlock();
        cv_not_full.notify_one();
        return true;
    }
    void close() {
        unique_lock<mutex> lk(m);
        closed = true;
        lk.unlock();
        cv_not_empty.notify_all();
        cv_not_full.notify_all();
    }
};

struct FrameTriple { Mat L, C, R; int idx = 0; };
struct PreviewItem { Mat preview; int idx = 0; double ms = 0.0; };
struct GpuWriteItem { cuda::GpuMat fullGpu; int idx = 0; };

// ------------------------ geometry helpers ------------------------
static Point2f cylindricalPoint(float x, float y, float f, float cx, float cy)
{
    float xd = x - cx;
    float yd = y - cy;
    float theta = xd / f;
    float h = yd / f;
    float sx = f * tan(theta) + cx;
    float sy = f * h / cos(theta) + cy;
    return {sx, sy};
}

static void makeCylindricalMaps(int w, int h, float f, Mat &mapx, Mat &mapy)
{
    float cx = w * 0.5f;
    float cy = h * 0.5f;
    mapx.create(h, w, CV_32F);
    mapy.create(h, w, CV_32F);
    for (int y = 0; y < h; ++y)
    {
        float *mx = mapx.ptr<float>(y);
        float *my = mapy.ptr<float>(y);
        for (int x = 0; x < w; ++x)
        {
            Point2f p = cylindricalPoint((float)x, (float)y, f, cx, cy);
            mx[x] = p.x;
            my[x] = p.y;
        }
    }
}

static bool estimateAffineSIFT(const Mat &ref, const Mat &img, Mat &A_out)
{
    Mat gRef, gImg;
    cvtColor(ref, gRef, COLOR_BGR2GRAY);
    cvtColor(img, gImg, COLOR_BGR2GRAY);
    Ptr<SIFT> sift = SIFT::create();
    vector<KeyPoint> kRef, kImg;
    Mat dRef, dImg;
    sift->detectAndCompute(gRef, noArray(), kRef, dRef);
    sift->detectAndCompute(gImg, noArray(), kImg, dImg);
    if (dRef.empty() || dImg.empty()) return false;
    if (dRef.type() != CV_32F) dRef.convertTo(dRef, CV_32F);
    if (dImg.type() != CV_32F) dImg.convertTo(dImg, CV_32F);

    Ptr<DescriptorMatcher> matcher = DescriptorMatcher::create(DescriptorMatcher::FLANNBASED);
    vector<vector<DMatch>> knn;
    matcher->knnMatch(dImg, dRef, knn, 2);

    vector<Point2f> ptsImg, ptsRef;
    for (const auto &m : knn)
    {
        if (m.size() >= 2 && m[0].distance < 0.8f * m[1].distance)
        {
            ptsImg.push_back(kImg[m[0].queryIdx].pt);
            ptsRef.push_back(kRef[m[0].trainIdx].pt);
        }
    }
    if (ptsImg.size() < 8) return false;
    Mat aff = estimateAffinePartial2D(ptsImg, ptsRef, noArray(), RANSAC, 3.0);
    if (aff.empty()) return false;
    aff.convertTo(A_out, CV_32F);
    return true;
}

static bool estimateHomographySIFT(const Mat &src, const Mat &ref, Mat &Hout)
{
    Mat gRef, gSrc;
    cvtColor(ref, gRef, COLOR_BGR2GRAY);
    cvtColor(src, gSrc, COLOR_BGR2GRAY);
    Ptr<SIFT> sift = SIFT::create();
    vector<KeyPoint> kRef, kSrc;
    Mat dRef, dSrc;
    sift->detectAndCompute(gRef, noArray(), kRef, dRef);
    sift->detectAndCompute(gSrc, noArray(), kSrc, dSrc);
    if (dRef.empty() || dSrc.empty()) return false;
    if (dRef.type() != CV_32F) dRef.convertTo(dRef, CV_32F);
    if (dSrc.type() != CV_32F) dSrc.convertTo(dSrc, CV_32F);

    Ptr<DescriptorMatcher> matcher = DescriptorMatcher::create(DescriptorMatcher::FLANNBASED);
    vector<vector<DMatch>> knn;
    matcher->knnMatch(dSrc, dRef, knn, 2);

    vector<Point2f> ptsSrc, ptsRef;
    for (const auto &m : knn)
    {
        if (m.size() >= 2 && m[0].distance < 0.8f * m[1].distance)
        {
            ptsSrc.push_back(kSrc[m[0].queryIdx].pt);
            ptsRef.push_back(kRef[m[0].trainIdx].pt);
        }
    }
    if (ptsSrc.size() < 8) return false;
    Mat H = findHomography(ptsSrc, ptsRef, RANSAC, 4.0);
    if (H.empty()) return false;
    H.convertTo(Hout, CV_32F);
    return true;
}

static Mat make3x3FromAffine(const Mat &A2x3)
{
    Mat H = Mat::eye(3, 3, CV_32F);
    A2x3.copyTo(H(Rect(0, 0, 3, 2)));
    return H;
}

static void computePanoBBox3(
    int wC, int hC, const Mat &HC,
    int wL, int hL, const Mat &HL,
    int wR, int hR, const Mat &HR,
    float focal, int &panoW, int &panoH,
    float &tx, float &ty)
{
    vector<Point2f> pts;
    auto addCorners = [&](int w, int h, const Mat &H)
    {
        float cx = w * 0.5f;
        float cy = h * 0.5f;
        vector<Point2f> corners = {{0,0}, {(float)w,0}, {(float)w,(float)h}, {0,(float)h}};
        for (const auto &c : corners)
        {
            Point2f cyl = cylindricalPoint(c.x, c.y, focal, cx, cy);
            Mat p = (Mat_<float>(3,1) << cyl.x, cyl.y, 1.0f);
            Mat d = H * p;
            pts.push_back({d.at<float>(0,0) / d.at<float>(2,0), d.at<float>(1,0) / d.at<float>(2,0)});
        }
    };
    addCorners(wC, hC, HC);
    addCorners(wL, hL, HL);
    addCorners(wR, hR, HR);

    float minX = numeric_limits<float>::max(), minY = numeric_limits<float>::max();
    float maxX = -numeric_limits<float>::max(), maxY = -numeric_limits<float>::max();
    for (const auto &p : pts)
    {
        minX = min(minX, p.x);
        minY = min(minY, p.y);
        maxX = max(maxX, p.x);
        maxY = max(maxY, p.y);
    }

    const int pad = 16;
    panoW = (int)ceil(maxX - minX) + 2 * pad;
    panoH = (int)ceil(maxY - minY) + 2 * pad;
    tx = -minX + pad;
    ty = -minY + pad;

    if (panoW > MAX_PANO_W || panoH > MAX_PANO_H)
    {
        float sW = (float)MAX_PANO_W / (float)panoW;
        float sH = (float)MAX_PANO_H / (float)panoH;
        float s = min(sW, sH);
        if (s < 0.2f)
        {
            cerr << "Computed pano is too large. Use affine mode or better camera overlap.\n";
            exit(1);
        }
        panoW = (int)ceil(panoW * s);
        panoH = (int)ceil(panoH * s);
        tx *= s;
        ty *= s;
    }
}

static int adjustPyramidLevels(Size sz, int wanted)
{
    int levels = 1;
    int w = sz.width;
    int h = sz.height;
    while (levels < wanted && w >= 2 && h >= 2)
    {
        w /= 2;
        h /= 2;
        ++levels;
    }
    return max(1, levels);
}

// ------------------------ ECC-based parallax correction ------------------------
static bool estimateTranslationECC(
    const Mat &refBgr,
    const Mat &imgBgr,
    const Mat &refMask8u,
    const Mat &imgMask8u,
    Mat &warpOut,
    double downscale = ECC_DOWNSCALE)
{
    Mat overlap;
    bitwise_and(refMask8u, imgMask8u, overlap);
    threshold(overlap, overlap, 0, 255, THRESH_BINARY);

    vector<Point> nz;
    findNonZero(overlap, nz);
    if (nz.empty()) return false;

    Rect roi = boundingRect(nz);
    if (roi.width < 32 || roi.height < 32) return false;

    Mat refGray, imgGray, roiMask;
    cvtColor(refBgr(roi), refGray, COLOR_BGR2GRAY);
    cvtColor(imgBgr(roi), imgGray, COLOR_BGR2GRAY);
    roiMask = overlap(roi).clone();

    refGray.convertTo(refGray, CV_32F, 1.0 / 255.0);
    imgGray.convertTo(imgGray, CV_32F, 1.0 / 255.0);
    GaussianBlur(refGray, refGray, Size(5, 5), 0);
    GaussianBlur(imgGray, imgGray, Size(5, 5), 0);

    double scale = downscale;
    if (scale > 0.999) scale = 1.0;
    if (scale < 0.1) scale = 0.1;

    if (scale < 1.0)
    {
        Mat refSmall, imgSmall, maskSmall;
        resize(refGray, refSmall, Size(), scale, scale, INTER_AREA);
        resize(imgGray, imgSmall, Size(), scale, scale, INTER_AREA);
        resize(roiMask, maskSmall, Size(), scale, scale, INTER_NEAREST);
        refGray = std::move(refSmall);
        imgGray = std::move(imgSmall);
        roiMask = std::move(maskSmall);
    }

    if (refGray.empty() || imgGray.empty() || refGray.size() != imgGray.size()) return false;
    if (countNonZero(roiMask) < 200) return false;

    Mat warp = Mat::eye(2, 3, CV_32F);
    TermCriteria criteria(TermCriteria::COUNT + TermCriteria::EPS, 30, 1e-5);

    try
    {
        // ECC will align imgGray to refGray over the overlap region.
        findTransformECC(refGray, imgGray, warp, MOTION_TRANSLATION, criteria, roiMask, 5);
    }
    catch (const cv::Exception &)
    {
        return false;
    }

    if (scale < 1.0)
    {
        warp.at<float>(0, 2) /= (float)scale;
        warp.at<float>(1, 2) /= (float)scale;
    }

    warpOut = warp;
    return true;
}

// ------------------------ pyramids ------------------------
static void buildGaussianPyramidGPU(const cuda::GpuMat &src, int levels, vector<cuda::GpuMat> &pyr, cuda::Stream &stream)
{
    pyr.clear();
    pyr.resize(levels);
    pyr[0] = src.clone();
    for (int i = 1; i < levels; ++i)
        cuda::pyrDown(pyr[i - 1], pyr[i], stream);
}

static void buildLaplacianPyramidGPU(const cuda::GpuMat &src, int levels,
                                     vector<cuda::GpuMat> &lapPyr,
                                     vector<cuda::GpuMat> &gaussPyr,
                                     cuda::Stream &stream)
{
    buildGaussianPyramidGPU(src, levels, gaussPyr, stream);
    lapPyr.resize(levels);
    for (int i = 0; i < levels - 1; ++i)
    {
        cuda::GpuMat up;
        cuda::pyrUp(gaussPyr[i + 1], up, stream);
        if (up.size() != gaussPyr[i].size())
            cuda::resize(up, up, gaussPyr[i].size(), 0, 0, INTER_LINEAR, stream);
        cuda::subtract(gaussPyr[i], up, lapPyr[i], noArray(), -1, stream);
    }
    lapPyr[levels - 1] = gaussPyr[levels - 1];
}

static void reconstructFromLaplacianGPU(const vector<cuda::GpuMat> &lapPyr, cuda::GpuMat &dst, cuda::Stream &stream)
{
    int levels = (int)lapPyr.size();
    cuda::GpuMat cur = lapPyr[levels - 1].clone();
    for (int i = levels - 2; i >= 0; --i)
    {
        cuda::GpuMat up;
        cuda::pyrUp(cur, up, stream);
        if (up.size() != lapPyr[i].size())
            cuda::resize(up, up, lapPyr[i].size(), 0, 0, INTER_LINEAR, stream);
        cuda::add(up, lapPyr[i], cur, noArray(), -1, stream);
    }
    dst = cur;
}

static Mat softWeightFromMask(const Mat &mask8u)
{
    Mat mask;
    if (mask8u.type() != CV_8UC1) mask8u.convertTo(mask, CV_8UC1);
    else mask = mask8u;
    Mat dist;
    distanceTransform(mask, dist, DIST_L2, 3);
    normalize(dist, dist, 0.0, 1.0, NORM_MINMAX);
    return dist;
}

static void buildWeightPyramidGPU(const cuda::GpuMat &src, int levels, vector<cuda::GpuMat> &pyr, cuda::Stream &stream)
{
    buildGaussianPyramidGPU(src, levels, pyr, stream);
}

static void blendLaplacianPyramidsGPU(const vector<cuda::GpuMat> &lapL,
                                      const vector<cuda::GpuMat> &lapC,
                                      const vector<cuda::GpuMat> &lapR,
                                      const vector<cuda::GpuMat> &wL,
                                      const vector<cuda::GpuMat> &wC,
                                      const vector<cuda::GpuMat> &wR,
                                      vector<cuda::GpuMat> &outLap,
                                      cuda::Stream &stream)
{
    int levels = (int)lapL.size();
    outLap.resize(levels);
    for (int i = 0; i < levels; ++i)
    {
        vector<cuda::GpuMat> ch(3);
        ch[0] = wL[i]; ch[1] = wL[i]; ch[2] = wL[i];
        cuda::GpuMat wL3;
        cuda::merge(ch, wL3);
        ch[0] = wC[i]; ch[1] = wC[i]; ch[2] = wC[i];
        cuda::GpuMat wC3;
        cuda::merge(ch, wC3);
        ch[0] = wR[i]; ch[1] = wR[i]; ch[2] = wR[i];
        cuda::GpuMat wR3;
        cuda::merge(ch, wR3);

        cuda::GpuMat denom;
        cuda::add(wL3, wC3, denom, noArray(), -1, stream);
        cuda::add(denom, wR3, denom, noArray(), -1, stream);
        cuda::add(denom, Scalar::all((float)EPS), denom, noArray(), -1, stream);

        cuda::GpuMat tL, tC, tR, num;
        cuda::multiply(lapL[i], wL3, tL, 1.0, -1, stream);
        cuda::multiply(lapC[i], wC3, tC, 1.0, -1, stream);
        cuda::multiply(lapR[i], wR3, tR, 1.0, -1, stream);
        cuda::add(tL, tC, num, noArray(), -1, stream);
        cuda::add(num, tR, num, noArray(), -1, stream);
        cuda::divide(num, denom, outLap[i], 1.0, -1, stream);
    }
}

static Rect computeUnionCropROI(const Mat &mL, const Mat &mC, const Mat &mR)
{
    Mat uni = mL | mC | mR;
    vector<Point> nz;
    findNonZero(uni, nz);
    if (nz.empty()) return Rect(0, 0, mL.cols, mL.rows);
    Rect roi = boundingRect(nz);
    const int pad = 8;
    roi.x = max(0, roi.x - pad);
    roi.y = max(0, roi.y - pad);
    roi.width = min(mL.cols - roi.x, roi.width + 2 * pad);
    roi.height = min(mL.rows - roi.y, roi.height + 2 * pad);
    return roi;
}

// ------------------------ FFmpeg NVENC writer ------------------------
class FFmpegNVENCWriter {
    FILE *pipe = nullptr;
    int width = 0;
    int height = 0;
    double fps = 30.0;
    string outPath;
public:
    ~FFmpegNVENCWriter() { close(); }

    bool open(const string &path, int w, int h, double framerate = 30.0) {
        outPath = path;
        width = w;
        height = h;
        fps = framerate;

        char cmd[2048];
        snprintf(cmd, sizeof(cmd),
                 "ffmpeg -y -loglevel error "
                 "-f rawvideo -pix_fmt bgr24 -s %dx%d -r %.3f -i - "
                 "-c:v h264_nvenc -preset p4 -tune ll -pix_fmt yuv420p \"%s\"",
                 width, height, fps, outPath.c_str());

        pipe = popen(cmd, "w");
        return pipe != nullptr;
    }

    bool write(const Mat &frameBgr) {
        if (!pipe) return false;
        if (frameBgr.empty() || frameBgr.cols != width || frameBgr.rows != height || frameBgr.type() != CV_8UC3)
            return false;
        size_t bytes = frameBgr.total() * frameBgr.elemSize();
        size_t written = fwrite(frameBgr.data, 1, bytes, pipe);
        return written == bytes;
    }

    void close() {
        if (pipe) {
            fflush(pipe);
            pclose(pipe);
            pipe = nullptr;
        }
    }
};

int main(int argc, char **argv)
{
    int camLIdx = 0, camCIdx = 1, camRIdx = 2;
    string mode = "affine";
    string outFile;

    if (argc >= 4) {
        camLIdx = atoi(argv[1]);
        camCIdx = atoi(argv[2]);
        camRIdx = atoi(argv[3]);
    }
    if (argc >= 5) mode = argv[4];
    if (argc >= 6) outFile = argv[5];

    if (cuda::getCudaEnabledDeviceCount() <= 0) {
        cerr << "CUDA device not available or OpenCV not built with CUDA support.\n";
        return 1;
    }
    cuda::setDevice(0);

    VideoCapture capL(camLIdx), capC(camCIdx), capR(camRIdx);
    if (!capL.isOpened() || !capC.isOpened() || !capR.isOpened()) {
        cerr << "Failed to open one or more webcams.\n";
        return 1;
    }

    capL.set(CAP_PROP_FRAME_WIDTH, CAP_W); capL.set(CAP_PROP_FRAME_HEIGHT, CAP_H); capL.set(CAP_PROP_BUFFERSIZE, 1);
    capC.set(CAP_PROP_FRAME_WIDTH, CAP_W); capC.set(CAP_PROP_FRAME_HEIGHT, CAP_H); capC.set(CAP_PROP_BUFFERSIZE, 1);
    capR.set(CAP_PROP_FRAME_WIDTH, CAP_W); capR.set(CAP_PROP_FRAME_HEIGHT, CAP_H); capR.set(CAP_PROP_BUFFERSIZE, 1);

    Mat firstL, firstC, firstR;
    if (!capL.read(firstL) || !capC.read(firstC) || !capR.read(firstR) || firstL.empty() || firstC.empty() || firstR.empty()) {
        cerr << "Failed to read initial webcam frames.\n";
        return 1;
    }

    Mat Hcenter3 = Mat::eye(3, 3, CV_32F);
    Mat Hleft3 = Mat::eye(3, 3, CV_32F);
    Mat Hright3 = Mat::eye(3, 3, CV_32F);
    bool okLeft = false, okRight = false;
    Mat Aleft, Aright;

    if (mode == "homography") {
        Mat tmpL, tmpR;
        okLeft = estimateHomographySIFT(firstL, firstC, tmpL);
        okRight = estimateHomographySIFT(firstR, firstC, tmpR);
        if (okLeft && okRight) {
            Hleft3 = tmpL;
            Hright3 = tmpR;
        } else {
            cerr << "Homography failed on first frames. Falling back to affine if possible.\n";
            mode = "affine";
        }
    }

    if (mode == "affine") {
        okLeft = estimateAffineSIFT(firstC, firstL, Aleft);
        okRight = estimateAffineSIFT(firstC, firstR, Aright);
        if (okLeft && okRight) {
            Hleft3 = make3x3FromAffine(Aleft);
            Hright3 = make3x3FromAffine(Aright);
        } else {
            cerr << "Affine estimation failed on first frames.\n";
            return 1;
        }
    }

    int panoW = 0, panoH = 0;
    float tx = 0.0f, ty = 0.0f;
    computePanoBBox3(firstC.cols, firstC.rows, Hcenter3,
                     firstL.cols, firstL.rows, Hleft3,
                     firstR.cols, firstR.rows, Hright3,
                     DEFAULT_FOCAL, panoW, panoH, tx, ty);

    Mat T = (Mat_<float>(3,3) << 1,0,tx, 0,1,ty, 0,0,1);
    Mat HCenterToPano = T * Hcenter3;
    Mat HLeftToPano = T * Hleft3;
    Mat HRightToPano = T * Hright3;
    Mat ACenterToPano = HCenterToPano(Rect(0,0,3,2)).clone();
    Mat ALeftToPano   = HLeftToPano(Rect(0,0,3,2)).clone();
    Mat ARightToPano  = HRightToPano(Rect(0,0,3,2)).clone();

    cout << "Mode: " << mode << "\n";
    cout << "Pano size: " << panoW << " x " << panoH << "\n";

    Mat mapxL, mapyL, mapxC, mapyC, mapxR, mapyR;
    makeCylindricalMaps(firstL.cols, firstL.rows, DEFAULT_FOCAL, mapxL, mapyL);
    makeCylindricalMaps(firstC.cols, firstC.rows, DEFAULT_FOCAL, mapxC, mapyC);
    makeCylindricalMaps(firstR.cols, firstR.rows, DEFAULT_FOCAL, mapxR, mapyR);
    cuda::GpuMat gmapxL(mapxL), gmapyL(mapyL), gmapxC(mapxC), gmapyC(mapyC), gmapxR(mapxR), gmapyR(mapyR);

    cuda::Stream streamL, streamC, streamR, streamBlend;

    namedWindow("Three Webcam Panorama", WINDOW_NORMAL);
    resizeWindow("Three Webcam Panorama", min(DISPLAY_W, panoW), min(DISPLAY_H, panoH));

    FFmpegNVENCWriter nvencWriter;
    bool writerEnabled = false;
    if (!outFile.empty()) {
        writerEnabled = nvencWriter.open(outFile, panoW, panoH, 30.0);
        if (!writerEnabled) {
            cerr << "Warning: could not open NVENC writer. Output will not be saved.\n";
        }
    }

    LatestBuffer<FrameTriple> inputBuffer;
    LatestBuffer<PreviewItem> previewBuffer;
    BoundedQueue<GpuWriteItem> writeQueue(4);
    atomic<bool> stopAll(false);

    inputBuffer.push(FrameTriple{firstL, firstC, firstR, 0});

    thread captureThread([&]() {
        int idx = 1;
        while (!stopAll) {
            Mat L, C, R;
            if (!capL.read(L) || !capC.read(C) || !capR.read(R)) break;
            if (L.empty() || C.empty() || R.empty()) continue;
            inputBuffer.push(FrameTriple{std::move(L), std::move(C), std::move(R), idx++});
        }
        inputBuffer.close();
    });

    thread writerThread([&]() {
        while (!stopAll) {
            GpuWriteItem item;
            if (!writeQueue.pop(item)) break;
            Mat frame;
            item.fullGpu.download(frame);
            if (!frame.empty() && writerEnabled) {
                nvencWriter.write(frame);
            }
        }
    });

    ofstream csvFile("csvfile.csv", ios::trunc);
    csvFile << "Frame,Execution Time,FPS,MAvg,MWAvg\n";
    csvFile << fixed << setprecision(3);
    deque<double> fpsWindow;
    const size_t SMA_WINDOW = 100;
    auto updateSMA = [&](double fps) -> double {
        fpsWindow.push_back(fps);
        if (fpsWindow.size() > SMA_WINDOW) fpsWindow.pop_front();
        double sum = accumulate(fpsWindow.begin(), fpsWindow.end(), 0.0);
        return sum / static_cast<double>(fpsWindow.size());
    };

    thread processingThread([&]() {
        uint64_t lastSeq = 0;
        int processed = 0;
        while (!stopAll) {
            FrameTriple triple;
            if (!inputBuffer.waitNext(lastSeq, triple)) break;

            auto t0 = Clock::now();

            Mat tmpL = triple.L.clone();
            Mat tmpC = triple.C.clone();
            Mat tmpR = triple.R.clone();
            cuda::HostMem hostL(tmpL, cuda::HostMem::PAGE_LOCKED);
            cuda::HostMem hostC(tmpC, cuda::HostMem::PAGE_LOCKED);
            cuda::HostMem hostR(tmpR, cuda::HostMem::PAGE_LOCKED);

            cuda::GpuMat gL, gC, gR;
            gL.upload(hostL, streamL);
            gC.upload(hostC, streamC);
            gR.upload(hostR, streamR);

            cuda::GpuMat cylL, cylC, cylR;
            cuda::remap(gL, cylL, gmapxL, gmapyL, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamL);
            cuda::remap(gC, cylC, gmapxC, gmapyC, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamC);
            cuda::remap(gR, cylR, gmapxR, gmapyR, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamR);
            cylL.convertTo(cylL, CV_32F, 1.0 / 255.0, streamL);
            cylC.convertTo(cylC, CV_32F, 1.0 / 255.0, streamC);
            cylR.convertTo(cylR, CV_32F, 1.0 / 255.0, streamR);

            cuda::GpuMat warpL(panoH, panoW, CV_32FC3), warpC(panoH, panoW, CV_32FC3), warpR(panoH, panoW, CV_32FC3);
            if (mode == "homography") {
                cuda::warpPerspective(cylL, warpL, HLeftToPano, Size(panoW, panoH), INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamL);
                cuda::warpPerspective(cylC, warpC, HCenterToPano, Size(panoW, panoH), INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamC);
                cuda::warpPerspective(cylR, warpR, HRightToPano, Size(panoW, panoH), INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamR);
            } else {
                cuda::warpAffine(cylL, warpL, ALeftToPano, Size(panoW, panoH), INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamL);
                cuda::warpAffine(cylC, warpC, ACenterToPano, Size(panoW, panoH), INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamC);
                cuda::warpAffine(cylR, warpR, ARightToPano, Size(panoW, panoH), INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamR);
            }
            streamL.waitForCompletion();
            streamC.waitForCompletion();
            streamR.waitForCompletion();

            Mat panoL32f, panoC32f, panoR32f;
            Mat maskL, maskC, maskR;
            warpL.download(panoL32f);
            warpC.download(panoC32f);
            warpR.download(panoR32f);

            // Build full masks from non-zero pixels in panorama space.
            cvtColor(panoL32f, maskL, COLOR_BGR2GRAY);
            cvtColor(panoC32f, maskC, COLOR_BGR2GRAY);
            cvtColor(panoR32f, maskR, COLOR_BGR2GRAY);
            threshold(maskL, maskL, 1e-6, 255, THRESH_BINARY);
            threshold(maskC, maskC, 1e-6, 255, THRESH_BINARY);
            threshold(maskR, maskR, 1e-6, 255, THRESH_BINARY);
            maskL.convertTo(maskL, CV_8U);
            maskC.convertTo(maskC, CV_8U);
            maskR.convertTo(maskR, CV_8U);

            // --- Simple parallax correction (ECC-based translation) ---
            if (ENABLE_PARALLAX_CORRECTION)
            {
                Mat eccWarpL = Mat::eye(2, 3, CV_32F);
                Mat eccWarpR = Mat::eye(2, 3, CV_32F);
                Mat corrL = panoL32f.clone();
                Mat corrR = panoR32f.clone();
                Mat corrMaskL = maskL.clone();
                Mat corrMaskR = maskR.clone();

                bool leftOk = estimateTranslationECC(panoC32f, panoL32f, maskC, maskL, eccWarpL);
                bool rightOk = estimateTranslationECC(panoC32f, panoR32f, maskC, maskR, eccWarpR);

                if (leftOk)
                {
                    warpAffine(panoL32f, corrL, eccWarpL, Size(panoW, panoH), INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0));
                    warpAffine(maskL, corrMaskL, eccWarpL, Size(panoW, panoH), INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0));
                }
                if (rightOk)
                {
                    warpAffine(panoR32f, corrR, eccWarpR, Size(panoW, panoH), INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0));
                    warpAffine(maskR, corrMaskR, eccWarpR, Size(panoW, panoH), INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0));
                }

                panoL32f = std::move(corrL);
                panoR32f = std::move(corrR);
                maskL = std::move(corrMaskL);
                maskR = std::move(corrMaskR);
            }

            Rect roi = computeUnionCropROI(maskL, maskC, maskR);
            if (roi.width <= 0 || roi.height <= 0)
            {
                roi = Rect(0, 0, panoW, panoH);
            }

            Mat cropL = panoL32f(roi).clone();
            Mat cropC = panoC32f(roi).clone();
            Mat cropR = panoR32f(roi).clone();
            Mat cropMaskL = maskL(roi).clone();
            Mat cropMaskC = maskC(roi).clone();
            Mat cropMaskR = maskR(roi).clone();

            threshold(cropMaskL, cropMaskL, 0, 255, THRESH_BINARY);
            threshold(cropMaskC, cropMaskC, 0, 255, THRESH_BINARY);
            threshold(cropMaskR, cropMaskR, 0, 255, THRESH_BINARY);

            Mat wLcpu = softWeightFromMask(cropMaskL);
            Mat wCcpu = softWeightFromMask(cropMaskC);
            Mat wRcpu = softWeightFromMask(cropMaskR);
            Mat sumW = wLcpu + wCcpu + wRcpu + (float)EPS;
            divide(wLcpu, sumW, wLcpu);
            divide(wCcpu, sumW, wCcpu);
            divide(wRcpu, sumW, wRcpu);

            cuda::GpuMat gCropL(cropL), gCropC(cropC), gCropR(cropR);
            cuda::GpuMat gwL(wLcpu), gwC(wCcpu), gwR(wRcpu);

            int blendLevels = adjustPyramidLevels(cropL.size(), PYRAMID_LEVELS);
            vector<cuda::GpuMat> lapL, lapC, lapR, gLpyr, gCpyr, gRpyr, wLpyr, wCpyr, wRpyr;
            buildLaplacianPyramidGPU(gCropL, blendLevels, lapL, gLpyr, streamBlend);
            buildLaplacianPyramidGPU(gCropC, blendLevels, lapC, gCpyr, streamBlend);
            buildLaplacianPyramidGPU(gCropR, blendLevels, lapR, gRpyr, streamBlend);
            buildWeightPyramidGPU(gwL, blendLevels, wLpyr, streamBlend);
            buildWeightPyramidGPU(gwC, blendLevels, wCpyr, streamBlend);
            buildWeightPyramidGPU(gwR, blendLevels, wRpyr, streamBlend);

            vector<cuda::GpuMat> blendedLap;
            blendLaplacianPyramidsGPU(lapL, lapC, lapR, wLpyr, wCpyr, wRpyr, blendedLap, streamBlend);

            cuda::GpuMat panoFinalGPU;
            reconstructFromLaplacianGPU(blendedLap, panoFinalGPU, streamBlend);
            cuda::GpuMat panoU8GPU;
            panoFinalGPU.convertTo(panoU8GPU, CV_8UC3, 255.0, streamBlend);

            cuda::GpuMat previewGpu;
            cuda::resize(panoU8GPU, previewGpu, Size(min(DISPLAY_W, cropL.cols), min(DISPLAY_H, cropL.rows)), 0, 0, INTER_LINEAR, streamBlend);
            streamBlend.waitForCompletion();

            double ms = chrono::duration<double, milli>(Clock::now() - t0).count();
            double fps = (ms > 0.0) ? 1000.0 / ms : 0.0;
            double sma = updateSMA(fps);
            csvFile << processed << "," << ms << "," << fps << "," << sma << "," << sma << "\n";
            if (processed % 30 == 0) csvFile.flush();

            Mat preview;
            previewGpu.download(preview);
            putText(preview, "Frame " + to_string(processed) + "  ms=" + to_string((int)ms),
                    Point(20, 40), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0,0,255), 2, LINE_AA);
            previewBuffer.push(PreviewItem{std::move(preview), processed, ms});

            if (writerEnabled) {
                writeQueue.push(GpuWriteItem{panoU8GPU, processed});
            }

            ++processed;
        }
        csvFile.close();
        previewBuffer.close();
        writeQueue.close();
    });

    uint64_t lastPreviewSeq = 0;
    int displayed = 0;
    while (!stopAll) {
        PreviewItem item;
        if (!previewBuffer.waitNext(lastPreviewSeq, item)) break;
        imshow("Three Webcam Panorama", item.preview);
        ++displayed;
        char key = (char)waitKey(1);
        if (key == 27) {
            stopAll = true;
            inputBuffer.close();
            previewBuffer.close();
            writeQueue.close();
            break;
        }
    }

    stopAll = true;
    inputBuffer.close();
    previewBuffer.close();
    writeQueue.close();
    if (captureThread.joinable()) captureThread.join();
    if (processingThread.joinable()) processingThread.join();
    if (writerThread.joinable()) writerThread.join();

    nvencWriter.close();
    capL.release();
    capC.release();
    capR.release();
    destroyAllWindows();
    cout << "Displayed frames: " << displayed << "\n";
    return 0;
}

