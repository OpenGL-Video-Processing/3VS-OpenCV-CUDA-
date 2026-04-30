// three_webcam_cuda_stitcher_pipelined_v4.cpp
//
// Next-level pipelined three-webcam CUDA panorama stitcher.
//
// Upgrades over v3:
// - Input capture thread uses latest-frame policy to avoid backlog
// - Processing runs in its own thread
// - Main thread only displays the latest preview (low-latency)
// - Writer runs in its own thread and downloads full-resolution frames
// - GPU output is kept on-device until the writer thread downloads it
// - CUDA streams used for per-camera upload/remap/warp plus blend stream
// - Multiband blending stays on GPU
// - Static masks / weight pyramids are precomputed once
// - CSV FPS logging retained
// - Pinned-host uploads retained
//
// Build:
// g++ -std=c++17 three_webcam_cuda_stitcher_pipelined_v4.cpp \
//   -I/usr/local/include/opencv4 -L/usr/local/lib \
//   -lopencv_core -lopencv_imgproc -lopencv_highgui -lopencv_videoio -lopencv_imgcodecs \
//   -lopencv_features2d -lopencv_flann -lopencv_calib3d \
//   -lopencv_cudaimgproc -lopencv_cudaarithm -lopencv_cudawarping \
//   -o out -O2 -pthread
//
// Run:
// ./out 0 1 2 affine
// ./out 0 1 2 homography
// ./out 0 1 2 affine output.mp4

#include <opencv2/opencv.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/features2d.hpp>

#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <atomic>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <limits>
#include <fstream>
#include <deque>
#include <numeric>

using namespace cv;
using namespace std;
using Clock = chrono::high_resolution_clock;

static constexpr float DEFAULT_FOCAL = 3000.f;
static constexpr double EPS = 1e-6;
static const int MAX_PANO_W = 16000;
static const int MAX_PANO_H = 7000;
static const int PYRAMID_LEVELS = 5;
static constexpr int DISPLAY_W = 1600;
static constexpr int DISPLAY_H = 700;

// ------------------------ latest-value buffer ------------------------
template <typename T>
class LatestBuffer {
    mutex m;
    condition_variable cv;
    T latest;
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
        out = latest; // copy the ref-counted object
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

// ------------------------ bounded FIFO ------------------------
template<typename T>
class BoundedQueue {
    queue<T> q;
    mutex m;
    condition_variable cv_not_empty, cv_not_full;
    size_t capacity;
    bool closed = false;
public:
    BoundedQueue(size_t cap=8): capacity(cap) {}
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

// ------------------------ data types ------------------------
struct FrameTriple { Mat L, C, R; int idx = 0; };
struct PreviewItem { cuda::GpuMat previewGpu; int idx = 0; double ms = 0.0; };
struct WriteGpuItem { cuda::GpuMat fullGpu; int idx = 0; };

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

// ------------------------ GPU pyramid helpers ------------------------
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

// ------------------------ blend cache ------------------------
struct PrecomputedBlend {
    Rect cropRoi;
    int levels = 1;
    vector<cuda::GpuMat> wLpyr, wCpyr, wRpyr;
};

static PrecomputedBlend precomputeBlendCache(
    const Mat &firstL, const Mat &firstC, const Mat &firstR,
    const Mat &HLeftToPano, const Mat &HCenterToPano, const Mat &HRightToPano,
    const string &mode, const Size &panoSize,
    const Mat &gmapxL, const Mat &gmapyL,
    const Mat &gmapxC, const Mat &gmapyC,
    const Mat &gmapxR, const Mat &gmapyR)
{
    PrecomputedBlend cache;
    Mat srcMaskL(firstL.size(), CV_8UC1, Scalar(255));
    Mat srcMaskC(firstC.size(), CV_8UC1, Scalar(255));
    Mat srcMaskR(firstR.size(), CV_8UC1, Scalar(255));

    cuda::GpuMat gSrcMaskL(srcMaskL), gSrcMaskC(srcMaskC), gSrcMaskR(srcMaskR);
    cuda::GpuMat gmapxL_(gmapxL), gmapyL_(gmapyL), gmapxC_(gmapxC), gmapyC_(gmapyC), gmapxR_(gmapxR), gmapyR_(gmapyR);
    cuda::Stream s;

    cuda::GpuMat cylMaskL, cylMaskC, cylMaskR;
    cuda::GpuMat warpMaskL(panoSize, CV_8UC1), warpMaskC(panoSize, CV_8UC1), warpMaskR(panoSize, CV_8UC1);

    cuda::remap(gSrcMaskL, cylMaskL, gmapxL_, gmapyL_, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), s);
    cuda::remap(gSrcMaskC, cylMaskC, gmapxC_, gmapyC_, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), s);
    cuda::remap(gSrcMaskR, cylMaskR, gmapxR_, gmapyR_, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), s);

    if (mode == "homography")
    {
        cuda::warpPerspective(cylMaskL, warpMaskL, HLeftToPano, panoSize, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), s);
        cuda::warpPerspective(cylMaskC, warpMaskC, HCenterToPano, panoSize, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), s);
        cuda::warpPerspective(cylMaskR, warpMaskR, HRightToPano, panoSize, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), s);
    }
    else
    {
        cuda::warpAffine(cylMaskL, warpMaskL, HLeftToPano(Rect(0,0,3,2)), panoSize, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), s);
        cuda::warpAffine(cylMaskC, warpMaskC, HCenterToPano(Rect(0,0,3,2)), panoSize, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), s);
        cuda::warpAffine(cylMaskR, warpMaskR, HRightToPano(Rect(0,0,3,2)), panoSize, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), s);
    }

    Mat maskL, maskC, maskR;
    warpMaskL.download(maskL, s);
    warpMaskC.download(maskC, s);
    warpMaskR.download(maskR, s);
    s.waitForCompletion();

    cache.cropRoi = computeUnionCropROI(maskL, maskC, maskR);
    Mat mL = maskL(cache.cropRoi).clone();
    Mat mC = maskC(cache.cropRoi).clone();
    Mat mR = maskR(cache.cropRoi).clone();
    threshold(mL, mL, 0, 255, THRESH_BINARY);
    threshold(mC, mC, 0, 255, THRESH_BINARY);
    threshold(mR, mR, 0, 255, THRESH_BINARY);

    Mat wLcpu = softWeightFromMask(mL);
    Mat wCcpu = softWeightFromMask(mC);
    Mat wRcpu = softWeightFromMask(mR);
    Mat sumW = wLcpu + wCcpu + wRcpu + (float)EPS;
    divide(wLcpu, sumW, wLcpu);
    divide(wCcpu, sumW, wCcpu);
    divide(wRcpu, sumW, wRcpu);

    cuda::GpuMat gwL(wLcpu), gwC(wCcpu), gwR(wRcpu);
    cache.levels = adjustPyramidLevels(mL.size(), PYRAMID_LEVELS);
    buildWeightPyramidGPU(gwL, cache.levels, cache.wLpyr, s);
    buildWeightPyramidGPU(gwC, cache.levels, cache.wCpyr, s);
    buildWeightPyramidGPU(gwR, cache.levels, cache.wRpyr, s);
    s.waitForCompletion();
    return cache;
}

// ------------------------ current frame output to writer ------------------------
struct GpuWriteItem { cuda::GpuMat fullGpu; int idx = 0; };

int main(int argc, char **argv)
{
    int camLIdx = 0, camCIdx = 1, camRIdx = 2;
    string mode = "affine";
    string outFile;

    if (argc >= 4)
    {
        camLIdx = atoi(argv[1]);
        camCIdx = atoi(argv[2]);
        camRIdx = atoi(argv[3]);
    }
    if (argc >= 5) mode = argv[4];
    if (argc >= 6) outFile = argv[5];

    if (cuda::getCudaEnabledDeviceCount() <= 0)
    {
        cerr << "CUDA device not available or OpenCV not built with CUDA support.\n";
        return 1;
    }
    cuda::setDevice(0);

    VideoCapture capL(camLIdx), capC(camCIdx), capR(camRIdx);
    if (!capL.isOpened() || !capC.isOpened() || !capR.isOpened())
    {
        cerr << "Failed to open one or more webcams.\n";
        return 1;
    }

    const int W = 1920, H = 1080;
    capL.set(CAP_PROP_FRAME_WIDTH, W); capL.set(CAP_PROP_FRAME_HEIGHT, H); capL.set(CAP_PROP_BUFFERSIZE, 1);
    capC.set(CAP_PROP_FRAME_WIDTH, W); capC.set(CAP_PROP_FRAME_HEIGHT, H); capC.set(CAP_PROP_BUFFERSIZE, 1);
    capR.set(CAP_PROP_FRAME_WIDTH, W); capR.set(CAP_PROP_FRAME_HEIGHT, H); capR.set(CAP_PROP_BUFFERSIZE, 1);

    Mat firstL, firstC, firstR;
    if (!capL.read(firstL) || !capC.read(firstC) || !capR.read(firstR) || firstL.empty() || firstC.empty() || firstR.empty())
    {
        cerr << "Failed to read initial webcam frames.\n";
        return 1;
    }

    // Estimate transforms relative to center camera.
    Mat Hcenter3 = Mat::eye(3, 3, CV_32F);
    Mat Hleft3 = Mat::eye(3, 3, CV_32F);
    Mat Hright3 = Mat::eye(3, 3, CV_32F);
    bool okLeft = false, okRight = false;
    Mat Aleft, Aright;

    if (mode == "homography")
    {
        Mat tmpL, tmpR;
        okLeft = estimateHomographySIFT(firstL, firstC, tmpL);
        okRight = estimateHomographySIFT(firstR, firstC, tmpR);
        if (okLeft && okRight)
        {
            Hleft3 = tmpL;
            Hright3 = tmpR;
        }
        else
        {
            cerr << "Homography failed on first frames. Falling back to affine if possible.\n";
            mode = "affine";
        }
    }
    if (mode == "affine")
    {
        okLeft = estimateAffineSIFT(firstC, firstL, Aleft);
        okRight = estimateAffineSIFT(firstC, firstR, Aright);
        if (okLeft && okRight)
        {
            Hleft3 = make3x3FromAffine(Aleft);
            Hright3 = make3x3FromAffine(Aright);
        }
        else
        {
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

    // Cylindrical maps (static)
    Mat mapxL, mapyL, mapxC, mapyC, mapxR, mapyR;
    makeCylindricalMaps(firstL.cols, firstL.rows, DEFAULT_FOCAL, mapxL, mapyL);
    makeCylindricalMaps(firstC.cols, firstC.rows, DEFAULT_FOCAL, mapxC, mapyC);
    makeCylindricalMaps(firstR.cols, firstR.rows, DEFAULT_FOCAL, mapxR, mapyR);
    cuda::GpuMat gmapxL(mapxL), gmapyL(mapyL), gmapxC(mapxC), gmapyC(mapyC), gmapxR(mapxR), gmapyR(mapyR);

    cuda::Stream streamL, streamC, streamR, streamBlend;

    // Precompute static blend cache from first frame geometry.
    PrecomputedBlend blendCache = precomputeBlendCache(
        firstL, firstC, firstR,
        HLeftToPano, HCenterToPano, HRightToPano,
        mode, Size(panoW, panoH),
        mapxL, mapyL, mapxC, mapyC, mapxR, mapyR);

    const Size panoSize(panoW, panoH);
    const Size displaySize(min(DISPLAY_W, panoW), min(DISPLAY_H, panoH));

    namedWindow("Three Webcam Panorama", WINDOW_NORMAL);
    resizeWindow("Three Webcam Panorama", displaySize.width, displaySize.height);

    // Output writer queue only for full-res GPU frames.
    BoundedQueue<GpuWriteItem> writeQueue(6);
    atomic<bool> stopAll(false);
    bool writerEnabled = !outFile.empty();

    // Latest input buffer (camera reader -> processor)
    LatestBuffer<FrameTriple> inputBuffer;
    // Latest preview buffer (processor -> main display thread)
    LatestBuffer<PreviewItem> previewBuffer;

    // Seed first frame into the input buffer.
    FrameTriple seed{firstL, firstC, firstR, 0};
    inputBuffer.push(std::move(seed));

    // Capture thread (latest frame policy)
    thread captureThread([&]() {
        int idx = 1;
        while (!stopAll)
        {
            Mat L, C, R;
            if (!capL.read(L) || !capC.read(C) || !capR.read(R)) break;
            if (L.empty() || C.empty() || R.empty()) continue;
            FrameTriple t;
            t.L = std::move(L);
            t.C = std::move(C);
            t.R = std::move(R);
            t.idx = idx++;
            inputBuffer.push(std::move(t));
        }
        inputBuffer.close();
    });

    // Writer thread: downloads full-res GPU output and writes video.
    thread writerThread([&]() {
        VideoWriter vw;
        bool opened = false;
        while (!stopAll)
        {
            GpuWriteItem item;
            if (!writeQueue.pop(item)) break;
            if (!opened && writerEnabled)
            {
                vw.open(outFile, VideoWriter::fourcc('a','v','c','1'), 30.0, item.fullGpu.size(), true);
                if (!vw.isOpened())
                {
                    cerr << "Warning: writer thread could not open output file.\n";
                    break;
                }
                opened = true;
            }
            if (opened)
            {
                Mat out;
                item.fullGpu.download(out);
                vw.write(out);
            }
        }
        if (opened) vw.release();
    });

    // Processing thread: GPU only as much as possible, emits preview + full-res GPU.
    std::ofstream csvFile("csvfile.csv", std::ios::trunc);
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
        uint64_t lastInputSeq = 0;
        int processed = 0;
        while (!stopAll)
        {
            FrameTriple triple;
            if (!inputBuffer.waitNext(lastInputSeq, triple)) break;

            auto frameStart = Clock::now();

            // Pinned upload (per frame)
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

            cuda::GpuMat warpL(panoSize, CV_32FC3), warpC(panoSize, CV_32FC3), warpR(panoSize, CV_32FC3);
            if (mode == "homography")
            {
                cuda::warpPerspective(cylL, warpL, HLeftToPano, panoSize, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamL);
                cuda::warpPerspective(cylC, warpC, HCenterToPano, panoSize, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamC);
                cuda::warpPerspective(cylR, warpR, HRightToPano, panoSize, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamR);
            }
            else
            {
                cuda::warpAffine(cylL, warpL, ALeftToPano, panoSize, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamL);
                cuda::warpAffine(cylC, warpC, ACenterToPano, panoSize, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamC);
                cuda::warpAffine(cylR, warpR, ARightToPano, panoSize, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamR);
            }

            streamL.waitForCompletion();
            streamC.waitForCompletion();
            streamR.waitForCompletion();

            const Rect roi = blendCache.cropRoi;
            cuda::GpuMat gPanoL(warpL, roi), gPanoC(warpC, roi), gPanoR(warpR, roi);

            vector<cuda::GpuMat> lapL, lapC, lapR, gLpyr, gCpyr, gRpyr;
            buildLaplacianPyramidGPU(gPanoL, blendCache.levels, lapL, gLpyr, streamBlend);
            buildLaplacianPyramidGPU(gPanoC, blendCache.levels, lapC, gCpyr, streamBlend);
            buildLaplacianPyramidGPU(gPanoR, blendCache.levels, lapR, gRpyr, streamBlend);

            vector<cuda::GpuMat> blendedLap;
            blendLaplacianPyramidsGPU(lapL, lapC, lapR, blendCache.wLpyr, blendCache.wCpyr, blendCache.wRpyr, blendedLap, streamBlend);

            cuda::GpuMat panoFinalGPU;
            reconstructFromLaplacianGPU(blendedLap, panoFinalGPU, streamBlend);

            cuda::GpuMat panoU8GPU;
            panoFinalGPU.convertTo(panoU8GPU, CV_8UC3, 255.0, streamBlend);

            // Produce a small preview on GPU; the main thread downloads only this.
            cuda::GpuMat previewGpu;
            cuda::resize(panoU8GPU, previewGpu, displaySize, 0, 0, INTER_LINEAR, streamBlend);
            streamBlend.waitForCompletion();

            double ms = chrono::duration<double, std::milli>(Clock::now() - frameStart).count();
            double fps = (ms > 0.0) ? 1000.0 / ms : 0.0;
            double sma = updateSMA(fps);
            csvFile << processed << "," << ms << "," << fps << "," << sma << "," << sma << "\n";
            if (processed % 30 == 0) csvFile.flush();

            PreviewItem prev;
            prev.previewGpu = previewGpu;
            prev.idx = processed;
            prev.ms = ms;
            previewBuffer.push(std::move(prev));

            if (writerEnabled)
            {
                GpuWriteItem wi;
                wi.fullGpu = panoU8GPU;
                wi.idx = processed;
                writeQueue.push(std::move(wi));
            }

            ++processed;
        }
        csvFile.close();
        previewBuffer.close();
        writeQueue.close();
    });

    // Display loop in main thread.
    uint64_t lastPreviewSeq = 0;
    int displayed = 0;
    while (!stopAll)
    {
        PreviewItem item;
        if (!previewBuffer.waitNext(lastPreviewSeq, item)) break;

        Mat preview;
        item.previewGpu.download(preview);
        putText(preview, "Frame " + to_string(item.idx) + "  ms=" + to_string((int)item.ms),
                Point(20, 40), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0,0,255), 2, LINE_AA);
        imshow("Three Webcam Panorama", preview);
        ++displayed;

        char key = (char)waitKey(1);
        if (key == 27)
        {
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

    capL.release();
    capC.release();
    capR.release();
    destroyAllWindows();
    cout << "Displayed frames: " << displayed << "\n";
    return 0;
}

