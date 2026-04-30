// three_webcam_cuda_stitcher_multiband.cpp
//
// Three-webcam CUDA panorama stitcher with multiband blending.
//
// Maintains the core functionality of the earlier 3-video stitcher:
// - Camera/video capture
// - SIFT-based affine or homography estimation
// - CUDA cylindrical warp + panorama warp
// - Multiband blending with Laplacian pyramids
// - CUDA streams
// - Optional output writer
//
// Build example:
// g++ -std=c++17 three_webcam_cuda_stitcher_multiband.cpp \
//   -I/usr/local/include/opencv4 -L/usr/local/lib \
//   -lopencv_core -lopencv_imgproc -lopencv_highgui -lopencv_videoio -lopencv_imgcodecs \
//   -lopencv_features2d -lopencv_flann -lopencv_calib3d \
//   -lopencv_cudaimgproc -lopencv_cudaarithm -lopencv_cudawarping \
//   -o three_webcam_cuda_stitcher_multiband -O2 -pthread
//
// Run example:
// ./three_webcam_cuda_stitcher_multiband 0 1 2 affine
// ./three_webcam_cuda_stitcher_multiband 0 1 2 homography
// ./three_webcam_cuda_stitcher_multiband 0 1 2 affine output.mp4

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

using namespace cv;
using namespace std;
using Clock = chrono::high_resolution_clock;

static constexpr float DEFAULT_FOCAL = 3000.f;
static constexpr double EPS = 1e-6;
static const int MAX_QUEUE_SIZE = 6;
static const int MAX_WRITE_QUEUE = 8;
static const int MAX_PANO_W = 16000;
static const int MAX_PANO_H = 7000;
static const double SMALL_SCALE = 0.25;
static const int PYRAMID_LEVELS = 5;
static constexpr int DISPLAY_W = 1600;
static constexpr int DISPLAY_H = 700;

// ---------------------- simple bounded queue ----------------------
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

struct FrameTriple { Mat L, C, R; int idx; };
struct WriteItem { Mat frame; int idx; };

// ---------------------- geometry helpers ----------------------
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
            float X = d.at<float>(0,0) / d.at<float>(2,0);
            float Y = d.at<float>(1,0) / d.at<float>(2,0);
            pts.push_back({X, Y});
        }
    };

    addCorners(wC, hC, HC);
    addCorners(wL, hL, HL);
    addCorners(wR, hR, HR);

    float minX = numeric_limits<float>::max();
    float minY = numeric_limits<float>::max();
    float maxX = -numeric_limits<float>::max();
    float maxY = -numeric_limits<float>::max();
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

// ---------------------- multiband blending helpers ----------------------
static void buildGaussianPyramid(const Mat &src, int levels, vector<Mat> &pyr)
{
    pyr.clear();
    pyr.resize(levels);
    pyr[0] = src.clone();
    for (int i = 1; i < levels; ++i)
    {
        pyrDown(pyr[i - 1], pyr[i]);
    }
}

static void buildLaplacianPyramid(const Mat &src, int levels, vector<Mat> &lapPyr, vector<Mat> &gaussPyr)
{
    buildGaussianPyramid(src, levels, gaussPyr);
    lapPyr.resize(levels);
    for (int i = 0; i < levels - 1; ++i)
    {
        Mat up;
        pyrUp(gaussPyr[i + 1], up, gaussPyr[i].size());
        subtract(gaussPyr[i], up, lapPyr[i]);
    }
    lapPyr[levels - 1] = gaussPyr[levels - 1];
}

static Mat softWeightFromMask(const Mat &mask8)
{
    Mat mask;
    if (mask8.type() != CV_8UC1) mask8.convertTo(mask, CV_8UC1);
    else mask = mask8;

    Mat dist;
    distanceTransform(mask, dist, DIST_L2, 3);
    normalize(dist, dist, 0.0, 1.0, NORM_MINMAX);
    return dist;
}

static void resizeToSame(Mat &a, Mat &b, Mat &c, Mat &ma, Mat &mb, Mat &mc)
{
    Size sz = a.size();
    if (b.size() != sz) resize(b, b, sz);
    if (c.size() != sz) resize(c, c, sz);
    if (ma.size() != sz) resize(ma, ma, sz, 0, 0, INTER_NEAREST);
    if (mb.size() != sz) resize(mb, mb, sz, 0, 0, INTER_NEAREST);
    if (mc.size() != sz) resize(mc, mc, sz, 0, 0, INTER_NEAREST);
}

static Mat multibandBlendThree(const Mat &imgL32f, const Mat &imgC32f, const Mat &imgR32f,
                               const Mat &maskL8u, const Mat &maskC8u, const Mat &maskR8u,
                               int requestedLevels)
{
    CV_Assert(imgL32f.type() == CV_32FC3);
    CV_Assert(imgC32f.type() == CV_32FC3);
    CV_Assert(imgR32f.type() == CV_32FC3);
    CV_Assert(imgL32f.size() == imgC32f.size());
    CV_Assert(imgL32f.size() == imgR32f.size());

    int levels = adjustPyramidLevels(imgL32f.size(), requestedLevels);

    Mat wL = softWeightFromMask(maskL8u);
    Mat wC = softWeightFromMask(maskC8u);
    Mat wR = softWeightFromMask(maskR8u);

    Mat sumW = wL + wC + wR + (float)EPS;
    divide(wL, sumW, wL);
    divide(wC, sumW, wC);
    divide(wR, sumW, wR);

    vector<Mat> lapL, lapC, lapR, gL, gC, gR, wgL, wgC, wgR;
    buildLaplacianPyramid(imgL32f, levels, lapL, gL);
    buildLaplacianPyramid(imgC32f, levels, lapC, gC);
    buildLaplacianPyramid(imgR32f, levels, lapR, gR);
    buildGaussianPyramid(wL, levels, wgL);
    buildGaussianPyramid(wC, levels, wgC);
    buildGaussianPyramid(wR, levels, wgR);

    vector<Mat> blendedLap(levels);
    for (int i = 0; i < levels; ++i)
    {
        vector<Mat> chL = {wgL[i], wgL[i], wgL[i]};
        vector<Mat> chC = {wgC[i], wgC[i], wgC[i]};
        vector<Mat> chR = {wgR[i], wgR[i], wgR[i]};
        Mat wL3, wC3, wR3;
        merge(chL, wL3);
        merge(chC, wC3);
        merge(chR, wR3);

        Mat bL, bC, bR;
        multiply(lapL[i], wL3, bL);
        multiply(lapC[i], wC3, bC);
        multiply(lapR[i], wR3, bR);
        blendedLap[i] = bL + bC + bR;
    }

    Mat cur = blendedLap[levels - 1].clone();
    for (int i = levels - 2; i >= 0; --i)
    {
        Mat up;
        pyrUp(cur, up, blendedLap[i].size());
        add(up, blendedLap[i], cur);
    }

    return cur;
}

static void buildUnionMaskAndCropRect(const Mat &mL, const Mat &mC, const Mat &mR, Rect &cropRoi)
{
    Mat uni = mL | mC | mR;
    vector<Point> nz;
    findNonZero(uni, nz);
    if (nz.empty())
    {
        cropRoi = Rect(0, 0, mL.cols, mL.rows);
        return;
    }
    cropRoi = boundingRect(nz);
    cropRoi &= Rect(0, 0, mL.cols, mL.rows);

    const int pad = 8;
    cropRoi.x = max(0, cropRoi.x - pad);
    cropRoi.y = max(0, cropRoi.y - pad);
    cropRoi.width = min(mL.cols - cropRoi.x, cropRoi.width + 2 * pad);
    cropRoi.height = min(mL.rows - cropRoi.y, cropRoi.height + 2 * pad);
}

// ---------------------- main ----------------------
int main(int argc, char **argv)
{
    int camLIdx = 0;
    int camCIdx = 1;
    int camRIdx = 2;
    string mode = "affine"; // affine or homography
    string outFile;

    if (argc >= 4)
    {
        camLIdx = atoi(argv[1]);
        camCIdx = atoi(argv[2]);
        camRIdx = atoi(argv[3]);
    }
    if (argc >= 5)
    {
        mode = argv[4];
    }
    if (argc >= 6)
    {
        outFile = argv[5];
    }

    if (cuda::getCudaEnabledDeviceCount() <= 0)
    {
        cerr << "CUDA device not available or OpenCV not built with CUDA support.\n";
        return 1;
    }
    cuda::setDevice(0);

    VideoCapture capL(camLIdx);
    VideoCapture capC(camCIdx);
    VideoCapture capR(camRIdx);

    if (!capL.isOpened() || !capC.isOpened() || !capR.isOpened())
    {
        cerr << "Failed to open one or more webcams.\n";
        return 1;
    }

    int W = 1280, H = 720;
    capL.set(CAP_PROP_FRAME_WIDTH, W);
    capL.set(CAP_PROP_FRAME_HEIGHT, H);
    capC.set(CAP_PROP_FRAME_WIDTH, W);
    capC.set(CAP_PROP_FRAME_HEIGHT, H);
    capR.set(CAP_PROP_FRAME_WIDTH, W);
    capR.set(CAP_PROP_FRAME_HEIGHT, H);
    capL.set(CAP_PROP_BUFFERSIZE, 1);
    capC.set(CAP_PROP_BUFFERSIZE, 1);
    capR.set(CAP_PROP_BUFFERSIZE, 1);

    Mat firstL, firstC, firstR;
    if (!capL.read(firstL) || !capC.read(firstC) || !capR.read(firstR) || firstL.empty() || firstC.empty() || firstR.empty())
    {
        cerr << "Failed to read initial webcam frames.\n";
        return 1;
    }

    // Estimate transforms relative to center camera.
    Mat Hleft3 = Mat::eye(3, 3, CV_32F);
    Mat Hcenter3 = Mat::eye(3, 3, CV_32F);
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
    Mat HLeftToPano   = T * Hleft3;
    Mat HRightToPano  = T * Hright3;

    Mat ACenterToPano = HCenterToPano(Rect(0,0,3,2)).clone();
    Mat ALeftToPano   = HLeftToPano(Rect(0,0,3,2)).clone();
    Mat ARightToPano  = HRightToPano(Rect(0,0,3,2)).clone();

    cout << "Mode: " << mode << "\n";
    cout << "Pano size: " << panoW << " x " << panoH << "\n";

    // Cylindrical maps for each camera
    Mat mapxL, mapyL, mapxC, mapyC, mapxR, mapyR;
    makeCylindricalMaps(firstL.cols, firstL.rows, DEFAULT_FOCAL, mapxL, mapyL);
    makeCylindricalMaps(firstC.cols, firstC.rows, DEFAULT_FOCAL, mapxC, mapyC);
    makeCylindricalMaps(firstR.cols, firstR.rows, DEFAULT_FOCAL, mapxR, mapyR);

    cuda::GpuMat gmapxL(mapxL), gmapyL(mapyL), gmapxC(mapxC), gmapyC(mapyC), gmapxR(mapxR), gmapyR(mapyR);

    cuda::Stream streamL, streamC, streamR, streamBlend;

    // Create source masks (all valid pixels).
    Mat srcMaskL(firstL.size(), CV_8UC1, Scalar(255));
    Mat srcMaskC(firstC.size(), CV_8UC1, Scalar(255));
    Mat srcMaskR(firstR.size(), CV_8UC1, Scalar(255));

    cuda::GpuMat gSrcMaskL, gSrcMaskC, gSrcMaskR;
    gSrcMaskL.upload(srcMaskL, streamL);
    gSrcMaskC.upload(srcMaskC, streamC);
    gSrcMaskR.upload(srcMaskR, streamR);

    cuda::GpuMat cylL, cylC, cylR;
    cuda::GpuMat cylMaskL, cylMaskC, cylMaskR;
    cuda::GpuMat warpL(panoH, panoW, CV_32FC3), warpC(panoH, panoW, CV_32FC3), warpR(panoH, panoW, CV_32FC3);
    cuda::GpuMat warpMaskL(panoH, panoW, CV_8UC1), warpMaskC(panoH, panoW, CV_8UC1), warpMaskR(panoH, panoW, CV_8UC1);

    const Size panoSize(panoW, panoH);
    const Size displaySize(min(DISPLAY_W, panoW), min(DISPLAY_H, panoH));

    namedWindow("Three Webcam Panorama", WINDOW_NORMAL);
    resizeWindow("Three Webcam Panorama", displaySize.width, displaySize.height);

    VideoWriter writer;
    bool writerOpened = false;
    if (!outFile.empty())
    {
        int fourcc = VideoWriter::fourcc('a', 'v', 'c', '1');
        writer.open(outFile, fourcc, 30.0, panoSize, true);
        if (!writer.isOpened())
        {
            cerr << "Warning: output video could not be opened. Continuing without writing.\n";
        }
        else
        {
            writerOpened = true;
        }
    }

    // Queue for writer thread.
    BoundedQueue<WriteItem> writeQueue(MAX_WRITE_QUEUE);
    atomic<bool> stopAll(false);
    thread writerThread([&]() {
        VideoWriter vw;
        bool opened = false;
        while (!stopAll)
        {
            WriteItem item;
            if (!writeQueue.pop(item)) break;
            if (!opened)
            {
                if (writerOpened)
                {
                    vw.open(outFile, VideoWriter::fourcc('a','v','c','1'), 30.0, item.frame.size(), true);
                    if (!vw.isOpened())
                    {
                        cerr << "Warning: writer thread could not open output file.\n";
                        break;
                    }
                    opened = true;
                }
            }
            if (opened)
            {
                vw.write(item.frame);
            }
        }
        if (opened) vw.release();
    });

    int processed = 0;
    Mat frameL, frameC, frameR;
    Rect cropRoi(0, 0, panoW, panoH);
    bool cropRoiReady = false;

    while (true)
    {
        auto t0 = Clock::now();

        if (!capL.read(frameL) || frameL.empty()) {
    cerr << "Camera L dropped frame\n";
    continue;
}
if (!capC.read(frameC) || frameC.empty()) {
    cerr << "Camera C dropped frame\n";
    continue;
}
if (!capR.read(frameR) || frameR.empty()) {
    cerr << "Camera R dropped frame\n";
    continue;
}

        // Upload in pinned host memory for better throughput.
        Mat tmpL = frameL.clone();
        Mat tmpC = frameC.clone();
        Mat tmpR = frameR.clone();
        cuda::HostMem hostL(tmpL, cuda::HostMem::PAGE_LOCKED);
        cuda::HostMem hostC(tmpC, cuda::HostMem::PAGE_LOCKED);
        cuda::HostMem hostR(tmpR, cuda::HostMem::PAGE_LOCKED);

        cuda::GpuMat gL, gC, gR;
        gL.upload(hostL, streamL);
        gC.upload(hostC, streamC);
        gR.upload(hostR, streamR);

        // Cylindrical remap.
        cuda::remap(gL, cylL, gmapxL, gmapyL, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamL);
        cuda::remap(gC, cylC, gmapxC, gmapyC, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamC);
        cuda::remap(gR, cylR, gmapxR, gmapyR, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamR);

        // Warp source masks using the same pipeline.
        cuda::remap(gSrcMaskL, cylMaskL, gmapxL, gmapyL, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), streamL);
        cuda::remap(gSrcMaskC, cylMaskC, gmapxC, gmapyC, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), streamC);
        cuda::remap(gSrcMaskR, cylMaskR, gmapxR, gmapyR, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), streamR);

        cylL.convertTo(cylL, CV_32F, 1.0 / 255.0, streamL);
        cylC.convertTo(cylC, CV_32F, 1.0 / 255.0, streamC);
        cylR.convertTo(cylR, CV_32F, 1.0 / 255.0, streamR);

        if (mode == "homography")
        {
            cuda::warpPerspective(cylL, warpL, HLeftToPano, panoSize, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamL);
            cuda::warpPerspective(cylC, warpC, HCenterToPano, panoSize, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamC);
            cuda::warpPerspective(cylR, warpR, HRightToPano, panoSize, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamR);

            cuda::warpPerspective(cylMaskL, warpMaskL, HLeftToPano, panoSize, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), streamL);
            cuda::warpPerspective(cylMaskC, warpMaskC, HCenterToPano, panoSize, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), streamC);
            cuda::warpPerspective(cylMaskR, warpMaskR, HRightToPano, panoSize, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), streamR);
        }
        else
        {
            cuda::warpAffine(cylL, warpL, ALeftToPano, panoSize, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamL);
            cuda::warpAffine(cylC, warpC, ACenterToPano, panoSize, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamC);
            cuda::warpAffine(cylR, warpR, ARightToPano, panoSize, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0), streamR);

            cuda::warpAffine(cylMaskL, warpMaskL, ALeftToPano, panoSize, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), streamL);
            cuda::warpAffine(cylMaskC, warpMaskC, ACenterToPano, panoSize, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), streamC);
            cuda::warpAffine(cylMaskR, warpMaskR, ARightToPano, panoSize, INTER_NEAREST, BORDER_CONSTANT, Scalar::all(0), streamR);
        }

        streamL.waitForCompletion();
        streamC.waitForCompletion();
        streamR.waitForCompletion();

        Mat panoL32f, panoC32f, panoR32f;
        Mat maskL, maskC, maskR;
        warpL.download(panoL32f, streamBlend);
        warpC.download(panoC32f, streamBlend);
        warpR.download(panoR32f, streamBlend);
        warpMaskL.download(maskL, streamBlend);
        warpMaskC.download(maskC, streamBlend);
        warpMaskR.download(maskR, streamBlend);
        streamBlend.waitForCompletion();

        if (!cropRoiReady)
        {
            buildUnionMaskAndCropRect(maskL, maskC, maskR, cropRoi);
            cropRoiReady = true;
        }

        Mat panoL = panoL32f(cropRoi).clone();
        Mat panoC = panoC32f(cropRoi).clone();
        Mat panoR = panoR32f(cropRoi).clone();
        Mat mL = maskL(cropRoi).clone();
        Mat mC = maskC(cropRoi).clone();
        Mat mR = maskR(cropRoi).clone();

        threshold(mL, mL, 0, 255, THRESH_BINARY);
        threshold(mC, mC, 0, 255, THRESH_BINARY);
        threshold(mR, mR, 0, 255, THRESH_BINARY);

        // Ensure same size for multiband blending.
        if (panoL.size() != panoC.size()) resize(panoC, panoC, panoL.size());
        if (panoR.size() != panoL.size()) resize(panoR, panoR, panoL.size());
        if (mC.size() != panoL.size()) resize(mC, mC, panoL.size(), 0, 0, INTER_NEAREST);
        if (mR.size() != panoL.size()) resize(mR, mR, panoL.size(), 0, 0, INTER_NEAREST);

        Mat blended = multibandBlendThree(panoL, panoC, panoR, mL, mC, mR, PYRAMID_LEVELS);
        Mat pano8u;
        blended.convertTo(pano8u, CV_8UC3, 255.0);

        Mat preview;
        resize(pano8u, preview, displaySize);
        putText(preview, "Three webcam stitcher - multiband", Point(20, 40), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0,0,255), 2, LINE_AA);
        imshow("Three Webcam Panorama", preview);

        if (writerOpened)
        {
            WriteItem item;
            item.frame = pano8u;
            item.idx = processed;
            writeQueue.push(std::move(item));
        }

        ++processed;
        auto t1 = chrono::duration_cast<chrono::milliseconds>(Clock::now() - t0).count();
        cout << "\rProcessed frame " << processed << "  ms/frame=" << t1 << flush;

        char key = (char)waitKey(1);
        if (key == 27)
        {
            break;
        }
    }

    cout << "\nProcessing finished.\n";
    writeQueue.close();
    stopAll = true;
    if (writerThread.joinable()) writerThread.join();

    capL.release();
    capC.release();
    capR.release();
    if (writerOpened) writer.release();
    destroyAllWindows();
    cout << "Total processed frames: " << processed << "\n";
    return 0;
}

