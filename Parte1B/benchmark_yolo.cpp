#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <numeric>
#include "overlay_utils.hpp"

static const int INPUT_SIZE = 640;
static const float CONF_THRESHOLD = 0.4f;
static const float NMS_THRESHOLD = 0.45f;

void decodeGrid(const cv::Mat& output, float scaleX, float scaleY,
                 std::vector<cv::Rect>& boxes, std::vector<float>& scores,
                 std::vector<int>& classIds) {
    cv::Mat data = output.reshape(1, output.size[1]); // 84 x 8400
    int numAnchors = data.cols;
    int numClasses = data.rows - 4;

    for (int i = 0; i < numAnchors; i++) {
        float cx = data.at<float>(0, i);
        float cy = data.at<float>(1, i);
        float w  = data.at<float>(2, i);
        float h  = data.at<float>(3, i);

        float bestScore = 0.f;
        int bestClass = -1;
        for (int c = 0; c < numClasses; c++) {
            float s = data.at<float>(4 + c, i);
            if (s > bestScore) { bestScore = s; bestClass = c; }
        }
        if (bestScore < CONF_THRESHOLD) continue;

        int x = static_cast<int>((cx - w / 2.f) * scaleX);
        int y = static_cast<int>((cy - h / 2.f) * scaleY);
        int bw = static_cast<int>(w * scaleX);
        int bh = static_cast<int>(h * scaleY);

        boxes.emplace_back(x, y, bw, bh);
        scores.push_back(bestScore);
        classIds.push_back(bestClass);
    }
}

void decodeEndToEnd(const cv::Mat& output, float scaleX, float scaleY,
                     std::vector<cv::Rect>& boxes, std::vector<float>& scores,
                     std::vector<int>& classIds) {
    cv::Mat data = output.reshape(1, output.size[1]); // 300 x 6
    for (int i = 0; i < data.rows; i++) {
        float x1 = data.at<float>(i, 0);
        float y1 = data.at<float>(i, 1);
        float x2 = data.at<float>(i, 2);
        float y2 = data.at<float>(i, 3);
        float conf = data.at<float>(i, 4);
        int cls = static_cast<int>(data.at<float>(i, 5));

        if (conf < CONF_THRESHOLD) continue;

        int x = static_cast<int>(x1 * scaleX);
        int y = static_cast<int>(y1 * scaleY);
        int bw = static_cast<int>((x2 - x1) * scaleX);
        int bh = static_cast<int>((y2 - y1) * scaleY);

        boxes.emplace_back(x, y, bw, bh);
        scores.push_back(conf);
        classIds.push_back(cls);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Uso: " << argv[0] << " <modelo.onnx> <cpu|cuda> [fuente_video]" << std::endl;
        return 1;
    }
    std::string modelPath = argv[1];
    std::string device = argv[2];
    std::string source = (argc > 3) ? argv[3] : "0";

    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelPath);
    bool useCuda = (device == "cuda");
    if (useCuda) {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
    } else {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }

    cv::VideoCapture cap;
    if (source == "0") cap.open(0);
    else cap.open(source);
    if (!cap.isOpened()) {
        std::cerr << "No se pudo abrir la fuente de video: " << source << std::endl;
        return 1;
    }

    std::string winName = modelPath + " - " + device;
    cv::namedWindow(winName, cv::WINDOW_NORMAL);

    double fpsSmooth = 0.0;
    std::vector<double> fpsSamples;
    int frameCount = 0;
    cv::Mat frame;

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        cv::Mat blob = cv::dnn::blobFromImage(frame, 1.0 / 255.0,
                                               cv::Size(INPUT_SIZE, INPUT_SIZE),
                                               cv::Scalar(), true, false);
        net.setInput(blob);

        auto t0 = std::chrono::high_resolution_clock::now();
        cv::Mat output = net.forward();
        auto t1 = std::chrono::high_resolution_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        double fps = (dt > 0) ? 1.0 / dt : 0.0;
        fpsSmooth = (fpsSmooth == 0) ? fps : (0.9 * fpsSmooth + 0.1 * fps);
        frameCount++;
        if (frameCount > 10) fpsSamples.push_back(fps);

        float scaleX = static_cast<float>(frame.cols) / INPUT_SIZE;
        float scaleY = static_cast<float>(frame.rows) / INPUT_SIZE;

        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        std::vector<int> classIds;

        bool isEndToEnd = (output.dims == 3 && output.size[2] == 6);
        if (isEndToEnd) {
            decodeEndToEnd(output, scaleX, scaleY, boxes, scores, classIds);
            for (size_t i = 0; i < boxes.size(); i++) {
                cv::rectangle(frame, boxes[i], cv::Scalar(0, 255, 0), 2);
                cv::putText(frame, cv::format("cls%d %.2f", classIds[i], scores[i]),
                            boxes[i].tl() + cv::Point(0, -5), cv::FONT_HERSHEY_SIMPLEX,
                            0.5, cv::Scalar(0, 255, 0), 1);
            }
        } else {
            decodeGrid(output, scaleX, scaleY, boxes, scores, classIds);
            std::vector<int> keep;
            cv::dnn::NMSBoxes(boxes, scores, CONF_THRESHOLD, NMS_THRESHOLD, keep);
            for (int idx : keep) {
                cv::rectangle(frame, boxes[idx], cv::Scalar(0, 255, 0), 2);
                cv::putText(frame, cv::format("cls%d %.2f", classIds[idx], scores[idx]),
                            boxes[idx].tl() + cv::Point(0, -5), cv::FONT_HERSHEY_SIMPLEX,
                            0.5, cv::Scalar(0, 255, 0), 1);
            }
        }

        drawOverlay(frame, modelPath + " @ " + device, fpsSmooth);
        cv::imshow(winName, frame);

        int key = cv::waitKey(1) & 0xFF;
        if (key == 'q' || key == 27) break;
    }

    cap.release();
    cv::destroyAllWindows();

    if (!fpsSamples.empty()) {
        double avg = std::accumulate(fpsSamples.begin(), fpsSamples.end(), 0.0) / fpsSamples.size();
        double mn = *std::min_element(fpsSamples.begin(), fpsSamples.end());
        double mx = *std::max_element(fpsSamples.begin(), fpsSamples.end());
        std::cout << "\n=== Resumen " << modelPath << " en " << device << " ===" << std::endl;
        std::cout << "Frames medidos: " << fpsSamples.size() << std::endl;
        std::cout << "FPS promedio: " << avg << std::endl;
        std::cout << "FPS min/max: " << mn << " / " << mx << std::endl;
    }

    return 0;
}
