#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <chrono>

void probar(const std::string& path, int inW, int inH, bool cuda) {
    std::string target = cuda ? "CUDA" : "CPU";
    std::cout << "=== " << path << " [" << target << "] ===" << std::endl;
    try {
        cv::dnn::Net net = cv::dnn::readNetFromONNX(path);
        if (cuda) {
            net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
            net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
        } else {
            net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
            net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        }

        cv::Mat input(inH, inW, CV_32FC3, cv::Scalar(0.1, 0.2, 0.3));
        cv::Mat blob = cv::dnn::blobFromImage(input);

        net.setInput(blob);
        auto t0 = std::chrono::high_resolution_clock::now();
        cv::Mat out = net.forward();
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << "  OK. Output shape: [";
        for (int i = 0; i < out.dims; i++) std::cout << out.size[i] << (i < out.dims-1 ? "x" : "");
        std::cout << "]  tiempo=" << ms << " ms" << std::endl;
    } catch (const cv::Exception& e) {
        std::cout << "  ERROR: " << e.what() << std::endl;
    }
}

int main() {
    for (bool cuda : {false, true}) {
        probar("yolo12n.onnx", 640, 640, cuda);
        probar("yolo26n.onnx", 640, 640, cuda);
        probar("span_4x.onnx", 160, 120, cuda);
    }
    return 0;
}
