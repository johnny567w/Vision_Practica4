
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <numeric>
#include "overlay_utils.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Uso: " << argv[0] << " <modelo.onnx> <cpu|cuda> [ancho_entrada] [fuente_video]" << std::endl;
        return 1;
    }
    std::string modelPath = argv[1];
    std::string device = argv[2];
    int inWidth = (argc > 3) ? std::stoi(argv[3]) : 160;
    std::string source = (argc > 4) ? argv[4] : "0";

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

    std::string winName = "SPAN super-resolucion - " + device;
    cv::namedWindow(winName, cv::WINDOW_NORMAL);

    double fpsSmooth = 0.0;
    std::vector<double> fpsSamples;
    int frameCount = 0;
    cv::Mat frame;

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        int inHeight = static_cast<int>(inWidth * frame.rows / static_cast<double>(frame.cols));
        cv::Mat small;
        cv::resize(frame, small, cv::Size(inWidth, inHeight), 0, 0, cv::INTER_AREA);

        cv::Mat blob = cv::dnn::blobFromImage(small, 1.0 / 255.0, cv::Size(), cv::Scalar(), true, false);
        net.setInput(blob);

        auto t0 = std::chrono::high_resolution_clock::now();
        cv::Mat output = net.forward();
        auto t1 = std::chrono::high_resolution_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        double fps = (dt > 0) ? 1.0 / dt : 0.0;
        fpsSmooth = (fpsSmooth == 0) ? fps : (0.9 * fpsSmooth + 0.1 * fps);
        frameCount++;
        if (frameCount > 5) fpsSamples.push_back(fps);

        // output: [1, 3, H, W] en rango [0,1] -> convertir a imagen BGR de 8 bits
        int outH = output.size[2];
        int outW = output.size[3];
        std::vector<cv::Mat> channels;
        float* data = reinterpret_cast<float*>(output.data);
        for (int c = 0; c < 3; c++) {
            cv::Mat ch(outH, outW, CV_32F, data + c * outH * outW);
            channels.push_back(ch.clone());
        }
        cv::Mat rgb, upscaled;
        cv::merge(channels, rgb);
        rgb = cv::max(0.f, cv::min(1.f, rgb));
        rgb.convertTo(upscaled, CV_8UC3, 255.0);
        cv::cvtColor(upscaled, upscaled, cv::COLOR_RGB2BGR);

        cv::Mat originalResized;
        cv::resize(small, originalResized, upscaled.size(), 0, 0, cv::INTER_NEAREST);
        cv::Mat combo;
        cv::hconcat(originalResized, upscaled, combo);

        std::vector<std::string> extra = {
            cv::format("Entrada: %dx%d -> Salida: %dx%d", small.cols, small.rows, upscaled.cols, upscaled.rows)
        };
        drawOverlay(combo, "SPAN @ " + device, fpsSmooth, extra);
        cv::imshow(winName, combo);

        int key = cv::waitKey(1) & 0xFF;
        if (key == 'q' || key == 27) break;
    }

    cap.release();
    cv::destroyAllWindows();

    if (!fpsSamples.empty()) {
        double avg = std::accumulate(fpsSamples.begin(), fpsSamples.end(), 0.0) / fpsSamples.size();
        double mn = *std::min_element(fpsSamples.begin(), fpsSamples.end());
        double mx = *std::max_element(fpsSamples.begin(), fpsSamples.end());
        std::cout << "\n=== Resumen SPAN en " << device << " ===" << std::endl;
        std::cout << "Frames medidos: " << fpsSamples.size() << std::endl;
        std::cout << "FPS promedio: " << avg << std::endl;
        std::cout << "FPS min/max: " << mn << " / " << mx << std::endl;
    }

    return 0;
}
