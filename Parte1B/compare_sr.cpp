// Compara resolucion original vs super resolucion

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <filesystem>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Uso: " << argv[0] << " <imagen_entrada> <cpu|cuda> <carpeta_salida>" << std::endl;
        return 1;
    }
    std::string imgPath = argv[1];
    std::string device = argv[2];
    std::string outDir = argv[3];
    fs::create_directories(outDir);

    cv::Mat original = cv::imread(imgPath);
    if (original.empty()) {
        std::cerr << "No se pudo leer la imagen: " << imgPath << std::endl;
        return 1;
    }

    cv::dnn::Net net = cv::dnn::readNetFromONNX("span_4x.onnx");
    if (device == "cuda") {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
    } else {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }

    cv::Mat blob = cv::dnn::blobFromImage(original, 1.0 / 255.0, cv::Size(), cv::Scalar(), true, false);
    net.setInput(blob);

    auto t0 = std::chrono::high_resolution_clock::now();
    cv::Mat output = net.forward();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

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

    // Original llevado al mismo tamano que la salida, SIN mejorar detalle
    // (solo para que se pueda comparar lado a lado en igualdad de tamano),
    // usando interpolacion simple (bicubica), como haria un escalado clasico.
    cv::Mat originalUpscaledClasico;
    cv::resize(original, originalUpscaledClasico, upscaled.size(), 0, 0, cv::INTER_CUBIC);

    cv::Mat comparacion;
    cv::hconcat(originalUpscaledClasico, upscaled, comparacion);
    cv::putText(comparacion, "Original (interpolacion cubica)", cv::Point(15, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2);
    cv::putText(comparacion, "SPAN 4x (" + device + ")", cv::Point(upscaled.cols + 15, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);

    std::string base = fs::path(imgPath).stem().string();
    cv::imwrite(outDir + "/" + base + "_original.png", original);
    cv::imwrite(outDir + "/" + base + "_span_" + device + ".png", upscaled);
    cv::imwrite(outDir + "/" + base + "_comparacion_" + device + ".png", comparacion);

    std::cout << "Entrada: " << original.cols << "x" << original.rows << std::endl;
    std::cout << "Salida SPAN: " << upscaled.cols << "x" << upscaled.rows << std::endl;
    std::cout << "Tiempo de inferencia: " << ms << " ms" << std::endl;
    std::cout << "Guardado en: " << outDir << std::endl;

    return 0;
}
